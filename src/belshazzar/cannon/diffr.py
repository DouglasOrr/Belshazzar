"""Differentiable-rendering solver: optimise (r, y, x) disks per target."""

from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import Array

from .task import quantise


def _soft_render(
    params: Array, target: Array, tau: float, blend: Literal["prod", "max"]
) -> Array:
    """Soft-union canvas for batched (B, N, 3) (r, y, x) shots / (B, H, W) targets.

    ``blend`` is 'prod' (probabilistic OR over shots) or 'max' (winner-take-all,
    the smooth analog of the hard union in :func:`render`).
    """
    gy, gx = jnp.mgrid[0 : target.shape[1], 0 : target.shape[2]]
    r, y, x = params[..., 0], params[..., 1], params[..., 2]
    d2 = (gx[None] - x[..., None, None]) ** 2 + (gy[None] - y[..., None, None]) ** 2
    cov = jax.nn.sigmoid((r[..., None, None] - jnp.sqrt(d2 + 1e-8)) / tau)
    if blend == "max":
        return jnp.max(cov, axis=-3)
    return 1.0 - jnp.prod(1.0 - cov, axis=-3)


def _soft_loss(
    params: Array,
    target: Array,
    tau: float,
    loss: Literal["l1", "l2"] = "l1",
    blend: Literal["prod", "max"] = "max",
) -> Array:
    """Soft loss over the batch: L1 or L2 on (canvas - target)."""
    diff = _soft_render(params, target, tau, blend) - target
    if loss == "l1":
        return jnp.abs(diff).sum()
    if loss == "l2":
        return (diff * diff).sum()
    raise ValueError(f"unknown loss {loss!r}")


def _quantise_ste(params: Array, target: Array) -> Array:
    """Straight-through quantiser: forward = quantise, backward = identity."""
    q = quantise(params, target.shape)
    return params + jax.lax.stop_gradient(q - params)


def _sample_keys(seeds: Array) -> Array:
    """(b,) independent PRNG keys, one per batch sample from ``seeds``."""
    base = jax.random.key(0)
    return jax.vmap(lambda s: jax.random.fold_in(base, s))(seeds)


def _init_random(target: Array, n_shots: int, seeds: Array) -> Array:
    """Uniform random r=1 shots on inked pixels, one seed per batch sample."""
    b, h, w = target.shape
    logits = jnp.where((target.reshape(b, h * w) > 0.5), 0.0, -jnp.inf)
    keys = _sample_keys(seeds)  # (b,)
    draw = jax.vmap(
        lambda k, l: jax.random.categorical(k, l, axis=-1, shape=(n_shots,))
    )
    idx = draw(keys, logits)  # (b, n_shots) flat indices
    y, x = jnp.divmod(idx, w)
    return jnp.concatenate([jnp.ones((b, n_shots, 1)), jnp.stack([y, x], -1)], axis=-1)


def _init_structured(target: Array, n_shots: int, seeds: Array) -> Array:
    """k-means++-style seeding, one seed per batch sample: each shot is sampled
    with weight = nearest-shot squared distance."""

    def _one(ink: Array, key: Array) -> Array:
        h, w = target.shape[1], target.shape[2]
        gy, gx = jnp.mgrid[0:h, 0:w]
        picks = jnp.empty(n_shots, dtype=jnp.int32)
        d2 = jnp.full(h * w, jnp.inf)
        for j in range(n_shots):
            key, subkey = jax.random.split(key)
            weight = (
                jnp.where(ink, 0.0, -jnp.inf)
                if j == 0
                else jnp.where(ink, jnp.log(d2), -jnp.inf)
            )
            picks = picks.at[j].set(jax.random.categorical(subkey, weight, axis=-1))
            cy, cx = jnp.divmod(picks[j], w)
            d2 = jnp.minimum(d2, (gy.ravel() - cy) ** 2 + (gx.ravel() - cx) ** 2)
        y, x = jnp.divmod(picks, w)
        return jnp.concatenate([jnp.ones((n_shots, 1)), jnp.stack([y, x], -1)], axis=-1)

    ink = target.reshape(target.shape[0], -1) > 0.5
    return jax.vmap(_one)(ink, _sample_keys(seeds))


def _make_optimiser(
    name: Literal["sgd", "sgdm", "adam"],
    lr: float,
    steps: int,
    momentum: float,
    lr_schedule: Literal["constant", "linear"],
) -> optax.GradientTransformation:
    """Build the optax optimiser; 'linear' decays lr to zero over ``steps``."""
    rate = lr if lr_schedule == "constant" else optax.linear_schedule(lr, 0.0, steps)
    if name == "sgd":
        return optax.sgd(rate)
    if name == "sgdm":
        return optax.sgd(rate, momentum=momentum)
    if name == "adam":
        return optax.adam(rate, b1=momentum, b2=momentum)
    raise ValueError(f"unknown optimiser {name!r}")


@jax.jit(
    static_argnames=(
        "optimiser",
        "lr_schedule",
        "steps",
        "quantise",
        "loss",
        "blend",
    )
)
def _step(
    params: Array,
    target: Array,
    tau: float,
    state,
    lr: float,
    *,
    optimiser: Literal["sgd", "sgdm", "adam"],
    momentum: float,
    lr_schedule: Literal["constant", "linear"],
    steps: int,
    quantise: bool,
    loss: Literal["l1", "l2"],
    blend: Literal["prod", "max"],
) -> tuple:
    """One optimiser step: quantise (optional) -> soft loss -> optax update.

    Trace-changing knobs (optimiser, lr_schedule, steps, quantise, loss, blend)
    are static args; lr, momentum and tau are traced, so sweeps over the numeric
    axes reuse a single compilation per shape.
    """
    opt = _make_optimiser(optimiser, lr, steps, momentum, lr_schedule)

    def loss_fn(p: Array) -> Array:
        if quantise:
            p = _quantise_ste(p, target)
        return _soft_loss(p, target, tau, loss, blend)

    _, grad = jax.value_and_grad(loss_fn)(params)
    updates, state = opt.update(grad, state, params)
    params = optax.apply_updates(params, updates)
    return params, state


def diffr(
    target: Array,
    n_shots: int,
    *,
    steps: int,
    lr: float,
    tau: float = 0.5,
    loss: Literal["l1", "l2"] = "l1",
    init: Literal["random", "structured"] = "structured",
    optimiser: Literal["sgd", "sgdm", "adam"] = "adam",
    momentum: float = 0.9,
    lr_schedule: Literal["constant", "linear"] = "linear",
    tau_decay: float = 1.0,
    quantise_mode: Literal["final", "each", "none"] = "final",
    blend: Literal["prod", "max"] = "max",
    seed: int | Array = 0,
) -> Array:
    """Optimise a target or batch of targets into shots via diff rendering.

    ``target`` is (H, W) or (B, H, W) binary; returns (N, 3) or (B, N, 3)
    integer (r, y, x) shots, or continuous ones with ``quantise='none'``.
    ``loss`` is 'l1' or 'l2'; ``tau_decay`` exponentially anneals tau to
    ``tau * tau_decay`` over training (1 keeps tau constant). ``lr_schedule``
    is 'constant' or 'linear' (decays lr to zero
    over training). ``momentum`` is the EMA coefficient for both SGD-M and Adam.
    ``quantise_mode`` is 'final' (round after training), 'each' (round every update
    via a straight-through estimator, so the optimiser moves over integer
    params), or 'none' (return the continuous (r, y, x) unrounded; the hard
    render evaluates subpixel centers and fractional radii directly). ``blend``
    is 'prod' (probabilistic OR over shots) or 'max' (winner-take-all, the
    smooth analog of the hard union; 'prod' accumulates sigmoid tails, so it
    under-paints at many shots). ``seed`` is a base int (shared across the
    batch) or a (B,) int array for per-sample inits.
    """
    batched = target.ndim == 3
    if not batched:
        target = target[None]
    b = target.shape[0]
    seeds = np.broadcast_to(seed, (b,)) if np.isscalar(seed) else np.asarray(seed)
    init_fn = {"random": _init_random, "structured": _init_structured}[init]
    params = init_fn(target, n_shots, seeds)
    opt = _make_optimiser(optimiser, lr, steps, momentum, lr_schedule)
    state = opt.init(params)
    ratio = tau_decay ** (1 / max(steps - 1, 1))
    for i in range(steps):
        tau_i = tau * ratio**i
        params, state = _step(
            params,
            target,
            tau_i,
            state,
            lr,
            optimiser=optimiser,
            momentum=momentum,
            lr_schedule=lr_schedule,
            steps=steps,
            quantise=quantise_mode == "each",
            loss=loss,
            blend=blend,
        )
    if quantise_mode != "none":
        params = quantise(params, target.shape)
    return params[0] if not batched else params
