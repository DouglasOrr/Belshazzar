"""Cannon functions that fire disks of paint to reproduce a raster target."""

from collections.abc import Sequence
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import Array

# ----------------------------------------------------------------------------
# Task / General


def render(target: Array, shots: Array) -> Array:
    """Paint the ordered ``shots`` onto the canvas and return it.

    ``target`` is ``(H, W)`` or ``(B, H, W)`` binary; ``shots`` is ``(N, 3)``
    (radius, row, col) or ``(B, N, 3)``, matched to target's leading dims. Uses a
    fixed full-canvas grid (no per-radius ogrid), accumulating the disk union
    with a scan over shots so memory stays O(B, H, W).
    """
    target, shots = jnp.asarray(target), jnp.asarray(shots)
    batched = target.ndim == 3
    if not batched:
        target, shots = target[None], shots[None]
    b, h, w = target.shape
    gy, gx = jnp.mgrid[0:h, 0:w]
    r, y, x = shots[..., 0], shots[..., 1], shots[..., 2]

    def step(canvas: Array, n: int) -> tuple:
        d2 = (gx[None] - x[:, n, None, None]) ** 2 + (
            gy[None] - y[:, n, None, None]
        ) ** 2
        mask = d2 <= r[:, n, None, None] ** 2
        return jnp.maximum(canvas, mask), None

    n_shots = shots.shape[1]
    canvas, _ = jax.lax.scan(
        step, jnp.zeros((b, h, w), dtype=bool), jnp.arange(n_shots)
    )
    out = canvas.astype(target.dtype)
    return out[0] if not batched else out


def pixel_mismatch(target: Array, shots: Array) -> Array:
    """Fraction of ``target`` pixels not covered exactly by the painted canvas.

    ``target``/``shots`` may be single or batched; returns a scalar for a single
    target or a per-sample ``(B,)`` array for a batch.
    """
    target, shots = jnp.asarray(target), jnp.asarray(shots)
    batched = target.ndim == 3
    if not batched:
        target, shots = target[None], shots[None]
    C = render(target, shots)
    n = target.shape[-1]
    scores = jnp.abs(C - target).sum(axis=(1, 2)) / (n * n)
    return scores if batched else scores[0]


def tour_length(shots: np.ndarray) -> float:
    """Euclidean path length of the ordered ``shots`` tour (no return to start).

    ``shots`` -- an ``(N, 3)`` array of ``(radius, row, col)``.
    """
    d = np.diff(shots[:, 1:], axis=0)
    return float(np.hypot(d[:, 0], d[:, 1]).sum())


# ----------------------------------------------------------------------------
# Greedy solver


def greedy(
    target: np.ndarray,
    n_shots: int,
    beta: float = 1.0,
    radii: Sequence[int] = tuple(range(1, 33)),
) -> np.ndarray:
    """Greedily place disks minimising a beta-weighted pixel loss.

    Each step picks the ball with the best loss reduction: +1 for newly
    covered ink, ``-beta`` for newly covered background. Returns an ordered
    ``(N, 3)`` array of ``(radius, row, col)`` shots.
    """
    t = (target > 0.5).astype(np.float32)
    n = t.shape[0]
    pad = max(radii) + 2
    kernels = {}
    size = n + 2 * pad
    for r in radii:
        y, x = np.ogrid[-r : r + 1, -r : r + 1]
        disk = (x * x + y * y <= r * r).astype(np.float32)
        k = np.zeros((size, size), np.float32)
        k[pad - r : pad + r + 1, pad - r : pad + r + 1] = disk
        kernels[r] = np.fft.rfft2(k)

    C = np.zeros_like(t)
    shots = []
    for _ in range(n_shots):
        ink = t > 0.5
        covered = C > 0.5
        rw = np.zeros_like(t)
        rw[(~covered) & ink] = 1.0
        rw[(~covered) & ~ink] = -beta
        fr = np.fft.rfft2(np.pad(rw, pad))
        best = (-np.inf, None)
        for r in radii:
            s = np.fft.irfft2(fr * kernels[r])
            s = s[2 * pad : 2 * pad + n, 2 * pad : 2 * pad + n]
            j = np.argmax(s)
            if s.flat[j] > best[0]:
                best = (s.flat[j], (int(r), *np.unravel_index(j, s.shape)))
        gain, (r, cy, cx) = best
        if gain <= 1e-6:
            break
        y, x = np.ogrid[-r : r + 1, -r : r + 1]
        m = x * x + y * y <= r * r
        C[cy - r : cy + r + 1, cx - r : cx + r + 1] = np.maximum(
            C[cy - r : cy + r + 1, cx - r : cx + r + 1], m
        )
        shots.append((r, cy, cx))
    return np.asarray(shots, dtype=np.float32)


# ----------------------------------------------------------------------------
# Tour optimisation


def optimise_route(shots: np.ndarray) -> np.ndarray:
    """Best tour through ``shots``: greedy from the extreme starts, then 2-opt.

    The start set is the up-to-8 deduped argmin/argmax of ``col``, ``row``,
    ``col+row`` and ``col-row``. Each candidate tour is built with
    :func:`greedy_route` and polished with :func:`two_opt`; the shortest wins.

    shots -- ``(N, 3)`` array of ``(radius, row, col)`` shots.
    returns -- ``(N, 3)`` array of shots in the shortest tour order found.
    """
    x, y = shots[:, 2], shots[:, 1]
    starts = set()
    for v in (x, y, x + y, x - y):
        starts.add(int(np.argmin(v)))
        starts.add(int(np.argmax(v)))
    routes = greedy_route(shots, np.asarray(sorted(starts), dtype=int))
    return min((two_opt(r) for r in routes), key=tour_length)


def greedy_route(shots: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Batch greedy nearest-neighbour tours, one per index in ``starts``.

    Every tour visits all ``N`` points regardless of start, so the greedy steps
    run in parallel over ``(K, N)`` arrays sharing one distance matrix.

    shots -- ``(N, 3)`` array of ``(radius, row, col)`` shots.
    starts -- ``(K,)`` array of start indices into ``shots``.
    returns -- ``(K, N, 3)`` array of tours in shot order.
    """
    pts = shots[:, 1:].astype(float)  # just (x, y), ignore radius
    n = len(shots)
    starts = np.asarray(starts, dtype=int)
    k = len(starts)
    d = np.hypot(pts[:, 0, None] - pts[None, :, 0], pts[:, 1, None] - pts[None, :, 1])
    order = np.empty((k, n), dtype=int)
    visited = np.zeros((k, n), dtype=bool)
    order[:, 0] = starts
    visited[np.arange(k), starts] = True
    head = starts.copy()
    for step in range(1, n):
        nxt = np.argmin(np.where(visited, np.inf, d[head]), axis=1)
        order[:, step] = nxt
        visited[np.arange(k), nxt] = True
        head = nxt
    return shots[order]


def two_opt(tour: np.ndarray) -> np.ndarray:
    """Improve an ordered ``tour`` by 2-opt segment reversals.

    Pairwise centre distances are held as a state matrix and all candidate
    reversals are evaluated in parallel each pass; the best improving one is
    applied and the pass repeats until none helps (best-improvement descent).
    Returns the improved ``(N, 3)`` shots.
    """
    pts = tour[:, 1:].astype(float)  # just (x, y), ignore radius
    n = len(pts)
    if n < 4:
        return tour
    d = np.hypot(pts[:, 0, None] - pts[None, :, 0], pts[:, 1, None] - pts[None, :, 1])
    o = np.arange(n)
    I = np.arange(1, n - 2)[:, None]  # position of the left removed edge
    J = np.arange(2, n - 1)[None, :]  # position of the right removed edge
    ok = J > I
    while True:
        e = d[o[:-1], o[1:]]
        delta = np.where(
            ok, d[o[I - 1], o[J]] + d[o[I], o[J + 1]] - e[I - 1] - e[J], np.inf
        )
        k = int(np.argmin(delta))
        if delta.flat[k] >= -1e-9:
            break
        i, j = int(I.ravel()[k // (n - 3)]), int(J.ravel()[k % (n - 3)])
        o[i : j + 1] = o[i : j + 1][::-1]
    return tour[o]


# ----------------------------------------------------------------------------
# Differentiable rendering solver (batched)


class DiffR:
    """Differentiable-rendering shot solver: optimise (r, y, x) disks per target."""

    @staticmethod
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

    @staticmethod
    def _soft_loss(
        params: Array,
        target: Array,
        tau: float,
        loss: Literal["l1", "l2"] = "l1",
        blend: Literal["prod", "max"] = "max",
    ) -> Array:
        """Soft loss over the batch: L1 or L2 on (canvas - target)."""
        diff = DiffR._soft_render(params, target, tau, blend) - target
        if loss == "l1":
            return jnp.abs(diff).sum()
        if loss == "l2":
            return (diff * diff).sum()
        raise ValueError(f"unknown loss {loss!r}")

    @staticmethod
    def _quantise(params: Array, target: Array) -> Array:
        """Round (r, y, x) onto the integer grid the hard cannon eval expects."""
        r = jnp.rint(jnp.clip(params[..., 0], 1.0, 64.0))
        y = jnp.rint(jnp.clip(params[..., 1], 0.0, target.shape[-2] - 1))
        x = jnp.rint(jnp.clip(params[..., 2], 0.0, target.shape[-1] - 1))
        return jnp.stack([r, y, x], axis=-1)

    @staticmethod
    def _quantise_ste(params: Array, target: Array) -> Array:
        """Straight-through quantiser: forward = _quantise, backward = identity."""
        q = DiffR._quantise(params, target)
        return params + jax.lax.stop_gradient(q - params)

    @staticmethod
    def _init_random(target: Array, n_shots: int, seeds: Array) -> Array:
        """Uniform random r=1 shots on inked pixels, one seed per batch sample."""
        b, h, w = target.shape
        logits = jnp.where((target.reshape(b, h * w) > 0.5), 0.0, -jnp.inf)
        keys = DiffR._sample_keys(seeds)  # (b,)
        draw = jax.vmap(
            lambda k, l: jax.random.categorical(k, l, axis=-1, shape=(n_shots,))
        )
        idx = draw(keys, logits)  # (b, n_shots) flat indices
        y, x = jnp.divmod(idx, w)
        return jnp.concatenate(
            [jnp.ones((b, n_shots, 1)), jnp.stack([y, x], -1)], axis=-1
        )

    @staticmethod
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
            return jnp.concatenate(
                [jnp.ones((n_shots, 1)), jnp.stack([y, x], -1)], axis=-1
            )

        ink = target.reshape(target.shape[0], -1) > 0.5
        return jax.vmap(_one)(ink, DiffR._sample_keys(seeds))

    @staticmethod
    def _sample_keys(seeds: Array) -> Array:
        """(b,) independent PRNG keys, one per batch sample from ``seeds``."""
        base = jax.random.key(0)
        return jax.vmap(lambda s: jax.random.fold_in(base, s))(seeds)

    @staticmethod
    def _make_optimiser(
        name: Literal["sgd", "sgdm", "adam"],
        lr: float,
        steps: int,
        momentum: float,
        lr_schedule: Literal["constant", "linear"],
    ) -> optax.GradientTransformation:
        """Build the optax optimiser; 'linear' decays lr to zero over ``steps``."""
        rate = (
            lr if lr_schedule == "constant" else optax.linear_schedule(lr, 0.0, steps)
        )
        if name == "sgd":
            return optax.sgd(rate)
        if name == "sgdm":
            return optax.sgd(rate, momentum=momentum)
        if name == "adam":
            return optax.adam(rate, b1=momentum, b2=momentum)
        raise ValueError(f"unknown optimiser {name!r}")

    @staticmethod
    @jax.jit(
        static_argnames=("optimiser", "lr_schedule", "steps", "quantise", "loss", "blend")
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
        quantise: Literal["final", "each"],
        loss: Literal["l1", "l2"],
        blend: Literal["prod", "max"],
    ) -> tuple:
        """One optimiser step: quantise (optional) -> soft loss -> optax update.

        Trace-changing knobs (optimiser, lr_schedule, steps, quantise, loss, blend)
        are static args; lr, momentum and tau are traced, so sweeps over the numeric
        axes reuse a single compilation per shape.
        """
        opt = DiffR._make_optimiser(optimiser, lr, steps, momentum, lr_schedule)

        def loss_fn(p: Array) -> Array:
            if quantise == "each":
                p = DiffR._quantise_ste(p, target)
            return DiffR._soft_loss(p, target, tau, loss, blend)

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
    quantise: Literal["final", "each"] = "final",
    blend: Literal["prod", "max"] = "max",
    seed: int | Array = 0,
) -> Array:
    """Optimise a target or batch of targets into integer shots via diff rendering.

    ``target`` is (H, W) or (B, H, W) binary; returns (N, 3) or (B, N, 3)
    integer (r, y, x) shots respectively. ``loss`` is 'l1' or 'l2';
    ``tau_decay`` exponentially anneals tau to ``tau * tau_decay`` over
    training (1 keeps tau constant). ``lr_schedule`` is 'constant' or 'linear'
    (decays lr to zero
    over training). ``momentum`` is the EMA coefficient for both SGD-M and Adam.
    ``quantise`` is 'final' (round after training) or 'each' (round every update
    via a straight-through estimator, so the optimiser moves over integer
    params). ``blend`` is 'prod' (probabilistic OR over shots) or 'max'
    (winner-take-all, the smooth analog of the hard union; 'prod' accumulates
    sigmoid tails, so it under-paints at many shots). ``seed`` is a base int
    (shared across the batch) or a (B,) int array for per-sample inits.
    """
    batched = target.ndim == 3
    if not batched:
        target = target[None]
    b = target.shape[0]
    seeds = np.broadcast_to(seed, (b,)) if np.isscalar(seed) else np.asarray(seed)
    init_fn = {"random": DiffR._init_random, "structured": DiffR._init_structured}[init]
    params = init_fn(target, n_shots, seeds)
    opt = DiffR._make_optimiser(optimiser, lr, steps, momentum, lr_schedule)
    state = opt.init(params)

    ratio = tau_decay ** (1 / max(steps - 1, 1))
    for i in range(steps):
        tau_i = tau * ratio**i
        params, state = DiffR._step(
            params,
            target,
            tau_i,
            state,
            lr,
            optimiser=optimiser,
            momentum=momentum,
            lr_schedule=lr_schedule,
            steps=steps,
            quantise=quantise,
            loss=loss,
            blend=blend,
        )
    shots = DiffR._quantise(params, target)
    return shots[0] if not batched else shots
