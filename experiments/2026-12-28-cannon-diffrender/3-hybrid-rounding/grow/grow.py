"""Incremental shot-growing diffr training: seed new shots from the soft-uncovered-error field."""

import jax
import jax.numpy as jnp
import optax
from jax import Array

from belshazzar.cannon import DiffR


def _sample_shots(
    params: Array, target: Array, tau: float, blend: str, key: Array
) -> Array:
    """Sample one new (r=1, y, x) shot per batch element from the soft-uncovered-error field."""
    soft = DiffR._soft_render(params, target, tau, blend)
    error = target * (1.0 - soft)
    b, _h, w = error.shape
    flat = error.reshape(b, -1)
    logp = jnp.where(flat > 1e-6, jnp.log(flat + 1e-9), -jnp.inf)
    keys = jax.random.split(key, b)
    idx = jax.vmap(lambda k, l: jax.random.categorical(k, l, axis=-1))(keys, logp)
    y, x = jnp.divmod(idx, w)
    return jnp.stack([jnp.ones_like(y, dtype=jnp.float32), y, x], axis=-1)


def grow_train(
    target: Array,
    n_shots: int,
    *,
    steps: int = 256,
    grow_every: int = 2,
    final_steps: int = 16,
    tau: float = 0.5,
    lr: float = 2.0**-2,
    lr_schedule: str = "linear",
    optimiser: str = "adam",
    momentum: float = 0.75,
    blend: str = "max",
    loss: str = "l2",
    seed: int = 0,
) -> Array:
    """Train ``n_shots`` continuous (r,y,x) disks, growing one new shot every ``grow_every``
    steps (sampled from the soft-uncovered-error field masked by target), then ``final_steps``
    more at full shot count. Returns continuous params, (N,3) or (B,N,3)."""
    target = jnp.asarray(target)
    batched = target.ndim == 3
    if not batched:
        target = target[None]
    b = target.shape[0]
    base_key = jax.random.key(seed)

    first = _sample_shots(
        jnp.zeros((b, 1, 3)), target, tau, blend, jax.random.fold_in(base_key, 0)
    )
    params = jnp.concatenate([first[:, None], jnp.zeros((b, n_shots - 1, 3))], axis=1)
    opt = DiffR._make_optimiser(optimiser, lr, steps + final_steps, momentum, lr_schedule)
    state = opt.init(params)
    active_n = 1

    def step(params: Array, state, tau: float) -> tuple:
        def loss_fn(p: Array) -> Array:
            return DiffR._soft_loss(p[:, :active_n], target, tau, loss, blend)

        _, grad = jax.value_and_grad(loss_fn)(params)
        updates, state = opt.update(grad, state, params)
        return optax.apply_updates(params, updates), state

    for s in range(steps):
        params, state = step(params, state, tau)
        if (s + 1) % grow_every == 0 and active_n < n_shots:
            key = jax.random.fold_in(base_key, s + 1)
            new = _sample_shots(params[:, :active_n], target, tau, blend, key)
            params = params.at[:, active_n].set(new)
            active_n += 1
    for _ in range(final_steps):
        params, state = step(params, state, tau)
    return params[0] if not batched else params