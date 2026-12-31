"""Shuffled greedy local search on integer shots: best of 27 adjacent settings per pass."""

import jax
import jax.numpy as jnp

import belshazzar as B

_OFFSETS = jnp.stack(
    jnp.meshgrid(
        jnp.array([-1.0, 0.0, 1.0]),
        jnp.array([-1.0, 0.0, 1.0]),
        jnp.array([-1.0, 0.0, 1.0]),
        indexing="ij",
    ),
    axis=-1,
).reshape(-1, 3)


def greedy_pass(
    target: jnp.ndarray, shots: jnp.ndarray, seed: int, r_max: int = 64
) -> jnp.ndarray:
    """One pass: for each shot in shuffled ``seed`` order, keep the best of its 27
    adjacent integer settings (each of r,y,x shifted by -1/0/+1) by hard-render loss.

    ``target`` is (B,H,W); ``shots`` is (B,N,3) integer. Returns updated (B,N,3).
    """
    target = jnp.asarray(target)
    shots = jnp.asarray(shots)
    b, h, w = target.shape
    n = shots.shape[1]
    gy, gx = jnp.mgrid[0:h, 0:w]
    order = jax.random.permutation(jax.random.PRNGKey(seed), n)
    for pos in range(n):
        i = order[pos]
        others = jnp.concatenate([shots[:, :i], shots[:, i + 1 :]], axis=1)
        rest = B.cannon.render(target, others)
        cand = shots[:, i][:, None] + _OFFSETS[None]  # (b, 27, 3)
        r = jnp.clip(cand[..., 0], 1.0, r_max)
        y = jnp.clip(cand[..., 1], 0.0, h - 1)
        x = jnp.clip(cand[..., 2], 0.0, w - 1)
        cand = jnp.stack([r, y, x], axis=-1)
        d2 = (gx[None, None] - cand[:, :, 2, None, None]) ** 2 + (
            gy[None, None] - cand[:, :, 1, None, None]
        ) ** 2
        canvas = jnp.logical_or(
            rest[:, None] > 0.5, d2 <= cand[:, :, 0, None, None] ** 2
        )
        losses = jnp.abs(canvas - target[:, None]).sum(axis=(2, 3))  # (b, 27)
        best = jnp.argmin(losses, axis=1)
        shots = shots.at[:, i].set(cand[jnp.arange(b), best])
    return shots