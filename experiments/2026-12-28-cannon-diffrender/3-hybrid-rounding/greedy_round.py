"""Greedy integer rounding of diffr's continuous (r,y,x) params by hard-render loss."""

import jax.numpy as jnp

import belshazzar as B


def greedy_round(
    target: jnp.ndarray, params: jnp.ndarray, r_max: int = 64
) -> jnp.ndarray:
    """Round each continuous (r,y,x) shot to an integer, in order, by hard loss.

    ``target`` is (H, W) or (B, H, W) binary; ``params`` is (N, 3) or (B, N, 3) float,
    matched to target's leading dims. Processed shots are fixed at their chosen
    integers; unprocessed shots stay at ``params``. For each shot we try the up-to-8
    floor/ceil corners of (r, y, x) and keep the one whose hard render minimises
    pixel mismatch against ``target``. Returns integer shots.
    """
    target = jnp.asarray(target)
    params = jnp.asarray(params)
    batched = target.ndim == 3
    if not batched:
        target, params = target[None], params[None]
    b, h, w = target.shape
    n = params.shape[1]
    gy, gx = jnp.mgrid[0:h, 0:w]
    sel = jnp.array(
        [[a, c0, c1] for a in (0, 1) for c0 in (0, 1) for c1 in (0, 1)]
    )  # (8, 3): 0 -> floor, 1 -> ceil
    current = params

    for i in range(n):
        others = jnp.concatenate([current[:, :i], current[:, i + 1 :]], axis=1)
        rest = B.cannon.render(target, others)
        lo, hi = jnp.floor(current[:, i]), jnp.ceil(current[:, i])  # (b, 3)
        corners = jnp.where(sel[None] == 0, lo[:, None], hi[:, None])  # (b, 8, 3)
        r = jnp.clip(corners[..., 0], 1.0, r_max)
        y = jnp.clip(corners[..., 1], 0.0, h - 1)
        x = jnp.clip(corners[..., 2], 0.0, w - 1)
        corners = jnp.stack([r, y, x], axis=-1)
        d2 = (gx[None, None] - corners[:, :, 2, None, None]) ** 2 + (
            gy[None, None] - corners[:, :, 1, None, None]
        ) ** 2
        canvas = jnp.logical_or(rest[:, None] > 0.5, d2 <= corners[:, :, 0, None, None] ** 2)
        losses = jnp.abs(canvas - target[:, None]).sum(axis=(2, 3))  # (b, 8)
        best = jnp.argmin(losses, axis=1)  # (b,)
        current = current.at[:, i].set(corners[jnp.arange(b), best])
    out = current.astype(jnp.int32)
    return out[0] if not batched else out