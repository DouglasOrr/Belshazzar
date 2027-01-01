"""Shared task utilities for the cannon solvers: render, quantise, eval, tour length."""

from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array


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


def quantise(shots: Array, shape: Sequence[int], r_max: int = 64) -> Array:
    """Round (r, y, x) onto the integer grid the hard cannon eval expects.

    ``shape`` is ``(H, W)`` or ``(B, H, W)``; ``shots`` keeps its leading dims.
    The radius is clipped to ``r_max`` and rows/cols to the canvas, then rounded.
    """
    h, w = shape[-2], shape[-1]
    r = jnp.rint(jnp.clip(shots[..., 0], 0.0, r_max))
    y = jnp.rint(jnp.clip(shots[..., 1], 0.0, h - 1))
    x = jnp.rint(jnp.clip(shots[..., 2], 0.0, w - 1))
    return jnp.stack([r, y, x], axis=-1)


def tour_length(shots: np.ndarray) -> float:
    """Euclidean path length of the ordered ``shots`` tour (no return to start).

    ``shots`` -- an ``(N, 3)`` array of ``(radius, row, col)``.
    """
    d = np.diff(shots[:, 1:], axis=0)
    return float(np.hypot(d[:, 0], d[:, 1]).sum())
