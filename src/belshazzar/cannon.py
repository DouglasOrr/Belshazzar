"""Cannon functions that fire disks of paint to reproduce a raster target."""

from collections.abc import Sequence

import jax.numpy as jnp
import numpy as np
from jax import Array


def render(target: Array, shots: Array) -> Array:
    """Paint the ordered ``shots`` onto ``target`` and return the canvas array.

    ``shots`` is an ``(N, 3)`` array of ``(radius, row, col)``.
    """
    C = jnp.zeros_like(target)
    for shot in shots:
        r, cy, cx = (int(v) for v in shot)
        y, x = jnp.ogrid[-r : r + 1, -r : r + 1]
        m = x * x + y * y <= r * r
        C = C.at[cy - r : cy + r + 1, cx - r : cx + r + 1].set(
            jnp.maximum(C[cy - r : cy + r + 1, cx - r : cx + r + 1], m)
        )
    return C


def cost(target: Array, shots: Array) -> tuple[Array, Array]:
    """Return ``(pixel mismatch ratio, total tour length)``.

    ``shots`` is an ``(N, 3)`` array of ``(radius, row, col)``. The mismatch
    ratio is the fraction of pixels that differ from the target. The tour
    length is the sum of Euclidean distances between consecutive shot centers,
    so it depends on shot order.
    """
    C = render(target, shots)
    n = target.shape[0]
    mismatch = jnp.abs(C - target).sum() / (n * n)
    tour = jnp.zeros(())
    prev = None
    for shot in shots:
        if prev is not None:
            tour = tour + jnp.hypot(shot[1] - prev[1], shot[2] - prev[2])
        prev = shot
    return mismatch, tour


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
