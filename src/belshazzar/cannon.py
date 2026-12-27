"""Cannon functions that fire disks of paint to reproduce a raster target."""

from collections.abc import Sequence

import jax.numpy as jnp
import numpy as np
from jax import Array

# ----------------------------------------------------------------------------
# Task / General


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


def pixel_mismatch(target: Array, shots: Array) -> Array:
    """Fraction of ``target`` pixels not covered exactly by the painted canvas.

    ``shots`` -- an ``(N, 3)`` array of ``(radius, row, col)``; the result is
    independent of shot order.
    """
    C = render(target, shots)
    n = target.shape[0]
    return jnp.abs(C - target).sum() / (n * n)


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
