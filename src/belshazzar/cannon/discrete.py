"""Discrete (hard) solvers: greedy placement and local refinement."""

from collections.abc import Sequence
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .task import quantise


def greedy(
    target: np.ndarray,
    n_shots: int,
    beta: float = 1.0,
    radii: Sequence[int] = tuple(range(33)),
    pad_shots: bool = False,
) -> np.ndarray:
    """Greedily place disks minimising a beta-weighted pixel loss.

    Each step picks the ball with the best loss reduction: +1 for newly
    covered ink, ``-beta`` for newly covered background. If ``pad_shots`` and
    the budget is unused, fill the remainder with radius-0 dots that don't
    improve the loss, but maybe useful in further optimisation.
    Returns an ordered ``(N, 3)`` array of ``(radius, row, col)`` shots.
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
        y0, y1 = max(cy - r, 0), min(cy + r + 1, n)
        x0, x1 = max(cx - r, 0), min(cx + r + 1, n)
        my0, my1 = y0 - cy + r, y1 - cy + r
        mx0, mx1 = x0 - cx + r, x1 - cx + r
        C[y0:y1, x0:x1] = np.maximum(C[y0:y1, x0:x1], m[my0:my1, mx0:mx1])
        shots.append((r, cy, cx))

    if pad_shots and len(shots) < n_shots:
        ink = t > 0.5
        ys, xs = np.nonzero(ink)
        cy, cx = (ys.mean() if ys.size else 0.0, xs.mean() if xs.size else 0.0)
        while len(shots) < n_shots:
            uncovered = (~(C > 0.5)) & ink
            if not uncovered.any():
                break
            uy, ux = np.nonzero(uncovered)
            j = int(np.argmax(np.hypot(uy - cy, ux - cx)))
            y, x = int(uy[j]), int(ux[j])
            shots.append((0, y, x))
            C[y, x] = 1.0
    return np.asarray(shots, dtype=np.float32)


def _neighbour_offsets(mode: Literal["joint", "coordinate"]) -> Array:
    """(dr, dy, dx) candidates for one shot; identity first so ties stay put."""
    vals = jnp.array([-1.0, 0.0, 1.0])
    grid = jnp.stack(jnp.meshgrid(vals, vals, vals, indexing="ij"), axis=-1).reshape(
        -1, 3
    )
    if mode == "coordinate":
        axes = jnp.eye(3)
        return jnp.concatenate([jnp.zeros((1, 3)), axes, -axes])
    stay = ~jnp.all(grid == 0, axis=-1)
    return jnp.concatenate([jnp.zeros((1, 3)), grid[stay]])


def _coverage(shots: Array, gy: Array, gx: Array) -> Array:
    """Per-pixel coverage count of batched ``shots``, one scan over the shots."""

    def step(cov: Array, i: Array) -> tuple:
        s = shots[:, i]
        d2 = (gx[None] - s[:, 2, None, None]) ** 2 + (
            gy[None] - s[:, 1, None, None]
        ) ** 2
        return cov + (d2 <= s[:, 0, None, None] ** 2), None

    init = jnp.zeros((shots.shape[0], gy.shape[0], gy.shape[1]), dtype=jnp.int32)
    return jax.lax.scan(step, init, jnp.arange(shots.shape[1]))[0]


@jax.jit(static_argnames=("r_max",))
def _refine_pass(
    target: Array,
    shots: Array,
    cov: Array,
    offsets: Array,
    order: Array,
    r_max: int,
) -> tuple:
    """One greedy walk over the shots in ``order``, each replaced by its best
    ``offsets``-neighbour on the hard loss; coverage is updated incrementally."""

    def step(carry: tuple, pos: Array) -> tuple:
        cov, shots = carry
        s = shots[:, order[pos]]
        d2 = (gx[None] - s[:, 2, None, None]) ** 2 + (
            gy[None] - s[:, 1, None, None]
        ) ** 2
        disk = d2 <= s[:, 0, None, None] ** 2
        rest = cov > disk
        cand = s[:, None, :] + offsets[None]
        cand = jnp.stack(
            [
                jnp.clip(cand[..., 0], 0.0, r_max),
                jnp.clip(cand[..., 1], 0.0, h - 1),
                jnp.clip(cand[..., 2], 0.0, w - 1),
            ],
            axis=-1,
        )
        d2c = (gx[None, None] - cand[..., 2, None, None]) ** 2 + (
            gy[None, None] - cand[..., 1, None, None]
        ) ** 2
        canvas = rest[:, None] | (d2c <= cand[..., 0, None, None] ** 2)
        losses = jnp.abs(canvas - target[:, None]).sum(axis=(2, 3))
        best = jnp.argmin(losses, axis=1)
        new_s = cand[jnp.arange(b), best]
        d2n = (gx[None] - new_s[:, 2, None, None]) ** 2 + (
            gy[None] - new_s[:, 1, None, None]
        ) ** 2
        shots = shots.at[:, order[pos]].set(new_s)
        cov = cov - disk + (d2n <= new_s[:, 0, None, None] ** 2)
        return (cov, shots), None

    b, n, _ = shots.shape
    h, w = target.shape[-2:]
    gy, gx = jnp.mgrid[0:h, 0:w]
    (cov, shots), _ = jax.lax.scan(step, (cov, shots), jnp.arange(n))
    return shots, cov


def refine(
    target: Array,
    shots: Array,
    *,
    mode: Literal["joint", "coordinate"],
    passes: int,
    shuffle: bool = True,
    seed: int = 0,
    r_max: int = 64,
) -> Array:
    """Local refinement of integer (r, y, x) shots against the hard render loss.

    Repeatedly walks the shots, each time replacing the shot at hand with the
    neighbour of its current (r, y, x) that minimises hard pixel mismatch
    against ``target``. Cost is evaluated from a running per-pixel coverage
    count instead of re-rendering all other shots, so a whole pass is a single
    compiled scan with all batch samples handled together; loss is monotone
    non-increasing within and across passes.

    ``target`` is (H, W) or (B, H, W) binary; ``shots`` is (N, 3) or (B, N, 3),
    matched to target's leading dims and rounded to the integer canvas first
    (typical input is ``greedy`` or ``diffr`` output). ``mode`` picks the local
    neighbourhood: 'joint' tries all 27 (-1/0/+1)^3 combinations of (r, y, x);
    'coordinate' tries only the 7 axis-aligned moves, each single coordinate
    shifted by +-1. ``passes`` repeats the walk; ``shuffle`` permutes the
    processing order with a fresh key per pass so the greedy order varies
    between passes. Returns refined (N, 3) or (B, N, 3) shots.
    """
    target, shots = jnp.asarray(target), jnp.asarray(shots)
    batched = target.ndim == 3
    if not batched:
        target, shots = target[None], shots[None]
    h, w = target.shape[-2:]
    shots = quantise(shots, target.shape, r_max=r_max)
    offsets = _neighbour_offsets(mode)
    cov = _coverage(shots, *jnp.mgrid[0:h, 0:w])
    for p in range(passes):
        if shuffle:
            order = jax.random.permutation(
                jax.random.fold_in(jax.random.key(seed), p), shots.shape[1]
            )
        else:
            order = jnp.arange(shots.shape[1])
        shots, cov = _refine_pass(target, shots, cov, offsets, order, r_max)
    return shots[0] if not batched else shots
