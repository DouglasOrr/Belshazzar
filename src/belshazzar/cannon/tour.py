"""Tour optimisation: order shots to minimise the drawing path length."""

import numpy as np

from .task import tour_length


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
