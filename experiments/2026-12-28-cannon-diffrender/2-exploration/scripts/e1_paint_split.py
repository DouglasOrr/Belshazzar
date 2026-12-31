"""E1 paint-split: missing/extra for pre/post-quantise soft and hard renders.

Re-runs the best 128-shot E1 config (tau=0.5, lr=0.5, blend=max) on handlee,
capturing pre-quantise params, and compares canvases against the target:
soft render pre-quantise, soft render post-quantise with all / only-r
(rint, floor, nearest-area) / only-{x,y} quantisation, and hard render
post-quantise. Also runs the greedy baseline over its beta grid (skip via
RUN_GREEDY, merging retained greedy rows from the existing output file).
Writes one row per (glyph, method, render) with missing/extra pixel
fractions to out/e1-paint-split.jsonl.
"""

import hashlib
import json
from pathlib import Path

import belshazzar as B
import jax.numpy as jnp
import numpy as np
from belshazzar.cannon import DiffR
from jax import Array

OUT = Path(__file__).parent.parent / "out"
FONT = "handlee-regular"
N_SHOTS = 128
STEPS = 64
LR = 0.5
TAU = 0.5
LOSS = "l2"
INIT = "structured"
OPTIMISER = "adam"
MOMENTUM = 0.75
LR_SCHEDULE = "linear"
TAU_DECAY = 1.0
QUANTISE = "final"
BLEND = "max"
BASE_SEED = 0
BETAS = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
THRESH = 0.5
RUN_GREEDY = False


def _seed(n_shots: int, cp: int) -> int:
    h = hashlib.sha256(f"{BASE_SEED}:{n_shots}:{FONT}:{cp}".encode()).hexdigest()
    return int(h[:8], 16)


def _train(target: Array, n_shots: int, seeds: Array, quantise: str = QUANTISE) -> Array:
    """Same loop as B.cannon.diffr, but returns pre-quantise params."""
    params = DiffR._init_structured(target, n_shots, seeds)
    opt = DiffR._make_optimiser(OPTIMISER, LR, STEPS, MOMENTUM, LR_SCHEDULE)
    state = opt.init(params)
    ratio = TAU_DECAY ** (1 / max(STEPS - 1, 1))
    for i in range(STEPS):
        tau_i = TAU * ratio**i
        params, state = DiffR._step(
            params,
            target,
            tau_i,
            state,
            LR,
            optimiser=OPTIMISER,
            momentum=MOMENTUM,
            lr_schedule=LR_SCHEDULE,
            steps=STEPS,
            quantise=quantise,
            loss=LOSS,
            blend=BLEND,
        )
    return params


def _split(target: np.ndarray, canvas: np.ndarray) -> tuple[float, float]:
    """(missing, extra) pixel fractions for one binary target/canvas pair.

    Soft canvases are thresholded with ``>=`` so boundary pixels at exactly 0.5
    count as covered, matching the hard render's closed-disk ``d2 <= r**2``.
    """
    t = target > THRESH
    c = canvas >= THRESH
    missing = (t & ~c).sum()
    extra = (c & ~t).sum()
    return float(missing) / t.size, float(extra) / t.size


def _render_fraction(target: np.ndarray, shots: np.ndarray) -> tuple[float, float]:
    """(missing, extra) fractions for the hard render of ``shots``."""
    canvas = np.asarray(B.cannon.render(target[None], shots[None])[0])
    return _split(target, canvas)


def _soft_fraction(target: np.ndarray, params: np.ndarray) -> tuple[float, float]:
    """(missing, extra) fractions for the soft render of ``params``."""
    canvas = np.asarray(DiffR._soft_render(params[None], target[None], TAU, BLEND)[0])
    return _split(target, canvas)


def _quantise_r(params: Array, target: Array) -> Array:
    """Round only radius, keeping (y, x) continuous."""
    r = jnp.rint(jnp.clip(params[..., 0], 1.0, 64.0))
    return jnp.stack([r, params[..., 1], params[..., 2]], axis=-1)


def _quantise_r_floor(params: Array, target: Array) -> Array:
    """Floor only radius, keeping (y, x) continuous."""
    r = jnp.floor(jnp.clip(params[..., 0], 1.0, 64.0))
    return jnp.stack([r, params[..., 1], params[..., 2]], axis=-1)


def _quantise_r_area(params: Array, target: Array) -> Array:
    """Round radius to nearest in area, keeping (y, x) continuous.

    Disk area is a function of r^2, so pick the integer radius minimising
    |r'^2 - r^2|: round up only when r^2 exceeds the midpoint of n^2 and
    (n+1)^2, which biases down.
    """
    r = jnp.clip(params[..., 0], 1.0, 64.0)
    n = jnp.floor(r)
    r_area = jnp.where(r * r > (n * n + (n + 1) ** 2) / 2.0, n + 1, n)
    return jnp.stack([r_area, params[..., 1], params[..., 2]], axis=-1)


def _quantise_xy(params: Array, target: Array) -> Array:
    """Round only (y, x), keeping radius continuous."""
    y = jnp.rint(jnp.clip(params[..., 1], 0.0, target.shape[-2] - 1))
    x = jnp.rint(jnp.clip(params[..., 2], 0.0, target.shape[-1] - 1))
    return jnp.stack([params[..., 0], y, x], axis=-1)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = B.data.load_font(FONT)
    targets = np.stack([(p > 127).astype("float32") for p in data["patches"]])
    cps = [int(c) for c in data["glyphs"]]

    seeds = np.array([_seed(N_SHOTS, cp) for cp in cps], dtype=np.int64)
    params = _train(targets, N_SHOTS, seeds)
    qparams = np.asarray(DiffR._quantise(params, targets))
    qr = np.asarray(_quantise_r(params, targets))
    qr_floor = np.asarray(_quantise_r_floor(params, targets))
    qr_area = np.asarray(_quantise_r_area(params, targets))
    qxy = np.asarray(_quantise_xy(params, targets))

    acc: dict = {}
    for i, cp in enumerate(cps):
        t = targets[i]
        ch = chr(cp)
        for render, p, frac in [
            ("soft-pre", np.asarray(params[i]), _soft_fraction),
            ("soft-post-r", qr[i], _soft_fraction),
            ("soft-post-r-floor", qr_floor[i], _soft_fraction),
            ("soft-post-r-area", qr_area[i], _soft_fraction),
            ("soft-post-xy", qxy[i], _soft_fraction),
            ("soft-post", qparams[i], _soft_fraction),
            ("hard", qparams[i], _render_fraction),
        ]:
            key = ("e1", render, None)
            m, e = frac(t, p)
            acc.setdefault(key, {}).setdefault("missing", {})[ch] = m
            acc[key]["extra"][ch] = e
        if RUN_GREEDY:
            for beta in BETAS:
                shots = B.cannon.greedy(t, N_SHOTS, beta=beta)
                m, e = _render_fraction(t, shots)
                key = ("greedy", "hard", beta)
                acc.setdefault(key, {}).setdefault("missing", {})[ch] = m
                acc[key]["extra"][ch] = e
        if (i + 1) % 16 == 0 or i + 1 == len(cps):
            print(f"{i + 1}/{len(cps)} glyphs", flush=True)

    path = OUT / "e1-paint-split.jsonl"
    if not RUN_GREEDY and path.exists():
        with open(path) as f:
            acc.update(
                {
                    (r["method"], r["render"], r.get("beta")): r
                    for r in map(json.loads, f)
                    if r["method"] == "greedy"
                }
            )
    rows = [
        {"font": FONT, "method": m, "render": r, **({"beta": b} if b is not None else {}), **v}
        for (m, r, b), v in sorted(acc.items())
    ]
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"wrote {len(rows)} rows to {path}")


if __name__ == "__main__":
    main()
