"""E1 QAT paint-split: same best-128 config trained with quantise='each' (STE).

Compares the same render stages as e1_paint_split.py (soft-pre, r-only,
x,y-only, all, hard) but for params trained with the straight-through
estimator, so the optimiser sees quantised canvases in the loss. Writes rows
with method='e1-qat' to out/e1-paint-split.jsonl, merged into the existing
file (greedy rows retained).
"""

import json

import belshazzar as B
import numpy as np
from belshazzar.cannon import DiffR
from e1_paint_split import (
    FONT,
    N_SHOTS,
    OUT,
    _quantise_r,
    _quantise_xy,
    _render_fraction,
    _seed,
    _soft_fraction,
    _train,
)

TRAIN_QUANTISE = "each"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = B.data.load_font(FONT)
    targets = np.stack([(p > 127).astype("float32") for p in data["patches"]])
    cps = [int(c) for c in data["glyphs"]]

    seeds = np.array([_seed(N_SHOTS, cp) for cp in cps], dtype=np.int64)
    params = _train(targets, N_SHOTS, seeds, quantise=TRAIN_QUANTISE)
    qparams = np.asarray(DiffR._quantise(params, targets))
    qr = np.asarray(_quantise_r(params, targets))
    qxy = np.asarray(_quantise_xy(params, targets))

    acc: dict = {}
    for i, cp in enumerate(cps):
        t = targets[i]
        ch = chr(cp)
        for render, p, frac in [
            ("soft-pre", np.asarray(params[i]), _soft_fraction),
            ("soft-post-r", qr[i], _soft_fraction),
            ("soft-post-xy", qxy[i], _soft_fraction),
            ("soft-post", qparams[i], _soft_fraction),
            ("hard", qparams[i], _render_fraction),
        ]:
            m, e = frac(t, p)
            key = ("e1-qat", render, None)
            acc.setdefault(key, {}).setdefault("missing", {})[ch] = m
            acc[key]["extra"][ch] = e
        if (i + 1) % 16 == 0 or i + 1 == len(cps):
            print(f"{i + 1}/{len(cps)} glyphs", flush=True)

    path = OUT / "e1-paint-split.jsonl"
    with open(path) as f:
        acc.update(
            {
                (r["method"], r["render"], r.get("beta")): r
                for r in map(json.loads, f)
                if r["method"] != "e1-qat"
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
