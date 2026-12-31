"""Grow-train, then 8-option greedy round, then 4 shuffle-27 refinement passes, on 3 fonts.

Stages: grow_train -> round-nearest -> greedy-round-8 -> refine 1..4. Writes one row
per (font, stage) with hard pixel mismatch as a {char: score} dict to out/grow.jsonl.
"""

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from greedy_round import greedy_round
from grow import grow_train
from shuffle27.shuffle27 import greedy_pass

import belshazzar as B
from belshazzar.cannon import DiffR

OUT = Path(__file__).parent / "out"
FONTS = ("handlee-regular", "permanentmarker-regular", "merriweather-regular")
N_SHOTS = 128
STEPS = 256
GROW_EVERY = 2
FINAL_STEPS = 16
TAU = 0.5
LR = 2.0**-2
LR_SCHEDULE = "linear"
OPTIMISER = "adam"
MOMENTUM = 0.75
BLEND = "max"
LOSS = "l2"
BASE_SEED = 0


def _font_seed(font: str, n_shots: int) -> int:
    h = hashlib.sha256(f"{BASE_SEED}:{n_shots}:{font}".encode()).hexdigest()
    return int(h[:8], 16)


def _run_font(font: str):
    data = B.data.load_font(font)
    targets = np.stack([(p > 127).astype("float32") for p in data["patches"]])
    cps = [int(c) for c in data["glyphs"]]

    params = grow_train(
        targets,
        N_SHOTS,
        steps=STEPS,
        grow_every=GROW_EVERY,
        final_steps=FINAL_STEPS,
        tau=TAU,
        lr=LR,
        lr_schedule=LR_SCHEDULE,
        optimiser=OPTIMISER,
        momentum=MOMENTUM,
        blend=BLEND,
        loss=LOSS,
        seed=_font_seed(font, N_SHOTS),
    )

    def row(stage: str, shots) -> dict:
        scores = B.cannon.pixel_mismatch(targets, shots)
        return {
            "font": font,
            "n_shots": N_SHOTS,
            "stage": stage,
            "tau": TAU,
            "mismatch": {chr(cp): float(s) for cp, s in zip(cps, scores)},
        }

    rows = [row("round-nearest", DiffR._quantise(params, targets))]
    g8 = greedy_round(targets, params)
    rows.append(row("greedy-round-8", g8))
    cur = g8
    for p in range(1, 5):
        cur = greedy_pass(targets, cur, seed=p)
        rows.append(row(f"refine-{p}", cur))
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    done = 0
    total = len(FONTS) * 6
    with open(OUT / "grow.jsonl", "w") as f:
        for font in FONTS:
            for r in _run_font(font):
                f.write(json.dumps(r) + "\n")
                f.flush()
                mean = sum(r["mismatch"].values()) / len(r["mismatch"])
                done += 1
                print(f"{font} {r['stage']:15s} mean={mean:.5f} ({done}/{total})", flush=True)
    print(f"wrote {done} rows to {OUT / 'grow.jsonl'}")


if __name__ == "__main__":
    main()