"""E1 sweep: Handlee {tau × shots × lr} at exploration defaults.

Fixed: steps=64, loss=l2, init=structured, optimiser=adam, momentum=0.75,
lr_schedule=linear, tau_decay=none, quantise=final, blend=max. Writes one row
per config with hard pixel mismatch as a {char: score} dict to out/e1.jsonl.
"""

import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np

import belshazzar as B

OUT = Path(__file__).parent.parent / "out"
FONT = "handlee-regular"
SHOTS = (32, 64, 128)
TAUS = (0.25, 0.5, 1.0, 2.0)
LRS = tuple(2.0**p for p in (-4, -3, -2, -1, 0))
STEPS = 64
LOSS = "l2"
INIT = "structured"
OPTIMISER = "adam"
MOMENTUM = 0.75
LR_SCHEDULE = "linear"
TAU_DECAY = 1.0
QUANTISE = "final"
BLEND = "max"
BASE_SEED = 0


def _seed(n_shots: int, cp: int) -> int:
    h = hashlib.sha256(f"{BASE_SEED}:{n_shots}:{FONT}:{cp}".encode()).hexdigest()
    return int(h[:8], 16)


def _configs():
    yield from product(SHOTS, TAUS, LRS)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = B.data.load_font(FONT)
    targets = np.stack([(p > 127).astype("float32") for p in data["patches"]])
    cps = [int(c) for c in data["glyphs"]]
    seeds_by_shots = {
        n: np.array([_seed(n, cp) for cp in cps], dtype=np.int64) for n in SHOTS
    }

    done = 0
    total = len(SHOTS) * len(TAUS) * len(LRS)
    with open(OUT / "e1.jsonl", "w") as f:
        for n_shots, tau, lr in _configs():
            shots = B.cannon.diffr(
                targets,
                n_shots,
                steps=STEPS,
                lr=lr,
                tau=tau,
                loss=LOSS,
                init=INIT,
                optimiser=OPTIMISER,
                momentum=MOMENTUM,
                lr_schedule=LR_SCHEDULE,
                tau_decay=TAU_DECAY,
                quantise=QUANTISE,
                blend=BLEND,
                seed=seeds_by_shots[n_shots],
            )
            scores = B.cannon.pixel_mismatch(targets, shots)
            mismatch = {chr(cp): float(s) for cp, s in zip(cps, scores)}
            row = {
                "font": FONT,
                "n_shots": n_shots,
                "tau": tau,
                "lr": lr,
                "steps": STEPS,
                "loss": LOSS,
                "init": INIT,
                "optimiser": OPTIMISER,
                "momentum": MOMENTUM,
                "lr_schedule": LR_SCHEDULE,
                "tau_decay": TAU_DECAY,
                "quantise": QUANTISE,
                "blend": BLEND,
                "mismatch": mismatch,
            }
            f.write(json.dumps(row) + "\n")
            f.flush()
            done += 1
            print(f"{done}/{total}: shots={n_shots} tau={tau} lr={lr}", flush=True)
    print(f"wrote {done} rows to {OUT / 'e1.jsonl'}")


if __name__ == "__main__":
    main()
