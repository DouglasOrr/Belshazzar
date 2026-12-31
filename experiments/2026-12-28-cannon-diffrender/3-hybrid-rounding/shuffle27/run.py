"""Shuffle-27 local search: start from diffr round-nearest, 4 shuffled passes, report error each.

Runs diffr at 128 shots (exploration.md defaults, tau=0.5) to get continuous params,
rounds to nearest integers, then applies greedy_pass 4 times with a shuffled order
each. Writes one row per (font, pass) with hard pixel mismatch as a {char: score}
dict to out/shuffle27.jsonl.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from jax import Array
from shuffle27 import greedy_pass

import belshazzar as B
from belshazzar.cannon import DiffR

OUT = Path(__file__).parent / "out"
FONTS = ("handlee-regular", "permanentmarker-regular", "merriweather-regular")
N_SHOTS = 128
STEPS = 64
LR = 2.0**-2
LR_SCHEDULE = "linear"
OPTIMISER = "adam"
MOMENTUM = 0.75
TAU = 0.5
TAU_DECAY = 1.0
BLEND = "max"
LOSS = "l2"
INIT = "structured"
QUANTISE = "final"
PASSES = 4
BASE_SEED = 0


def _seed(font: str, n_shots: int, cp: int) -> int:
    h = hashlib.sha256(f"{BASE_SEED}:{n_shots}:{font}:{cp}".encode()).hexdigest()
    return int(h[:8], 16)


def _train(targets: Array, seeds: Array) -> Array:
    """Diffr loop returning pre-quantise continuous (B, N, 3) params."""
    params = DiffR._init_structured(targets, N_SHOTS, seeds)
    opt = DiffR._make_optimiser(OPTIMISER, LR, STEPS, MOMENTUM, LR_SCHEDULE)
    state = opt.init(params)
    ratio = TAU_DECAY ** (1 / max(STEPS - 1, 1))
    for i in range(STEPS):
        tau_i = TAU * ratio**i
        params, state = DiffR._step(
            params,
            targets,
            tau_i,
            state,
            LR,
            optimiser=OPTIMISER,
            momentum=MOMENTUM,
            lr_schedule=LR_SCHEDULE,
            steps=STEPS,
            quantise=QUANTISE,
            loss=LOSS,
            blend=BLEND,
        )
    return params


def _run_font(font: str):
    data = B.data.load_font(font)
    targets = np.stack([(p > 127).astype("float32") for p in data["patches"]])
    cps = [int(c) for c in data["glyphs"]]
    seeds = np.array([_seed(font, N_SHOTS, cp) for cp in cps], dtype=np.int64)
    params = _train(targets, seeds)
    shots = DiffR._quantise(params, targets)
    for p in range(PASSES + 1):
        if p > 0:
            shots = greedy_pass(targets, shots, BASE_SEED + p)
        scores = B.cannon.pixel_mismatch(targets, shots)
        mismatch = {chr(cp): float(s) for cp, s in zip(cps, scores)}
        yield {
            "font": font,
            "n_shots": N_SHOTS,
            "pass": p,
            "tau": TAU,
            "steps": STEPS,
            "lr": LR,
            "lr_schedule": LR_SCHEDULE,
            "optimiser": OPTIMISER,
            "momentum": MOMENTUM,
            "tau_decay": TAU_DECAY,
            "blend": BLEND,
            "loss": LOSS,
            "init": INIT,
            "quantise": QUANTISE,
            "method": "shuffle27",
            "mismatch": mismatch,
        }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    done = 0
    total = len(FONTS) * (PASSES + 1)
    with open(OUT / "shuffle27.jsonl", "w") as f:
        for font in FONTS:
            for row in _run_font(font):
                f.write(json.dumps(row) + "\n")
                f.flush()
                done += 1
                print(f"{font} pass={row['pass']}: {done}/{total}", flush=True)
    print(f"wrote {done} rows to {OUT / 'shuffle27.jsonl'}")


if __name__ == "__main__":
    main()