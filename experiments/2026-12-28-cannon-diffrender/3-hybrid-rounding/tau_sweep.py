"""GPU tau sweep: hybrid greedy-rounding at 128 shots across 3 fonts, sweeping tau.

Other params follow exploration.md defaults: steps=64, lr=2^-2 (Adam anchor),
lr_schedule=linear, optimiser=adam, momentum=0.75, tau_decay=none, blend=max,
loss=l2, init=structured, quantise=final. Runs diffr to get continuous params,
then greedy_round to the final integer shots. Writes one row per (font, tau) with
hard pixel mismatch as a {char: score} dict to out/tau-sweep.jsonl.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from greedy_round import greedy_round
from jax import Array

import belshazzar as B
from belshazzar.cannon import DiffR

OUT = Path(__file__).parent / "out"
FONTS = ("handlee-regular", "permanentmarker-regular", "merriweather-regular")
TAUS = (0.25, 0.5, 1.0, 2.0)
N_SHOTS = 128
STEPS = 64
LR = 2.0**-2
LR_SCHEDULE = "linear"
OPTIMISER = "adam"
MOMENTUM = 0.75
TAU_DECAY = 1.0
BLEND = "max"
LOSS = "l2"
INIT = "structured"
QUANTISE = "final"
BASE_SEED = 0


def _seed(font: str, n_shots: int, cp: int) -> int:
    h = hashlib.sha256(f"{BASE_SEED}:{n_shots}:{font}:{cp}".encode()).hexdigest()
    return int(h[:8], 16)


def _train(targets: Array, seeds: Array, tau: float) -> Array:
    """Diffr loop returning pre-quantise continuous (B, N, 3) params."""
    params = DiffR._init_structured(targets, N_SHOTS, seeds)
    opt = DiffR._make_optimiser(OPTIMISER, LR, STEPS, MOMENTUM, LR_SCHEDULE)
    state = opt.init(params)
    ratio = TAU_DECAY ** (1 / max(STEPS - 1, 1))
    for i in range(STEPS):
        tau_i = tau * ratio**i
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
    for tau in TAUS:
        params = _train(targets, seeds, tau)
        shots = greedy_round(targets, params)
        scores = B.cannon.pixel_mismatch(targets, shots)
        mismatch = {chr(cp): float(s) for cp, s in zip(cps, scores)}
        yield {
            "font": font,
            "n_shots": N_SHOTS,
            "tau": tau,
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
            "method": "hybrid-round",
            "mismatch": mismatch,
        }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    done = 0
    total = len(FONTS) * len(TAUS)
    with open(OUT / "tau-sweep.jsonl", "w") as f:
        for font in FONTS:
            for row in _run_font(font):
                f.write(json.dumps(row) + "\n")
                f.flush()
                done += 1
                print(f"{font} tau={row['tau']}: {done}/{total}", flush=True)
    print(f"wrote {done} rows to {OUT / 'tau-sweep.jsonl'}")


if __name__ == "__main__":
    main()