"""Round 1 sweep: {Loss, Param quantisation} at fixed round-0 settings.

Fixed from round 0: Optimiser=Adam, momentum=0.75, Steps=64, Tau=0.5,
Init=structured, lr_schedule=linear, Blend=prod. Always-on axes: shots
{32, 64, 128} and LR powers of two around the Adam anchor 2**-1. Writes one
row per config with hard pixel mismatch as a {char: score} dict to
out/round1.jsonl.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

import belshazzar as B

OUT = Path(__file__).parent / "out"
FONTS = ("handlee-regular", "permanentmarker-regular", "merriweather-regular")
LOSSES = ("l1", "l2")
QUANTISE = ("final", "each")
SHOTS = (32, 64, 128)
LRS = tuple(2.0**p for p in (-2, -1, 0))  # around Adam anchor 2**-1
BLEND = "prod"
OPTIMISER = "adam"
MOMENTUM = 0.75
STEPS = 64
TAU = 0.5
INIT = "structured"
LR_SCHEDULE = "linear"
BASE_SEED = 0


def _seed(font: str, n_shots: int, cp: int) -> int:
    h = hashlib.sha256(f"{BASE_SEED}:{n_shots}:{font}:{cp}".encode()).hexdigest()
    return int(h[:8], 16)


def _run_font(font: str):
    data = B.data.load_font(font)
    targets = np.stack([(p > 127).astype("float32") for p in data["patches"]])
    cps = [int(c) for c in data["glyphs"]]
    for n_shots in SHOTS:
        seeds = np.array([_seed(font, n_shots, cp) for cp in cps], dtype=np.int64)
        for loss in LOSSES:
            for quantise in QUANTISE:
                for lr in LRS:
                    shots = B.cannon.diffr(
                        targets,
                        n_shots,
                        steps=STEPS,
                        lr=lr,
                        tau=TAU,
                        loss=loss,
                        init=INIT,
                        optimiser=OPTIMISER,
                        momentum=MOMENTUM,
                        lr_schedule=LR_SCHEDULE,
                        quantise=quantise,
                        blend=BLEND,
                        seed=seeds,
                    )
                    scores = B.cannon.pixel_mismatch(targets, shots)
                    mismatch = {
                        chr(cp): float(s) for cp, s in zip(cps, scores)
                    }
                    yield {
                        "font": font,
                        "loss": loss,
                        "quantise": quantise,
                        "blend": BLEND,
                        "n_shots": n_shots,
                        "lr": lr,
                        "optimiser": OPTIMISER,
                        "momentum": MOMENTUM,
                        "steps": STEPS,
                        "tau": TAU,
                        "init": INIT,
                        "lr_schedule": LR_SCHEDULE,
                        "mismatch": mismatch,
                    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    done = 0
    total = len(FONTS) * len(SHOTS) * len(LOSSES) * len(QUANTISE) * len(LRS)
    with open(OUT / "round1.jsonl", "w") as f:
        for font in FONTS:
            for row in _run_font(font):
                f.write(json.dumps(row) + "\n")
                f.flush()
                done += 1
                print(f"{font}: {done}/{total}", flush=True)
    print(f"wrote {done} rows to {OUT / 'round1.jsonl'}")


if __name__ == "__main__":
    main()
