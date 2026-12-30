"""Round 2 sweep: {Optimiser, Momentum, LR schedule, Steps} at round-1 settings.

Fixed from round 1: Loss=l2, Quantise=final, Tau=0.5, Init=structured, Blend=prod,
shots {32, 128}. LR is powers of 4 around per-optimiser anchors (Adam 2**-2, SGD
2**-4, SGDM 2**-4 * (1-momentum)); SGD has no momentum axis. Writes one row per
config with hard pixel mismatch as a {char: score} dict to out/round2.jsonl.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

import belshazzar as B

OUT = Path(__file__).parent / "out"
FONTS = ("handlee-regular", "permanentmarker-regular", "merriweather-regular")
SHOTS = (32, 128)
OPTIMISERS = ("sgd", "sgdm", "adam")
MOMENTUMS = (0.5, 0.75, 0.875)
SCHEDULES = ("constant", "linear")
STEPS = (32, 64, 128, 256)
LOSS = "l2"
TAU = 0.5
INIT = "structured"
QUANTISE = "final"
BLEND = "prod"
BASE_SEED = 0
ANCHOR = {"adam": 2.0**-2, "sgd": 2.0**-4}


def _lrs(optimiser: str, momentum: float) -> tuple[float, float, float]:
    anchor = 2.0**-4 * (1 - momentum) if optimiser == "sgdm" else ANCHOR[optimiser]
    return (anchor / 4.0, anchor, anchor * 4.0)


def _configs():
    for optimiser in OPTIMISERS:
        moments = MOMENTUMS if optimiser != "sgd" else (None,)
        for momentum in moments:
            for schedule in SCHEDULES:
                for steps in STEPS:
                    for lr in _lrs(optimiser, momentum or 0.0):
                        yield optimiser, momentum, schedule, steps, lr


def _seed(font: str, n_shots: int, cp: int) -> int:
    h = hashlib.sha256(f"{BASE_SEED}:{n_shots}:{font}:{cp}".encode()).hexdigest()
    return int(h[:8], 16)


def _run_font(font: str):
    data = B.data.load_font(font)
    targets = np.stack([(p > 127).astype("float32") for p in data["patches"]])
    cps = [int(c) for c in data["glyphs"]]
    for n_shots in SHOTS:
        seeds = np.array([_seed(font, n_shots, cp) for cp in cps], dtype=np.int64)
        for optimiser, momentum, schedule, steps, lr in _configs():
            shots = B.cannon.diffr(
                targets,
                n_shots,
                steps=steps,
                lr=lr,
                tau=TAU,
                loss=LOSS,
                init=INIT,
                optimiser=optimiser,
                momentum=momentum or 0.0,
                lr_schedule=schedule,
                quantise=QUANTISE,
                blend=BLEND,
                seed=seeds,
            )
            scores = B.cannon.pixel_mismatch(targets, shots)
            mismatch = {chr(cp): float(s) for cp, s in zip(cps, scores)}
            yield {
                "font": font,
                "optimiser": optimiser,
                "momentum": momentum,
                "lr_schedule": schedule,
                "steps": steps,
                "lr": lr,
                "n_shots": n_shots,
                "loss": LOSS,
                "tau": TAU,
                "init": INIT,
                "quantise": QUANTISE,
                "blend": BLEND,
                "mismatch": mismatch,
            }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    done = 0
    total = len(FONTS) * len(SHOTS) * sum(1 for _ in _configs())
    with open(OUT / "round2.jsonl", "w") as f:
        for font in FONTS:
            for row in _run_font(font):
                f.write(json.dumps(row) + "\n")
                f.flush()
                done += 1
                print(f"{font}: {done}/{total}", flush=True)
    print(f"wrote {done} rows to {OUT / 'round2.jsonl'}")


if __name__ == "__main__":
    main()
