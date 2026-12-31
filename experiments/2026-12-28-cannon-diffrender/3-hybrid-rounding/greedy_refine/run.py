"""Greedy placement + 4 shuffle-27 refinement passes at the per-font best beta, on 3 fonts.

For each font: run B.cannon.greedy at 128 shots with its best beta (from the baseline
sweep), then apply greedy_pass 4 times with a shuffled order. Writes one row per
(font, pass) with hard pixel mismatch as a {char: score} dict to out/greedy_refine.jsonl.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from shuffle27.shuffle27 import greedy_pass

import belshazzar as B

OUT = Path(__file__).parent / "out"
BEST_BETA = {
    "handlee-regular": 8.0,
    "permanentmarker-regular": 32.0,
    "merriweather-regular": 8.0,
}
N_SHOTS = 128
PASSES = 4


def _greedy_batch(targets: np.ndarray, beta: float) -> np.ndarray:
    """Greedy shots per glyph, padded to N_SHOTS, as a (B, N, 3) float32 array."""
    padded = []
    for t in targets:
        s = np.asarray(B.cannon.greedy(t, N_SHOTS, beta=beta), dtype=np.float32)
        if len(s) < N_SHOTS:
            fill = np.tile(np.array([[1.0, 0.0, 0.0]], np.float32), (N_SHOTS - len(s), 1))
            s = np.concatenate([s, fill], axis=0)
        padded.append(s[:N_SHOTS])
    return np.stack(padded)


def _run_font(font: str):
    data = B.data.load_font(font)
    targets = np.stack([(p > 127).astype("float32") for p in data["patches"]])
    cps = [int(c) for c in data["glyphs"]]
    beta = BEST_BETA[font]
    shots = _greedy_batch(targets, beta)
    for p in range(PASSES + 1):
        if p > 0:
            shots = greedy_pass(targets, shots, seed=p)
        scores = B.cannon.pixel_mismatch(targets, shots)
        yield {
            "font": font,
            "n_shots": N_SHOTS,
            "beta": beta,
            "pass": p,
            "mismatch": {chr(cp): float(s) for cp, s in zip(cps, scores)},
        }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    done = 0
    total = len(BEST_BETA) * (PASSES + 1)
    with open(OUT / "greedy_refine.jsonl", "w") as f:
        for font in BEST_BETA:
            for r in _run_font(font):
                f.write(json.dumps(r) + "\n")
                f.flush()
                mean = sum(r["mismatch"].values()) / len(r["mismatch"])
                done += 1
                print(f"{font} beta={r['beta']:<5} pass={r['pass']} mean={mean:.5f} ({done}/{total})", flush=True)
    print(f"wrote {done} rows to {OUT / 'greedy_refine.jsonl'}")


if __name__ == "__main__":
    main()