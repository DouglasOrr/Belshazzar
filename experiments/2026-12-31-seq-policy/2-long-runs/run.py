"""2-long-runs: policy runs at 1024 and 2048 steps, 2 train fonts, 3 eval fonts.

For each ``steps`` in STEPS, writes the full per-step log incrementally to
out/run-<steps>.jsonl (config header line, then one row per step from the
generator) and the trained model to checkpoints/run-<steps>.eqx via
``save_checkpoint``. Eval: whole-font greedy-rollout final mismatch % on the
two train fonts plus merriweather-regular (untrained); one JSON line per run
appended to out/summary.jsonl. Checkpoints are gitignored.
"""

import json
import time
from pathlib import Path

import jax
import numpy as np

import belshazzar as B

TRAIN_FONTS = ["handlee-regular", "permanentmarker-regular"]
EVAL_FONTS = ["handlee-regular", "permanentmarker-regular", "merriweather-regular"]
SIZE = 32
STEPS = [2**12]
OUT = Path(__file__).parent / "out"
CKPT = Path(__file__).parent / "checkpoints"

BASE = {
    "size": SIZE,
    "n_shots": 16,
    "n_radius": 8,
    "lr": 2**-9,
    "entropy_weight": 2**-6,
    "entropy_schedule": "linear_decay",
    "width": 64,
    "depth": 8,
    "batch": 16,
    "discount": 1.0,
    "beta1": 0.8,
    "beta2": 0.9,
    "wd": 0.0,
    "lr_schedule": "linear_decay",
    "seed": 0,
}

train_data = {f: B.data.load_font(f, size=SIZE) for f in TRAIN_FONTS}
train_patches = np.concatenate([train_data[f]["patches"] for f in TRAIN_FONTS])
targets = {
    f: (B.data.load_font(f, size=SIZE)["patches"] > 127).astype(np.float32)
    for f in EVAL_FONTS
}


def run(steps: int) -> dict:
    tag = f"run-{steps}"
    cfg = dict(BASE, steps=steps)
    print(f"=== {tag} ===", flush=True)
    key = jax.random.key(cfg["seed"])
    model = B.cannon.policy.Model(
        n_shots=cfg["n_shots"],
        n_radius=cfg["n_radius"],
        width=cfg["width"],
        depth=cfg["depth"],
        key=jax.random.fold_in(key, 0x51ED),
    )
    t0 = time.time()
    log_path = OUT / f"{tag}.jsonl"
    with open(log_path, "w") as f:
        f.write(json.dumps(cfg) + "\n")
        for trained, row in B.cannon.policy.train_model(
            model,
            train_patches,
            n_shots=cfg["n_shots"],
            key=jax.random.fold_in(key, 0x71A1),
            steps=cfg["steps"],
            lr=cfg["lr"],
            batch=cfg["batch"],
            discount=cfg["discount"],
            entropy_weight=cfg["entropy_weight"],
            entropy_schedule=cfg["entropy_schedule"],
            beta1=cfg["beta1"],
            beta2=cfg["beta2"],
            wd=cfg["wd"],
            lr_schedule=cfg["lr_schedule"],
            progress=False,
        ):
            model = trained
            f.write(json.dumps(row) + "\n")
            if row["step"] % 64 == 0:
                print(f"step {row['step']}: loss={row['loss']:.3f} "
                      f"mismatch={row['final_mismatch']:.3f}", flush=True)

    B.cannon.policy.save_checkpoint(CKPT / f"{tag}.eqx", model)
    elapsed = time.time() - t0
    print(f"trained in {elapsed:.1f}s; saved {tag}.eqx", flush=True)

    summary = {"tag": tag, **cfg, "train_seconds": round(elapsed, 1)}
    mismatches = []
    for f in EVAL_FONTS:
        states, _ = B.cannon.policy.greedy_rollout(model, targets[f], cfg["n_shots"])
        mm = float(100 * B.cannon.policy.mismatch(states[:, -1], targets[f]).mean())
        mismatches.append(mm)
        summary[f"final_mismatch_{f.removesuffix('-regular')}"] = round(mm, 4)
    summary["final_mismatch_mean"] = round(float(np.mean(mismatches)), 4)
    print(json.dumps(summary, sort_keys=True), flush=True)
    with open(OUT / "summary.jsonl", "a") as f:
        f.write(json.dumps(summary) + "\n")
    return summary


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    for steps in STEPS:
        run(steps)


if __name__ == "__main__":
    main()
