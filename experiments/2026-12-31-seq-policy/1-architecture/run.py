"""1-architecture: late shots-remaining conditioning on a mix of fonts.

Trains the current policy (always late shots-remaining conditioning) on a
concat of handlee-regular + permanentmarker-regular at 32. Each run is logged
as one line of JSON. Eval: whole-font greedy-rollout final mismatch % per font,
plus the average reward over the last 16 training steps. The 12-line
injection-point ablation (nocond/early/late/block × 3 seeds) was completed and
is preserved in out/shots-conditioning.jsonl; this script now reproduces the single
late-conditioned arm.
"""

import json
import time
from pathlib import Path

import numpy as np

import belshazzar as B

FONTS = ["handlee-regular", "permanentmarker-regular"]
SIZE = 32
OUT = Path(__file__).parent / "out"

# Recommended config from 0-initial-explore (whole-font greedy mismatch 5.05%).
BASE = {
    "size": SIZE,
    "n_shots": 16,
    "n_radius": 8,
    "steps": 2**9,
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
}

SEEDS = [0, 1, 2]
TAG = "late"

data = {f: B.data.load_font(f, size=SIZE) for f in FONTS}
train_patches = np.concatenate([data[f]["patches"] for f in FONTS])
targets = {f: (data[f]["patches"] > 127).astype(np.float32) for f in FONTS}


def run(cfg: dict) -> dict:
    t0 = time.time()
    model, log = B.cannon.policy.train(
        train_patches,
        n_shots=cfg["n_shots"],
        n_radius=cfg["n_radius"],
        steps=cfg["steps"],
        lr=cfg["lr"],
        entropy_weight=cfg["entropy_weight"],
        entropy_schedule=cfg["entropy_schedule"],
        width=cfg["width"],
        depth=cfg["depth"],
        batch=cfg["batch"],
        discount=cfg["discount"],
        beta1=cfg["beta1"],
        beta2=cfg["beta2"],
        wd=cfg["wd"],
        lr_schedule=cfg["lr_schedule"],
        seed=cfg["seed"],
        progress=False,
    )
    row = dict(cfg, train_seconds=round(time.time() - t0, 1))
    row["final_reward_16"] = round(float(np.mean([e["reward"] for e in log[-16:]])), 5)
    mismatches = []
    for f in FONTS:
        states, _ = B.cannon.policy.greedy_rollout(model, targets[f], cfg["n_shots"])
        mm = float(100 * B.cannon.policy.mismatch(states[:, -1], targets[f]).mean())
        mismatches.append(mm)
        row[f"final_mismatch_{f.removesuffix('-regular')}"] = round(mm, 4)
    row["final_mismatch_mean"] = round(float(np.mean(mismatches)), 4)
    return row


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, seed in enumerate(SEEDS):
        cfg = dict(BASE, tag=TAG, seed=seed)
        print(f"[{i + 1}/{len(SEEDS)}] {TAG}_seed{seed}", flush=True)
        row = run(cfg)
        rows.append(row)
        with open(OUT / "shots-conditioning.jsonl", "w") as f:
            f.write("\n".join(json.dumps(r) for r in rows) + "\n")
        print(
            f"    {row['tag']} seed{row['seed']}: "
            f"handlee={row['final_mismatch_handlee']}% "
            f"perm={row['final_mismatch_permanentmarker']}% "
            f"mean={row['final_mismatch_mean']}% in {row['train_seconds']}s",
            flush=True,
        )
    print(f"wrote {len(rows)} lines to {OUT / 'shots-conditioning.jsonl'}")


if __name__ == "__main__":
    main()