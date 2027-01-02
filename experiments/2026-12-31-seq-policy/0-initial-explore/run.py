"""0-initial-explore: vary one hyperparam at a time from the dev baseline.

Each experiment trains a policy on handlee-regular 32 and is logged as one
line of JSON (concat into jsonl). Eval: whole-font greedy-rollout final
mismatch % plus the average reward over the last 16 training steps.
"""

import json
import time
from pathlib import Path

import numpy as np

import belshazzar as B

FONT = "handlee-regular"
SIZE = 32
OUT = Path(__file__).parent / "out"

# n_shots / n_radius are problem parameters, fixed after sweep 1 (nshots_hi won).
BASE = dict(
    font=FONT,
    size=SIZE,
    n_shots=16,
    n_radius=8,
    steps=2**8,
    lr=2**-9,
    entropy_weight=2**-6,
    entropy_schedule="linear_decay",
    width=64,
    depth=8,
    batch=16,
    discount=1.0,
    beta1=0.8,
    beta2=0.9,
    wd=0.0,
    lr_schedule="constant",
    seed=0,
)

# Focused follow-up: steps_hi + lr_schedule=linear_decay, LR on each side of 2**-9.
VARIATIONS = [
    dict(tag="hi_decay_lr_lo", steps=2**9, lr_schedule="linear_decay", lr=2**-10),
    dict(tag="hi_decay_lr_mid", steps=2**9, lr_schedule="linear_decay", lr=2**-9),
    dict(tag="hi_decay_lr_hi", steps=2**9, lr_schedule="linear_decay", lr=2**-8),
]

data = B.data.load_font(FONT, size=SIZE)
patches = data["patches"]
targets = (patches > 127).astype(np.float32)


def run(cfg: dict) -> dict:
    t0 = time.time()
    model, log = B.cannon.policy.train(
        patches,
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
    train_seconds = time.time() - t0
    final_reward = float(np.mean([e["reward"] for e in log[-16:]]))
    states, _ = B.cannon.policy.greedy_rollout(model, targets, cfg["n_shots"])
    final_mismatch = float(
        100 * B.cannon.policy.mismatch(states[:, -1], targets).mean()
    )
    return dict(cfg, train_seconds=round(train_seconds, 1),
                final_reward_16=round(final_reward, 5),
                final_mismatch=round(final_mismatch, 4))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, var in enumerate(VARIATIONS):
        cfg = dict(BASE, **var)
        print(f"[{i + 1}/{len(VARIATIONS)}] {var['tag']}", flush=True)
        row = run(cfg)
        rows.append(row)
        with open(OUT / "0-initial-explore.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"    {row['tag']}: mismatch={row['final_mismatch']} "
              f"reward16={row['final_reward_16']} in {row['train_seconds']}s", flush=True)
    print(f"wrote {len(rows)} lines to {OUT / '0-initial-explore.jsonl'}")


if __name__ == "__main__":
    main()