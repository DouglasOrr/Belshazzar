"""arch-variants: head/coverage architecture tweaks vs baseline, 3 seeds each.

Round 1 (out/arch-variants.jsonl): mlp, covyx, coarse_r, patch_r, value.
Round 2 (out/arch-variants2.jsonl): dilated_t, se, attn, deeper, patch13,
patch5dil.
Round 4 (out/joint-steps.jsonl): joint configs (patch radius + MLP heads, plus
width=96 for joint3) at 1x (512) and 2x (1024) train steps.

Experiment-side ``Model`` subclasses (no src/ changes). Trains on a concat of
handlee-regular + permanentmarker-regular at 32 and logs one JSON line per run.
Eval: whole-font greedy-rollout final mismatch % per font.
"""

import json
import time
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

import belshazzar as B
from belshazzar.cannon.policy import Model, train_model

FONTS = ["handlee-regular", "permanentmarker-regular"]
SIZE = 32
OUT = Path(__file__).parent / "out"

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


# ----------------------------------------------------------------------------
# Round 1 variants (kept for reference, out of the current sweep)


class MLPHeads(Model):
    """Pointwise MLP heads: [1x1 w->w] relu, then the zero-init output lin."""

    hyx: eqx.nn.Linear
    hr: eqx.nn.Linear
    hv: eqx.nn.Linear

    def __init__(self, width, depth, n_radius, n_shots, *, key):
        super().__init__(
            width=width, depth=depth, n_radius=n_radius, n_shots=n_shots, key=key
        )
        k1, k2, k3 = jax.random.split(key, 3)
        self.hyx = eqx.nn.Linear(width, width, use_bias=False, key=k1)
        self.hr = eqx.nn.Linear(width, width, use_bias=False, key=k2)
        self.hv = eqx.nn.Linear(width, width, use_bias=False, key=k3)

    def yx_logits(self, h):
        return self.head_yx(jax.nn.relu(self.hyx(h.reshape(h.shape[0], -1)))).squeeze(0)

    def r_logits(self, h, y, x):
        return self.head_r(jax.nn.relu(self.hr(h[:, y, x])))

    def value(self, h):
        return self.head_value(jax.nn.relu(self.hv(h.mean(axis=(-1, -2))))).squeeze(0)


class CoverageYx(Model):
    """Spatial-mix conv before the yx head: [conv 3x3] relu, then pointwise."""

    conv: eqx.nn.Conv2d

    def __init__(self, width, depth, n_radius, n_shots, *, key):
        super().__init__(
            width=width, depth=depth, n_radius=n_radius, n_shots=n_shots, key=key
        )
        self.conv = eqx.nn.Conv2d(width, width, 3, padding=1, key=jax.random.split(key)[0])

    def yx_logits(self, h):
        return super().yx_logits(jax.nn.relu(self.conv(h)))


class CoarseRadius(Model):
    """Strided coarse map for radius: read at (y//2, x//2) to see a neighborhood."""

    coarse: eqx.nn.Conv2d

    def __init__(self, width, depth, n_radius, n_shots, *, key):
        super().__init__(
            width=width, depth=depth, n_radius=n_radius, n_shots=n_shots, key=key
        )
        self.coarse = eqx.nn.Conv2d(width, width, 3, stride=2, padding=1, key=jax.random.split(key)[0])

    def r_logits(self, h, y, x):
        c = self.coarse(h)
        return self.head_r(c[:, y // 2, x // 2])


def _gather_patch(h: Array, y: Array, x: Array, k: int, dilation: int = 1) -> Array:
    """Flatten a k x k feature patch around (y, x), step ``dilation`` pixels."""
    half = (k // 2) * dilation
    hp = jnp.pad(h, ((0, 0), (half, half), (half, half)))
    if dilation == 1:
        return jax.lax.dynamic_slice(hp, (0, y, x), (h.shape[0], k, k)).reshape(-1)
    off = jnp.arange(-(k // 2), k // 2 + 1) * dilation
    return hp[:, (y + half + off)[:, None], (x + half + off)[None, :]].reshape(-1)


class PatchRadius(Model):
    """Full-res local patch readout for radius: gather k x k around (y, x)."""

    patch_lin: eqx.nn.Linear
    patch_k: int = eqx.field(static=True)

    def __init__(self, width, depth, n_radius, n_shots, *, key, patch_k=5):
        super().__init__(
            width=width, depth=depth, n_radius=n_radius, n_shots=n_shots, key=key
        )
        self.patch_k = patch_k
        self.patch_lin = eqx.nn.Linear(
            width * patch_k * patch_k, width, use_bias=False, key=jax.random.split(key)[0]
        )

    def r_logits(self, h, y, x):
        patch = _gather_patch(h, y, x, self.patch_k)
        return self.head_r(jax.nn.relu(self.patch_lin(patch)))


class BetterValue(Model):
    """Spatial value baseline: [conv 3x3] relu then the mean-pooled output lin."""

    vconv: eqx.nn.Conv2d

    def __init__(self, width, depth, n_radius, n_shots, *, key):
        super().__init__(
            width=width, depth=depth, n_radius=n_radius, n_shots=n_shots, key=key
        )
        self.vconv = eqx.nn.Conv2d(width, width, 3, padding=1, key=jax.random.split(key)[0])

    def value(self, h):
        return self.head_value(jax.nn.relu(self.vconv(h)).mean(axis=(-1, -2))).squeeze(0)


# ----------------------------------------------------------------------------
# Round 2 variants


class DilatedResBlock(eqx.Module):
    conv1: eqx.nn.Conv2d
    conv2: eqx.nn.Conv2d

    def __init__(self, width: int, key: Array):
        k1, k2 = jax.random.split(key)
        self.conv1 = eqx.nn.Conv2d(width, width, 3, dilation=2, padding=2, key=k1)
        self.conv2 = eqx.nn.Conv2d(width, width, 3, dilation=2, padding=2, key=k2)

    def __call__(self, x: Array) -> Array:
        return x + self.conv2(jax.nn.relu(self.conv1(jax.nn.relu(x))))


class DilatedTrunk(Model):
    """Trunk of dilated (d=2) ResBlocks: bigger receptive field, same res."""

    def __init__(self, width, depth, n_radius, n_shots, *, key):
        super().__init__(
            width=width, depth=depth, n_radius=n_radius, n_shots=n_shots, key=key
        )
        self.trunk = tuple(
            DilatedResBlock(width, key=k) for k in jax.random.split(key, depth)
        )


class SqueezeExcite(Model):
    """Channel attention after each trunk block: [gap] [1x1] relu [1x1] sigmoid scale."""

    se_gate: eqx.nn.Linear
    se_up: eqx.nn.Linear

    def __init__(self, width, depth, n_radius, n_shots, *, key):
        super().__init__(
            width=width, depth=depth, n_radius=n_radius, n_shots=n_shots, key=key
        )
        k1, k2 = jax.random.split(key)
        self.se_gate = eqx.nn.Linear(width, max(width // 4, 1), use_bias=False, key=k1)
        self.se_up = eqx.nn.Linear(max(width // 4, 1), width, use_bias=False, key=k2)

    def _se(self, x):
        s = jax.nn.relu(self.se_gate(x.mean(axis=(-1, -2))))
        return x * jax.nn.sigmoid(self.se_up(s))[:, None, None]

    def embed(self, state, remaining):
        h = jax.nn.relu(self.input_conv(state[None]))
        for block in self.trunk:
            h = self._se(block(h))
        g, b = jnp.split(self.film(remaining.astype(jnp.int32)), 2)
        return (1 + g[:, None, None]) * h + b[:, None, None]


class SpatialAttn(Model):
    """Single-head attention over positions, after the film, before all heads."""

    q: eqx.nn.Linear
    k: eqx.nn.Linear
    v: eqx.nn.Linear

    def __init__(self, width, depth, n_radius, n_shots, *, key):
        super().__init__(
            width=width, depth=depth, n_radius=n_radius, n_shots=n_shots, key=key
        )
        k1, k2, k3 = jax.random.split(key, 3)
        self.q = eqx.nn.Linear(width, width, use_bias=False, key=k1)
        self.k = eqx.nn.Linear(width, width, use_bias=False, key=k2)
        self.v = eqx.nn.Linear(width, width, use_bias=False, key=k3)

    def embed(self, state, remaining):
        h = super().embed(state, remaining)
        c = h.shape[0]
        x = h.reshape(c, -1)
        scores = jax.nn.softmax(self.q(x).T @ self.k(x) / jnp.sqrt(c), axis=-1)
        out = (scores @ self.v(x).T).T
        return (x + out).reshape(h.shape)


class PatchRadiusDilated(Model):
    """Radius from a dilated k x k patch (galops every ``dilation`` pixel)."""

    patch_lin: eqx.nn.Linear
    patch_k: int = eqx.field(static=True)
    dilation: int = eqx.field(static=True)

    def __init__(self, width, depth, n_radius, n_shots, *, key, patch_k=5, dilation=2):
        super().__init__(
            width=width, depth=depth, n_radius=n_radius, n_shots=n_shots, key=key
        )
        self.patch_k = patch_k
        self.dilation = dilation
        self.patch_lin = eqx.nn.Linear(
            width * patch_k * patch_k, width, use_bias=False, key=jax.random.split(key)[0]
        )

    def r_logits(self, h, y, x):
        k, d = self.patch_k, self.dilation
        patch = _gather_patch(h, y, x, k, d)
        return self.head_r(jax.nn.relu(self.patch_lin(patch)))


class PatchMLP(Model):
    """Joint config: MLP yx/value heads + MLP over a (optionally dilated) radius patch."""

    patch_lin: eqx.nn.Linear
    hyx: eqx.nn.Linear
    hv: eqx.nn.Linear
    patch_k: int = eqx.field(static=True)
    dilation: int = eqx.field(static=True)

    def __init__(self, width, depth, n_radius, n_shots, *, key, patch_k=5, dilation=1):
        super().__init__(
            width=width, depth=depth, n_radius=n_radius, n_shots=n_shots, key=key
        )
        k1, k2, k3 = jax.random.split(key, 3)
        self.patch_lin = eqx.nn.Linear(
            width * patch_k * patch_k, width, use_bias=False, key=k1
        )
        self.hyx = eqx.nn.Linear(width, width, use_bias=False, key=k2)
        self.hv = eqx.nn.Linear(width, width, use_bias=False, key=k3)
        self.patch_k = patch_k
        self.dilation = dilation

    def yx_logits(self, h):
        return self.head_yx(jax.nn.relu(self.hyx(h.reshape(h.shape[0], -1)))).squeeze(0)

    def r_logits(self, h, y, x):
        patch = _gather_patch(h, y, x, self.patch_k, self.dilation)
        return self.head_r(jax.nn.relu(self.patch_lin(patch)))

    def value(self, h):
        return self.head_value(jax.nn.relu(self.hv(h.mean(axis=(-1, -2))))).squeeze(0)


VARIATIONS = [
    {"tag": "baseline", "cls": Model},
    # Round 1 (out/arch-variants.jsonl), kept for reference:
    # {"tag": "mlp", "cls": MLPHeads},
    # {"tag": "covyx", "cls": CoverageYx},
    # {"tag": "coarse_r", "cls": CoarseRadius},
    # {"tag": "patch_r", "cls": PatchRadius, "patch_k": 5},
    # {"tag": "value", "cls": BetterValue},
    # Round 2 (out/arch-variants2.jsonl), kept for reference:
    # {"tag": "dilated_t", "cls": DilatedTrunk},
    # {"tag": "se", "cls": SqueezeExcite},
    # {"tag": "attn", "cls": SpatialAttn},
    # {"tag": "deeper", "cls": Model, "depth": 12},
    # {"tag": "patch13", "cls": PatchRadius, "patch_k": 13},
    # {"tag": "patch5dil", "cls": PatchRadiusDilated, "patch_k": 5, "dilation": 2},
    # Round 4 (out/joint-steps.jsonl) — joint configs at 512/1024 steps:
    {"tag": "joint1", "cls": PatchMLP, "patch_k": 5, "dilation": 1},
    {"tag": "joint2", "cls": PatchMLP, "patch_k": 5, "dilation": 2},
    {"tag": "joint3", "cls": PatchMLP, "patch_k": 5, "dilation": 1, "width": 96},
]

STEPS = [2**9, 2**10]

data = {f: B.data.load_font(f, size=SIZE) for f in FONTS}
train_patches = np.concatenate([data[f]["patches"] for f in FONTS])
targets = {f: (data[f]["patches"] > 127).astype(np.float32) for f in FONTS}


def run(cfg: dict) -> dict:
    cls = cfg.pop("cls")
    fixed = set(BASE) | {"tag", "seed"}
    extra = {k: v for k, v in cfg.items() if k not in fixed}
    t0 = time.time()
    key = jax.random.key(cfg["seed"])
    model = cls(
        cfg["width"], cfg["depth"], cfg["n_radius"], cfg["n_shots"],
        key=jax.random.fold_in(key, 0x51ED), **extra,
    )
    model, log = train_model(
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
    total = len(VARIATIONS) * len(STEPS) * len(SEEDS)
    for var in VARIATIONS:
        for steps in STEPS:
            for seed in SEEDS:
                cfg = dict(BASE, **var, steps=steps, seed=seed)
                label = f"{var['tag']}_steps{steps}_seed{seed}"
                print(f"[{len(rows) + 1}/{total}] {label}", flush=True)
                row = run(cfg)
                rows.append(row)
                with open(OUT / "joint-steps.jsonl", "w") as f:
                    f.write("\n".join(json.dumps(r) for r in rows) + "\n")
                print(
                    f"    {row['tag']} steps={row['steps']} seed{row['seed']}: "
                    f"handlee={row['final_mismatch_handlee']}% "
                    f"perm={row['final_mismatch_permanentmarker']}% "
                    f"mean={row['final_mismatch_mean']}% in {row['train_seconds']}s",
                    flush=True,
                )
    print(f"wrote {len(rows)} lines to {OUT / 'joint-steps.jsonl'}")


if __name__ == "__main__":
    main()