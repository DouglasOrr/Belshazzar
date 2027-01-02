# 0-initial-explore

Hyperparameter exploration for the sequential-paint policy (`B.cannon.policy`) on
handlee-regular at 32×32. Starting point was the `dev.ipynb` baseline; each
sweep varies a few knobs at a time, keeping everything else fixed. Every solve is
run on the GPU box and logged as one JSON line; results are under `out/`
(`sweep{1,2,3}.jsonl`).

Eval metric: whole-font greedy-rollout final mismatch % (94 glyphs, `n_shots`
shots) plus the average training reward over the last 16 steps (`reward16`).

At: `32ffa105efdac75dfcbacb4a3b6c80cb58e14ddb`

## Baseline (from dev.ipynb)

```python
B.cannon.policy.train(patches, n_shots=8, n_radius=8, steps=2**8, lr=2**-9,
                      entropy_weight=2**-6, entropy_schedule="linear_decay",
                      width=64, depth=8)
```

## Sweep 1 — one knob at a time (n_shots=8, n_radius=8)

| tag        | mismatch% | reward16 | sec  | change                    |
| ---------- | --------- | -------- | ---- | ------------------------- |
| nshots_hi  | **5.87**  | 0.0040   | 30.7 | n_shots=16                |
| ent_const  | 7.57      | -0.0007  | 21.1 | entropy_schedule=constant |
| depth_lo   | 7.77      | 0.0055   | 11.7 | depth=4                   |
| lr_lo      | 8.01      | 0.0058   | 21.0 | lr=2\*\*-10               |
| base       | 8.01      | 0.0060   | 24.9 | —                         |
| nradius_hi | 8.04      | 0.0060   | 22.1 | n_radius=16               |
| ent_lo     | 8.06      | 0.0060   | 21.1 | entropy_weight=2\*\*-7    |
| width_lo   | 8.07      | 0.0061   | 18.7 | width=32                  |
| ent_hi     | 8.14      | 0.0055   | 20.8 | entropy_weight=2\*\*-5    |
| lr_hi      | 9.27      | 0.0043   | 20.9 | lr=2\*\*-8                |

## Sweep 2 — fixed n_shots=16, n_radius=8 (problem params); steps / batch / lr schedule / arch

| tag               | mismatch% | reward16 | sec  | change                               |
| ----------------- | --------- | -------- | ---- | ------------------------------------ |
| steps_hi          | **5.42**  | 0.0046   | 59.2 | steps=512                            |
| lr_decay          | **5.59**  | 0.0036   | 31.5 | lr_schedule=linear_decay             |
| steps_hi_entconst | 6.07      | -0.0018  | 59.0 | steps=512, entropy=constant          |
| batch_hi          | 6.09      | 0.0040   | 50.0 | batch=32                             |
| depthlo_widthhi   | 6.22      | 0.0040   | 25.0 | depth=4, width=96                    |
| ent_const         | 6.27      | -0.0013  | 30.6 | entropy_schedule=constant            |
| batch_lo          | 6.41      | 0.0035   | 23.1 | batch=8                              |
| base              | 6.45      | 0.0037   | 33.7 | —                                    |
| lr_decay_lrhi     | 6.59      | 0.0028   | 31.5 | lr_schedule=linear_decay, lr=2\*\*-8 |
| steps_lo          | 7.70      | 0.0032   | 15.6 | steps=128                            |

## Sweep 3 — steps_hi + linear LR decay, LR sweep

| tag    | mismatch% | reward16 | lr       | sec  |
| ------ | --------- | -------- | -------- | ---- |
| lr_mid | **5.05**  | 0.0044   | 2\*\*-9  | 60.6 |
| lr_hi  | 5.32      | 0.0040   | 2\*\*-8  | 60.4 |
| lr_lo  | 5.44      | 0.0041   | 2\*\*-10 | 64.4 |

## Findings

- **More training steps help** (512 > 256 > 128), and **linear-to-zero LR decay**
  helps at no extra cost; the two **compound** (`steps=512` with
  `lr_schedule=linear_decay` → 5.05%, beating either alone). Default `lr=2**-9`
  is the sweet spot.
- **`n_shots` is the strongest lever** (8→16 dropped mismatch 8.0→6.5); it is a
  _problem parameter_ (shot budget), so it is fixed at 16 rather than tuned.
- **`entropy_schedule="constant"` is consistently bad** — it collapses the
  final-16-step reward to negative in both sweeps 1 and 2; `linear_decay` is the
  right choice. `entropy_weight` itself is insensitive across 2**-7…2**-5.
- `batch=32` helps a little; `depth=4`≈`depth=8`; `width` and `n_radius` had no
  clear effect. Too-low steps (128) and higher LR (2\*\*-8) hurt.

## Recommended config

```python
B.cannon.policy.train(
    patches, n_shots=16, n_radius=8,
    steps=512, lr=2**-9, lr_schedule="linear_decay",
    entropy_weight=2**-6, entropy_schedule="linear_decay",
    width=64, depth=8, batch=16,
)   # → 5.05% whole-font greedy-rollout mismatch, ~60 s training
```
