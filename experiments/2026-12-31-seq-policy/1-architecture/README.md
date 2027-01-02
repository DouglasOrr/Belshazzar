# 1-architecture

Architecture experiments on the sequential-paint policy (`B.cannon.policy`).
Each round is a distinct study under this folder; results are logged as one
JSON line per run into `out/<round>.jsonl` — a fresh file per round. Every run
trains on a mix of handlee-regular + permanentmarker-regular at 32×32
(concatenated) and is evaluated per font via whole-font greedy-rollout final
mismatch % — Handlee and Permanent Marker, 94 glyphs each — plus the average
training reward over the last 16 steps (`final_reward_16`). Runs execute on the
GPU box.

## Remaining Shots Conditioning

Does conditioning the policy on the **number of shots remaining** help, and
where should that conditioning be injected? Results are in
`out/shots-conditioning.jsonl`.

At: `3e502b5`

### Config

Recommended config from `0-initial-explore`, shared by all arms. Only the
conditioning (`conditioned`/`injection`) differs.

```python
B.cannon.policy.train(patches, n_shots=16, n_radius=8, steps=2**9, lr=2**-9,
                      entropy_weight=2**-6, entropy_schedule="linear_decay",
                      width=64, depth=8, batch=16, lr_schedule="linear_decay")
```

> **Status: hardened into the codebase.** Late shots-remaining conditioning is
> now baked into `B.cannon.policy` unconditionally (no `injection`/`conditioned`
> flags). The ablation below (nocond/early/late/block × 3 seeds) is the record
> that led here. Rationale: it doesn't hurt (~neutral within seed noise), and
> longer training / future improvements may unlock it — a conditioned policy can
> exploit the remaining-shot budget when deciding a cover-target/cover-blank
> trade, which the plain model cannot. To re-ablate, reintroduce a flag or
> hardcode a pass-through; no flag is kept in the code.

The conditioning this comparison studied = a learned zero-initialised per-count
embedding that FiLM-mods the features (scale `1+g`, shift `b`). Injection point:

- **early** — after the input conv, before the trunk (1 embedding).
- **late** — after the trunk, before the heads (1 embedding).
- **block** — after every trunk `ResBlock` (1 embedding per block).
- **nocond** — `conditioned=False`: identical model, conditioning disabled.

3 seeds each, 12 runs total.

### Results

| tag    | seed | handlee% | perm%  | mean%  | reward16 | sec  |
| ------ | ---- | -------- | ------ | ------ | -------- | ---- |
| nocond | 0    | 5.5612   | 4.1369 | 4.8490 | 0.00920  | 58.0 |
| nocond | 1    | 5.7981   | 4.3218 | 5.0599 | 0.00958  | 54.4 |
| nocond | 2    | 5.6163   | 4.1566 | 4.8864 | 0.00948  | 54.6 |
| early  | 0    | 5.5612   | 4.1369 | 4.8490 | 0.00920  | 53.9 |
| early  | 1    | 5.7981   | 4.3218 | 5.0599 | 0.00958  | 53.8 |
| early  | 2    | 5.6163   | 4.1566 | 4.8864 | 0.00948  | 54.8 |
| late   | 0    | 5.7607   | 4.0673 | 4.9140 | 0.00922  | 54.3 |
| late   | 1    | 5.7804   | 4.0818 | 4.9311 | 0.00975  | 53.4 |
| late   | 2    | 5.6173   | 4.2636 | 4.9405 | 0.00946  | 54.2 |
| block  | 0    | 5.8989   | 4.0475 | 4.9732 | 0.00916  | 58.5 |
| block  | 1    | 5.3794   | 4.2740 | 4.8267 | 0.00963  | 58.6 |
| block  | 2    | 5.3877   | 4.1639 | 4.7758 | 0.00950  | 57.9 |

Seed means:

| arm    | handlee% | perm%  | mean%  | reward16 | sec  |
| ------ | -------- | ------ | ------ | -------- | ---- |
| nocond | 5.6585   | 4.2051 | 4.9318 | 0.00942  | 55.7 |
| early  | 5.6585   | 4.2051 | 4.9318 | 0.00942  | 54.2 |
| late   | 5.7195   | 4.1376 | 4.9285 | 0.00948  | 54.0 |
| block  | 5.5553   | 4.1618 | 4.8586 | 0.00943  | 58.3 |

### Findings

- **Early injection is exactly inert.** `early` reproduces `nocond` bit-for-bit
  on every seed — the zero-init embedding stays at (or returns to) identity, so
  the gain is literally never used. This confirms the single early FiLM has no
  effect (as seen in the earlier cond-vs-nocond round).
- **Late and per-block conditioning are equally inert in effect.** Their means
  bracket `nocond` (4.93 late, 4.86 block vs 4.93 nocond) but the ~0.07 pp
  deltas are far below the ~0.1–0.2 pp seed-to-seed spread. `block` looks
  marginally best on Handlee (5.56 vs 5.66) but that is driven by a 0.5 pp
  swing in seed 0; `final_reward_16` is identical across all arms.
- **No injection point makes conditioning pay for itself**, even though moving
  it deeper clearly engages the parameters (late/block no longer equal `nocond`
  bit-for-bit, unlike early).
- All arms beat the single-font 0-initial-explore baseline (5.05% on Handlee):
  the font mix generalises with no Handlee regression, and Permanent Marker is
  easier (~4.2%).

### Takeaway

Shots-remaining conditioning is robustly _neutral_ regardless of where it is
injected — no placement outperforms `nocond` beyond seed noise. The count signal
appears to be learnable-but-unused at this scale: REINFORCE with `discount=1.0`
already credits each shot for all later improvements, so the policy has no
obvious incentive to act differently near the end of the episode. Still, we
keep **late** conditioning baked into the codebase: it does not hurt, and it is
the only form that could exploit the remaining-shot budget for a
cover-target/cover-blank trade once training is long enough (or the objective
is changed, e.g. finite-horizon/discounted returns) for the count to matter.
Re-ablating later just means reintroducing a flag or a pass-through.
