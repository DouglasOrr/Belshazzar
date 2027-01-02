# 1-architecture

Architecture experiments on the sequential-paint policy (`B.cannon.policy`).
Each round is a distinct study under this folder; results are logged as one
JSON line per run into `out/<round>.jsonl` — a fresh file per round. Every run
trains on a mix of handlee-regular + permanentmarker-regular at 32×32
(concatenated) and is evaluated per font via whole-font greedy-rollout final
mismatch % — Handlee and Permanent Marker, 94 glyphs each — plus the average
training reward over the last 16 steps (`final_reward_16`). Runs execute on the
GPU box. Table values below are seed means (3 seeds).

> Baselines drift slightly between rounds (e.g. 4.974 vs 4.924 for the same
> config/seeds) — run-to-run GPU (cuDNN) nondeterminism. Compare arms within a
> round, not across.

---

## Remaining Shots Conditioning

Does conditioning the policy on the **number of shots remaining** help, and
where should that conditioning be injected? Results are in
`out/shots-conditioning.jsonl` (nocond/early/late/block × 3 seeds).

Config (from `0-initial-explore`, shared by all arms except the conditioning
injection point):

```python
B.cannon.policy.train(patches, n_shots=16, n_radius=8, steps=2**9, lr=2**-9,
                      entropy_weight=2**-6, entropy_schedule="linear_decay",
                      width=64, depth=8, batch=16, lr_schedule="linear_decay")
```

At: `3e502b5`

> **Status: hardened into the codebase.** Late shots-remaining conditioning is
> now baked into `B.cannon.policy` unconditionally (no `injection`/`conditioned`
> flags). The ablation below is the record that led here. Rationale: it doesn't
> hurt (~neutral within seed noise), and longer training / future improvements
> may unlock it — a conditioned policy can exploit the remaining-shot budget when
> deciding a cover-target/cover-blank trade, which the plain model cannot. To
> re-ablate, reintroduce a flag or a pass-through.

The conditioning studied = a learned zero-initialised per-count embedding that
FiLM-mods the features (scale `1+g`, shift `b`), injected **early** (after the
input conv), **late** (after the trunk), **block** (after every ResBlock), or
off (**nocond**).

### Results

| arm    | handlee% | perm%  | mean%  | reward16 | sec  |
| ------ | -------- | ------ | ------ | -------- | ---- |
| nocond | 5.6585   | 4.2051 | 4.9318 | 0.00942  | 55.7 |
| early  | 5.6585   | 4.2051 | 4.9318 | 0.00942  | 54.2 |
| late   | 5.7195   | 4.1376 | 4.9285 | 0.00948  | 54.0 |
| block  | 5.5553   | 4.1618 | 4.8586 | 0.00943  | 58.3 |

### Findings

- **`early` is exactly inert** — it reproduces `nocond` bit-for-bit (the zero-
  init embedding stays at identity, so the gain is never used).
- **All placements are neutral within seed noise** (~0.07 pp deltas vs ~0.1–0.2
  pp seed spread); `final_reward_16` is identical across arms.
- All arms beat the single-font `0-initial-explore` baseline (5.05% on Handlee);
  Permanent Marker is easier (~4.2%).

### Takeaway

Shots-remaining conditioning is robustly _neutral_ regardless of placement.
With `discount=1.0`, REINFORCE already credits each shot for all later
improvements, so the policy has no incentive to act differently near the end of
the episode. We keep **late** conditioning anyway (no cost, and it's the only
form that could exploit the remaining-shot budget once training lengthens or
the objective changes, e.g. discounted returns).

---

## Head & Coverage Variants

Five tweaks (experiment-side `Model` subclasses in `run_variants.py`, no
`src/` changes), each keeping the late conditioning and zero-init identity
start. Results are in `out/arch-variants.jsonl` (3 seeds each, 18 runs).

- **mlp** — pointwise MLP heads `[1x1 w->w] relu` before the zero-init outputs.
- **covyx** — `[conv 3x3] relu` before the yx head (coverage-aware placement).
- **coarse_r** — strided `[conv stride-2]` coarse map; radius read at `(y//2, x//2)`.
- **patch_r** — radius from a gathered 5×5 feature patch around `(y, x)`.
- **value** — spatial `[conv 3x3] relu` value baseline.

At: `0eaaca2`

### Results

| tag      | handlee% | perm%  | mean%  | reward16 | sec  |
| -------- | -------- | ------ | ------ | -------- | ---- |
| baseline | 5.7236   | 4.2249 | 4.9742 | 0.00910  | 55.0 |
| mlp      | 5.2949   | 4.1639 | 4.7294 | 0.00934  | 58.0 |
| covyx    | 5.7946   | 4.2155 | 5.0050 | 0.00904  | 57.0 |
| coarse_r | 5.3867   | 4.2397 | 4.8132 | 0.00912  | 56.0 |
| patch_r  | 5.1675   | 4.0306 | 4.5990 | 0.00925  | 55.3 |
| value    | 5.4778   | 4.1757 | 4.8267 | 0.00936  | 57.0 |

### Findings

- **`patch_r` is the clear winner** (−0.38 pp) and consistent — every seed
  beats every baseline seed; it improves both fonts. Radius needs a
  full-resolution patch of coverage around the point, not one pixel.
- **`mlp` also helps** (−0.24 pp, mostly Handlee, higher reward16) — cheap
  readout capacity.
- **`coarse_r` (−0.16) and `value` (−0.15)** are within seed noise; **`covyx`
  is neutral-or-worse** with the worst variance.

### Takeaway

The radius head wants to see _coverage around the sampled point_; the full-res
5×5 patch readout (`patch_r`) is a robust improvement and the natural thing to
bake in and build on — combined with the MLP heads (orthogonal, both help)
once we start stacking.

---

## Trunk & Radius Context, Round 2

Follow-up (still `run_variants.py`, no `src/` changes): dilated trunk,
squeeze-excite, spatial attention, deeper trunk, and larger radius-patch
readouts. Results are in `out/arch-variants2.jsonl` (3 seeds each, 21 runs).
Round-1 arms are kept in the script, commented out.

- **dilated_t** — trunk of `ResBlock(dilation=2, pad 2)` (bigger receptive
  field at full res).
- **se** — squeeze-excite channel attention after each trunk block.
- **attn** — single-head self-attention over positions after the film.
- **deeper** — depth 8 → 12.
- **patch13** — radius from a gathered 13×13 patch (~full disk footprint).
- **patch5dil** — radius from a 5×5 patch sampled with dilation 2 (9 px span).

At: `0eaaca2`

### Results

| tag       | handlee% | perm%  | mean%  | reward16 | sec  |
| --------- | -------- | ------ | ------ | -------- | ---- |
| baseline  | 5.6703   | 4.1781 | 4.9242 | 0.00900  | 55.3 |
| dilated_t | 6.1776   | 5.0099 | 5.5938 | 0.00876  | 72.9 |
| se        | 7.2453   | 5.3721 | 6.3087 | 0.00853  | 58.4 |
| attn      | 5.5972   | 4.6120 | 5.1046 | 0.00910  | 74.8 |
| deeper    | 5.4819   | 4.3277 | 4.9048 | 0.00913  | 76.5 |
| patch13   | 5.2464   | 4.1867 | 4.7166 | 0.00913  | 55.5 |
| patch5dil | 5.1875   | 4.0915 | 4.6395 | 0.00918  | 55.4 |

### Findings

- **Patch-radius readouts win again**: `patch5dil` (−0.28 vs this round's
  baseline) and `patch13` (−0.21) both beat baseline, confirming the round-1
  finding. `patch5dil` is very consistent (4.629–4.655 across seeds).
- **Trunk-level "bigger picture" changes all fail**: `dilated_t` (+0.67) and
  `se` (+1.38, one collapsing seed) hurt; `attn` (+0.18) and `deeper` (−0.02)
  are neutral at best.

### Takeaway

Giving the _radius head itself_ local coverage is the only lever that works;
trunk receptive field / global context changes don't help at this scale. Note
the patch ordering is _not_ settled: round-1's dense `patch_r` (4.599) was
numerically better than round-2's `patch5dil` (4.640), but that is a
cross-round comparison and within the baseline drift, so it's unresolved. Next
step: make a patch-based radius readout the default radius head, choosing the
patch geometry (dense k=5 vs dilated vs k=13) by a same-session comparison.

---

## Joint Configs & Step Scaling

Three joint configs (all experiment-side `PatchMLP` in `run_variants.py`), each
run at 1× (512) and 2× (1024) train steps to see how the tweaks compound and
whether more training helps. Density/width variations:

- **joint1** — dense 5×5 radius patch + MLP heads (width 64).
- **joint2** — dilated 5×5 radius patch + MLP heads (width 64).
- **joint3** — dense 5×5 radius patch + MLP heads, width 96.

At: `0eaaca2`

Results in `out/joint-steps.jsonl` (3 seeds each, 24 runs). Seed means:

| tag      | steps | handlee% | perm%  | mean%  | reward16 | sec   |
| -------- | ----- | -------- | ------ | ------ | -------- | ----- |
| baseline | 512   | 5.6921   | 4.1985 | 4.9453 | 0.00898  | 54.4  |
| baseline | 1024  | 5.2700   | 3.7750 | 4.5225 | 0.00945  | 105.9 |
| joint1   | 512   | 5.0262   | 3.8536 | 4.4399 | 0.00943  | 58.1  |
| joint1   | 1024  | 4.8520   | 3.5613 | 4.2067 | 0.00957  | 112.8 |
| joint2   | 512   | 5.0757   | 3.9946 | 4.5351 | 0.00942  | 57.4  |
| joint2   | 1024  | 4.9348   | 3.6936 | 4.3142 | 0.00951  | 113.3 |
| joint3   | 512   | 5.0078   | 3.8387 | 4.4233 | 0.00936  | 89.7  |
| joint3   | 1024  | 4.7959   | 3.6174 | 4.2067 | 0.00955  | 171.9 |

### Findings

- **The stack works.** `joint1` (dense patch + MLP) at 512 steps (4.440) already
  beats the plain baseline at 2× steps (4.523). At 1024 steps it hits **4.207**,
  the best config so far, improving both fonts (handlee 4.85, perm 3.56).
- **Dense k=5 beats dilated** at both step counts (~0.1 pp): this settles the
  dense-vs-dilated geometry question within one session (matching the
  patch_r-vs-patch5dil hint).
- **Width 96 adds nothing**: `joint3` ties `joint1` exactly at 1024 steps at
  ~1.5× the wall time, and is within noise at 512.
- **2× steps helps everyone** (~0.4 pp for baseline, ~0.2–0.3 for the joints)
  with higher reward16; no sign of overtraining.

### Takeaway

The winning recipe is now clear: **dense 5×5 radius-patch readout + pointwise
MLP heads, trained for 1024 steps** → 4.21% whole-font greedy mismatch (vs 4.95
for the round-1 baseline at 512). This is the config to bake into `src/`
(defaults: patch-radius head, MLP heads, steps=1024, keeping late
shots-remaining conditioning), with dilated/wider variants dead as alternatives.
