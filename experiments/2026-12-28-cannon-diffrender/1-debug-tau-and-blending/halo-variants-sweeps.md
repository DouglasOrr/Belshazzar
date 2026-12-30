# Halo-variant sweeps: r2 / r2n / rns

Quick constant-τ sweeps of the alternative soft-renderer coverage functions from
`debug-tau.ipynb` (the r2/r2n experiments), plus the `rn` ramp idea, run against
the `blend` parameter now in `B.cannon.diffr`. All numbers are hard pixel
mismatch on the single "H" glyph (handlee-regular, 128×128), steps=64, adam,
lr=2⁻¹, momentum=0.75, linear LR, init=structured, quantise=final, loss=l2,
constant τ (no decay), xps seed convention.

## Variants

| name | coverage | halo scaling |
|---|---|---|
| sigmoid (original) | `σ((r − d)/τ)` | constant absolute width τ |
| r2 | `σ((r² − d²)/τ)` | width ∝ 1/r (large shots sharper) |
| r2n | `σ((1 − d²/r²)/τ)` | width ∝ r (large shots softer) |
| rns | `σ((1 − d/r)/τ)` | width ∝ r (same idea as r2n, linear ramp) |
| rn | `relu(1 − d/r)` | hard clamp, no tails at all |

## 128-shot sweeps (both blends)

| variant | blend | τ grid | best | best τ |
|---|---|---|---|---|
| sigmoid | prod | 0.25–2 | 0.0123 | 0.25 |
| sigmoid | max | 0.25–1 | **0.0109** | 0.25 |
| r2 | prod | 0.5–8 | 0.0113 | 1 |
| r2 | max | 0.5–8 | 0.0107 | 2 |
| r2n | prod | 2⁻⁶–2⁻² | **0.0105** | 2⁻⁵ |
| r2n | max | 2⁻⁶–2⁻² | 0.0111 | 2⁻⁶ |
| rns | prod | 2⁻⁸–2⁻² | 0.0110 | 2⁻⁶ |
| rns | max | 2⁻⁸–2⁻² | 0.0110 | 2⁻⁵ |

## 32-shot sweeps (max blend only — bigger disks, radius scaling most relevant)

| variant | τ grid | best | best τ | beyond best τ |
|---|---|---|---|---|
| sigmoid | 0.25–2 | **0.0172** | 1 | — |
| r2 | 0.5–8, ext 16/32 | 0.0174 | 8 | 0.0192 (16), 0.0265 (32) |
| r2n | 2⁻⁶–2⁻², ext 0.5/1 | 0.0175 | 0.25 | 0.0177 (0.5), 0.0349 (1) |
| rns | 2⁻⁶–2⁻² | 0.0172 | 0.125 | 0.0180 (0.25) |

For reference: greedy 32-shot = 0.0188, greedy 128-shot = 0.0100. The notebook's
original r2/r2n results (with τ anneals): r2 32→0.0179 / 128→0.0107;
r2n 32→0.0171 / 128→0.0113.

## rn (relu ramp) — rejected

`relu(1 − d/r)` never saturates: coverage is 1 only at the exact center pixel and
falls linearly to 0 at the edge, so the L2 loss grows every disk until the canvas
balloons. 32-shot mismatch 0.1475 (prod) / 0.1711 (max), all extra ink, no missing
ink. The sigmoid's advantage is saturation to ~1 within a few τ inside the
boundary; the ramp has no equivalent.

## Takeaways

- **r2n + prod (0.0105) is the best 128-shot number**, but everything lands within
  ~0.0008 of the sigmoid baseline (0.0109–0.0113) — a wash on a single glyph.
- **At 32 shots the radius-scaling hypothesis fails**: no variant beats the plain
  sigmoid (r2 0.0174, r2n 0.0175, rns ties at 0.0172).
- The halo variants were a fix for the prod blend's tail accumulation; `max` blend
  solves that outright, so their reason to exist is largely gone.
- Bigger real finding: **the default τ=0.5 is off-optimum for both blends** —
  prod 128 improves 0.0192 → 0.0123 at τ=0.25; max 32 improves 0.0179 → 0.0172 at
  τ=1.0. See `blend-vs-greedy.ipynb` for the tuned comparison.
