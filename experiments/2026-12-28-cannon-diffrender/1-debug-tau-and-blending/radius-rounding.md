# Radius rounding: `rint(r)` vs area-preserving `r'`

Idea: the hard render masks `d² ≤ r²`, so the disk footprint is a function of
`r²`, not `r`. Rounding `r` to nearest makes the *radius* error symmetric (±0.5)
but the *area* error is convex (`(r+δ)² − r² ≈ 2rδ`), so nearest-`r` is
systematically area-inflating. Instead, pick the integer radius minimising
`|r'² − r²|` — round "nearest in area", which biases down by a radius-dependent
amount (decision boundary at `√((n²+(n+1)²)/2) ≈ n + 0.5 + 0.25/n`, strongest for
small radii):

```python
n = jnp.floor(r)
r_area = jnp.where(r * r > (n * n + (n + 1) ** 2) / 2.0, n + 1, n)
```

## Experiment

A/B on identical trained params (max blend, tuned τ per shot count): standard
`rint` vs `r²`-rounding of `r` only (`y`, `x` unchanged — translations are
symmetric in area). One glyph at a time, hard missing/extra split.

| glyph | n | dmissing | dextra | dtotal |
|---|---|---|---|---|
| H | 128 | +0.0007 | −0.0002 | +0.0005 |
| H | 32 | 0.0000 | 0.0000 | 0.0000 |
| O | 128 | +0.0006 | −0.0009 | −0.0004 |
| O | 32 | +0.0007 | −0.0006 | +0.0001 |
| e | 128 | +0.0004 | −0.0006 | −0.0002 |
| e | 32 | +0.0008 | −0.0006 | +0.0001 |
| a | 128 | +0.0003 | −0.0001 | +0.0001 |
| a | 32 | +0.0024 | −0.0021 | +0.0002 |
| 8 | 128 | +0.0003 | −0.0005 | −0.0002 |
| 8 | 32 | +0.0012 | −0.0013 | −0.0001 |

## Verdict: keep `rint`

The idea is sound in the continuous limit but dies on the pixel grid:
covered-pixel count changes in integer steps as `r²` crosses the irregularly
spaced `d²` values of boundary pixels, so minimising continuous area error does
not minimise pixel error. Empirically it is a wash (±0.0002–0.0004 on single
glyphs): at 128 shots it consistently converts a hair of extra ink into missing
ink, but the net is noise-scale, and at 32 shots it is flat or marginally worse.

This confirms the earlier finding that the post-quantisation over-paint is
**position/pixel-grid dominated**, not radius-driven — the lever, if ever needed,
is boundary position, not the radius rounding rule.
