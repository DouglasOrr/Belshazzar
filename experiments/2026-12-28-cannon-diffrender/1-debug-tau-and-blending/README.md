# Debugging poor shots=128 performance

Our first experimental sweep showed good diffr performance for 32-shot rendering, but poor (worse than greedy) for 128-shot rendering. We investigated by focusing on a single glyph: Handlee "H".

Findings:

- Optimising tau for each n_shots helps - more shots can require lower tau, or tau-decay.
- There was a systematic under-painting of the hard-rendered image - this is substantially improved by changing the soft blending function from `(1 - prod(1 - c))` to `max(c)`.
  - We found `max` now has a systematic over-painting issue for "H", introduced when (x,y,r) are rounded to int.
- We tried different soft halo shapes - these didn't seem to help.
- We tried rounding `r` to nearest-area not nearest-r - this didn't seem to help (evaluated over a few other glyphs).
