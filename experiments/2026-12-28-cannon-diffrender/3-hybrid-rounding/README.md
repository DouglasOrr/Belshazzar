# Hybrid rounding

diffr optimises continuous `(r, y, x)` against a soft loss, then `_quantise`
snaps each coordinate to the nearest integer independently. Because the canvas is
a union of disks, the integer loss landscape is combinatorial, so nearest-rounding
can be locally suboptimal. This experiment adds a greedy rounding pass: round shots
in order, and for each try the up-to-8 floor/ceil corners of `(r, y, x)` and keep
the one minimising the hard (integer) render loss.

- `greedy_round.py` — `greedy_round(target, params)`: the greedy rounding pass.
- `tau_sweep.py` — GPU tau sweep (3 fonts, 128 shots, `tau ∈ {0.25, 0.5, 1, 2}`, other
  params at `exploration.md` defaults). Runs diffr to get continuous params, then
  applies `greedy_round` → `out/tau-sweep.jsonl`.

## Local result: handlee `H`, 128 shots

| method | mismatch | missing px | extra px |
| ------ | -------- | ---------- | -------- |
| nearest-round (diffr default) | 0.01129 | 44 | 141 |
| greedy-round (hybrid) | 0.00751 | 21 | 102 |

Greedy rounding cut hard pixel mismatch ~33% on `H`, reducing both under- and
over-painting. The effect is ordering-dependent, so sweep orderings before trusting
the gain broadly.