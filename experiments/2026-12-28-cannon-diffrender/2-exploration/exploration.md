# Differentiable rendering exploration

Parameters - initial configuration from previous sweeps:

| Variable      | Default           | Typical Range                                                  |
| ------------- | ----------------- | -------------------------------------------------------------- |
| font          | handlee           | {handlee, merriweather, permanentmarker}                       |
| `n_shots`     | 32                | {32, 64, 128}                                                  |
| ------------- | ----------------- | -------------------------------------------------------------- |
| `steps`       | 64                | {32, 64, 128, 256}                                             |
| `lr`          | 2⁻² (Adam anchor) | powers of 2, from {Adam 2⁻², SGD 2⁻⁴, SGDM 2⁻⁴·(1−m)}          |
| `lr_schedule` | linear            | {constant, linear}                                             |
| `optimiser`   | adam              | {sgd, sgdm, adam}                                              |
| `momentum`    | 0.75              | {0.5, 0.75, 0.875}                                             |
| ------------- | ----------------- | -------------------------------------------------------------- |
| `tau`         | 0.5               | {0.25, 0.5, 1, 2}                                              |
| `tau_decay`   | none              | {none, exponential-to-{½, ¼, ⅛}}                               |
| `blend`       | max               | {prod, max}                                                    |
| `loss`        | l2                | {l1, l2}                                                       |
| `init`        | structured        | {random, structured}                                           |
| `quantise`    | final             | {final, each}                                                  |

For each of the following, sweep as requested, leaving other parameters at their defaults. For each run:

- Write a run script e.g. `scripts/e1.py`
  - Derive an initialisation seed from: (experiment base seed, number of shots, font name, character).
- Generate results e.g. `out/e1.jsonl`
- Update `analysis.ipynb` with a section e.g. `## [E1] Handlee tau × shots × LR`

## [E1] Handlee tau × shots × LR

How does optimal tau depend on shots? Does LR interact?

- tau: `{0.25, 0.5, 1, 2}`
- shots: `{32, 64, 128}`
- lr: `2**{-4, -3, -2, -1, 0}`
