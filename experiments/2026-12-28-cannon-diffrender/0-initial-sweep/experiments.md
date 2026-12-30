# Differentiable rendering experiments

The goal is to find fast and robust settings for differentiable rendering.

Inputs: target image, number of shots, hyperparameters.
Outputs: optimised shots (score: hard pixel mismatch).

Setup parameters / tweaks to evaluate:

- Learning rate
- LR schedule: {constant, linear-to-zero}
- Loss: {L1, L2}
- Optimiser: {SGD, SGD-M, Adam}
  - Momentum (SGD-M momentum / Adam beta1=beta2): {0.5, 0.75, 0.875}
- Steps: {32, 64, 128, 256}
- Tau: {0.125, 0.25, 0.5, 1, 2}
- Tau decay: {none, exponential-to-{1/2, 1/4, 1/8}}
- Initialisation: {random, structured-random}
- Param quantisation: {final, each-step}

## Proposed approach:

- Evaluate on 3 fonts: {Handlee, Permanent Marker, Merriweather}, all dataset glyphs.
- Always sweep shots: {32, 128}.
- Always sweep LR, powers of 4 around an initial guess {Adam:2**-2, SGD: 2**-4, SGDM: 2\*\*-4 \* (1-momentum)}.
- Derive an initialisation seed from: (experiment base seed, number of shots, font name, character).
- Experiment rounds (manual gate to confirm chosen settings for the next phase):
  - 0. assume {Optimiser=Adam, Adam beta1=beta2=0.75, LR schedule=linear, Steps=64, Tau=0.5, Initialisation=structured}
  - 1. sweep {Loss, Param quantisation}
  - 2. sweep {Optimiser, Momentum, LR schedule, Steps}
  - 3. sweep {Tau, Tau decay}
  - 4. sweep {Initialisation}
- Each experiment round has a run script, generating a single compact jsonl, recording sweep parameters and hard mismatch per-glyph. Analysis is unified.

## Outcomes log

**Round 2**

- Adam with beta=0.75, linear LR decay performs well for shots=32.
- Shots=128 underperforms relative to baseline.
- We need to abort the process and fix the high-shots issue (perhaps address Tau first, then return to optimisation). Manual exploration, then redesign a sweep based on what we've learnt so far.

**Round 1**

- Update LR ranges: sweep LR, powers of 4 around an initial guess {Adam:2**-2, SGD: 2**-4, SGDM: 2\*\*-4 \* (1-momentum)}.
- Update shots: {32, 128} (previously: {32, 64, 128}).
- Set Loss = L2.
- Set Param quantisation = final.

**Round 0**

- Shots: {32, 64, 128}.
- Sweep LR, powers of 2 around an initial guess {Adam:2**-1, SGD: 2**-3, SGDM: 2\*\*-3 \* (1-momentum)}.
