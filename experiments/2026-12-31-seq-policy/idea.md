# Sequential policy for circle placement

A trained policy solver for the cannon problem.

## Goal

Train a policy to place circles sequentially to approximate a 128×128 binary glyph image, minimising mismatch.

Each shot is an integer `(x, y, r)`. The policy is conditioned on the target and the current partial rendering.

## State representation

Use a single ternary image:

- `-1`: target is 0, ink is 0.
- `0`: target is X, ink is 1 (already covered; no longer fixable or needs attention).
- `+1`: target is 1, ink is 0 (still needs filling).

The idea is to collapse pixels that no longer matter, as future shots cannot ever remove ink.

Include remaining shot count as an additional scalar input.

## Policy architecture

CNN over the state image, producing:

1. A 128×128 categorical distribution over `(x, y)`.
2. A small MLP predicting a categorical distribution over integer `r`, conditioned on the sampled `(x, y)` and CNN features.

Factorisation:

\[
p(x,y,r\mid s) = p(x,y\mid s) p(r\mid x,y,s)
\]

Sample centre, then radius.

## Training

Use policy gradients (REINFORCE).

- Roll out a complete sequence of shots.
- Reward is reduction in mismatch relative to the current state, with undiscounted Monte Carlo returns. Thus each action gets credit for the subsequent improvement, including improvements enabled by future shots.
- Train a value function as a state-dependent baseline.
- Policy loss, where $L_t$ is mismatch before shot $t$, and $L_T$ is final mismatch. $V(s_t)$ is the learned baseline

$$
\mathcal L_\pi = -\sum_t(L_t-L_T-V(s_t)) \log p(x_t,y_t,r_t\mid s_t)
$$

- Value loss: squared error against Monte Carlo returns.

Initially use fixed shot count and no discounting.

## Evaluation and refinement

Compare against existing greedy and differentiable-renderer approaches.

Optionally follow with the existing local refinement: move each shot in turn to one of its 26 adjacent integer settings and keep improvements.

Imitation learning from greedy trajectories is a possible fallback / architectural bench test; it ideally doesn't form part of the training procedure.
