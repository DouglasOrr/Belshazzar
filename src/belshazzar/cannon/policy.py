"""Train a policy to place disks of paint to reproduce a raster target."""

import inspect
import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import Array
from tqdm.auto import tqdm

# ----------------------------------------------------------------------------
# State representation (grid-flexible; grid size comes from the target shape)


def init_state(target: Array) -> Array:
    """Ternary start state: -1 blank, +1 needs ink, nothing covered yet."""
    return jnp.where(target > 0.5, 1.0, -1.0)


def advance_state(state: Array, shots: Array) -> Array:
    """Paint one integer (r, y, x) shot per item; covered pixels freeze at 0.

    ``state`` is (H, W) or (B, H, W) ternary; ``shots`` is (3,) or (B, 3) in
    cannon ``(radius, row, col)`` order.
    """
    h, w = state.shape[-2], state.shape[-1]
    r, y, x = shots[..., 0], shots[..., 1], shots[..., 2]
    gy, gx = jnp.mgrid[0:h, 0:w]
    d2 = (gy - y[..., None, None]) ** 2 + (gx - x[..., None, None]) ** 2
    disk = d2 <= r[..., None, None] ** 2
    return jnp.where((state == 0) | disk, 0.0, state)


def mismatch(state: Array, target: Array) -> Array:
    """Fraction of pixels where covered-status disagrees with the target.

    Scalar for a single (H, W) pair, or a per-item (B,) array for a batch.
    """
    return jnp.mean((state == 0) != (target > 0.5), axis=(-2, -1))


def cat_entropy(logits: Array) -> Array:
    """Shannon entropy of the categorical ``logits`` over the last axis."""
    logp = jax.nn.log_softmax(logits, axis=-1)
    return -jnp.sum(jnp.exp(logp) * logp, axis=-1)


# ----------------------------------------------------------------------------
# Network: CNN trunk over the state, a flat joint xy head, radius and value.


class ResBlock(eqx.Module):
    conv1: eqx.nn.Conv2d
    conv2: eqx.nn.Conv2d

    def __init__(self, width: int, key: Array):
        k1, k2 = jax.random.split(key)
        self.conv1 = eqx.nn.Conv2d(width, width, 3, padding=1, key=k1)
        self.conv2 = eqx.nn.Conv2d(width, width, 3, padding=1, key=k2)

    def __call__(self, x: Array) -> Array:
        return x + self.conv2(jax.nn.relu(self.conv1(jax.nn.relu(x))))


def _zero_init(mod: eqx.Module) -> eqx.Module:
    """Zero the array leaves (weight; bias if present) of a Linear/Embedding."""

    def where(m: eqx.Module) -> tuple:
        bias = getattr(m, "bias", None)
        return (m.weight,) if bias is None else (m.weight, bias)

    return eqx.tree_at(where, mod, tuple(jnp.zeros_like(x) for x in where(mod)))


def _gather_patch(h: Array, y: Array, x: Array, k: int) -> Array:
    """Flatten a dense k x k feature patch around (y, x)."""
    half = k // 2
    hp = jnp.pad(h, ((0, 0), (half, half), (half, half)))
    return jax.lax.dynamic_slice(hp, (0, y, x), (h.shape[0], k, k)).reshape(-1)


class MLP(eqx.Module):
    """Two-layer head: a pointwise hidden projection then a zero-init output."""

    hidden: eqx.nn.Linear
    out: eqx.nn.Linear

    def __init__(
        self,
        in_features: int,
        out_features: int,
        width: int,
        *,
        key: Array,
        out_bias: bool,
    ):
        k1, k2 = jax.random.split(key)
        self.hidden = eqx.nn.Linear(in_features, width, use_bias=False, key=k1)
        self.out = _zero_init(
            eqx.nn.Linear(width, out_features, use_bias=out_bias, key=k2)
        )

    def __call__(self, x: Array) -> Array:
        return self.out(jax.nn.relu(self.hidden(x)))

    @property
    def in_features(self) -> int:
        return self.hidden.in_features

    @property
    def out_features(self) -> int:
        return self.out.out_features


class Model(eqx.Module):
    """CNN policy; grid- and radius-flexible (grid size taken from the state).

    Predicts a flat ``H*W`` joint categorical over (y, x), a radius categorical
    at the sampled position, and a scalar value baseline.
    """

    VERSION = "core-000"

    input_conv: eqx.nn.Conv2d
    trunk: tuple[ResBlock, ...]
    film: eqx.nn.Embedding
    head_yx: MLP
    head_r: MLP
    head_value: MLP
    patch_k: int = eqx.field(static=True)
    config: dict = eqx.field(static=True)

    def __init__(
        self,
        *,
        n_radius: int,
        n_shots: int,
        key: Array,
        width: int = 64,
        depth: int = 8,
        patch_k: int = 5,
    ):
        ks = jax.random.split(key, depth + 5)
        k_in, k_yx, k_rad, k_val, k_film, *k_trunk = ks
        self.input_conv = eqx.nn.Conv2d(1, width, 3, padding=1, key=k_in)
        self.trunk = tuple(ResBlock(width, key=k) for k in k_trunk)
        self.film = _zero_init(eqx.nn.Embedding(n_shots + 1, 2 * width, key=k_film))
        self.head_yx = MLP(width, 1, width, key=k_yx, out_bias=False)
        self.head_r = MLP(
            width * patch_k * patch_k, n_radius, width, key=k_rad, out_bias=True
        )
        self.head_value = MLP(width, 1, width, key=k_val, out_bias=True)
        self.patch_k = patch_k
        self.config = {
            "version": type(self).VERSION,
            "class": type(self).__name__,
            "ctor": {
                "n_radius": n_radius,
                "n_shots": n_shots,
                "width": width,
                "depth": depth,
                "patch_k": patch_k,
            },
        }

    def embed(self, state: Array, remaining: Array) -> Array:
        """Features for a (H, W) ``state`` given ``remaining`` shots left.

        ``remaining`` counts the next shot too (>= 1). Returns (C, H, W) features
        conditioned on the count, applied after the trunk.
        """
        h = jax.nn.relu(self.input_conv(state[None]))
        for block in self.trunk:
            h = block(h)
        g, b = jnp.split(self.film(remaining.astype(jnp.int32)), 2)
        return (1 + g[:, None, None]) * h + b[:, None, None]

    def yx_logits(self, h: Array) -> Array:
        """features (C, H, W) -> logits (H*W,)"""
        return self.head_yx(h.reshape(h.shape[0], -1)).squeeze(0)

    def r_logits(self, h: Array, y: Array, x: Array) -> Array:
        """features (C, H, W), y (), x () -> logits (n_radius,)"""
        return self.head_r(_gather_patch(h, y, x, self.patch_k))

    def value(self, h: Array) -> Array:
        """features (C, H, W) -> value ()"""
        return self.head_value(h.mean(axis=(-1, -2))).squeeze(0)


# ----------------------------------------------------------------------------
# REINFORCE training step: full ``n_shots``-long sequential episode per item.


def reinforce_step(
    model: Model,
    targets: Array,
    key: Array,
    *,
    n_shots: int,
    discount: float,
    entropy_weight: float,
) -> tuple[Array, tuple[Array, Array, Array, Array, Array, Array]]:
    """One REINFORCE step over a batch of full ``n_shots`` episodes.

    Each item rolls out ``n_shots`` shots with a shared ``discount``; per-step
    reward is the mismatch it removes, returns are discounted sums of future
    rewards, and a learned value head (stop-grad) is the policy baseline. The
    entropy bonus is normalised per head by its flat entropy: the yx term by
    ``log(H*W)`` and the radius term by ``log(n_radius)``.

    ``discount=1`` is the idea.md undiscounted-MC case (each shot credits all
    later improvements); ``discount -> 0`` recovers the myopic per-step reward
    (though the input states still reflect the accumulated rollout). ``targets``
    is (B, H, W) binary. Returns (loss, aux) with aux = (reward, yx_entropy,
    r_entropy, log_prob, value, value_loss); the first five are shaped
    (B, n_shots), ``value_loss`` is a scalar.

    ``n_shots`` is structural (it fixes the scan length), so when wrapping in
    ``jax.jit`` it must be a static arg, e.g.
    ``jax.jit(f, static_argnames=("n_shots",))``.
    """

    b, h, w = targets.shape

    def _rollout(target: Array, key: Array) -> tuple:
        """One item's full ``n_shots`` episode; returns per-step (T,) arrays."""

        def _step(carry: tuple, key: Array) -> tuple:
            state, remaining = carry
            k_yx, k_r = jax.random.split(key)

            # Sample a shot
            h = model.embed(state, remaining)
            yx_logits = model.yx_logits(h)
            yx = jax.random.categorical(k_yx, yx_logits)
            y, x = jnp.divmod(yx, w)
            r_logits = model.r_logits(h, y, x)
            r = jax.random.categorical(k_r, r_logits)

            # State update and reward
            state_next = advance_state(state, jnp.stack([r, y, x]))
            reward = mismatch(state, target) - mismatch(state_next, target)
            logp = jax.nn.log_softmax(yx_logits)[yx] + jax.nn.log_softmax(r_logits)[r]
            yx_ent = cat_entropy(yx_logits)
            r_ent = cat_entropy(r_logits)
            value = model.value(h)
            return (state_next, remaining - 1), (reward, logp, yx_ent, r_ent, value)

        state = init_state(target)
        _, traj = jax.lax.scan(_step, (state, n_shots), jax.random.split(key, n_shots))
        return traj

    reward, logp, yx_ent, r_ent, value = jax.vmap(_rollout)(
        targets, jax.random.split(key, b)
    )  # each (B, T=n_shots)

    # Discounted returns G_t = sum_{k>=t} gamma^(k-t) * reward_k, shape (B, T).
    _, G = jax.lax.scan(
        lambda acc, r: (discount * acc + r, discount * acc + r),
        jnp.zeros(b),
        reward.T,  # (T, B)
        reverse=True,
    )
    G = G.T

    adv = G - jax.lax.stop_gradient(value)
    value_loss = jnp.mean((value - G) ** 2)
    n_radius = model.head_r.out_features
    entropy_term = jnp.mean(yx_ent) / jnp.log(h * w) + jnp.mean(r_ent) / jnp.log(
        n_radius
    )
    loss = -jnp.mean(adv * logp) + value_loss - entropy_weight * entropy_term
    return loss, (reward, yx_ent, r_ent, logp, value, value_loss)


# ----------------------------------------------------------------------------
# Training loop


def train_model(
    model: Model,
    patches: np.ndarray,
    *,
    n_shots: int,
    key: Array,
    steps: int = 2**9,
    lr: float = 2**-9,
    batch: int = 16,
    discount: float = 1.0,
    entropy_weight: float = 2**-6,
    entropy_schedule: Literal["constant", "linear_decay"] = "linear_decay",
    beta1: float = 0.8,
    beta2: float = 0.9,
    wd: float = 0.0,
    lr_schedule: Literal["constant", "linear_decay"] = "linear_decay",
    progress: bool = True,
) -> Iterator[tuple[Model, dict]]:
    """Train ``model`` over ``steps`` minibatch updates sampled from ``patches``.

    ``patches`` is a host (N, H, W) array of 0-255 intensity tiles (e.g.
    ``B.data.load_font("...")["patches"]``); each batch is a random draw with
    replacement, binarised at >127. ``n_shots`` is the episode length passed to
    ``reinforce_step``. ``entropy_weight`` is the entropy bonus at step 0;
    ``entropy_schedule`` is 'constant' (fixed weight) or 'linear_decay' (the
    weight falls linearly to zero at the last step). ``lr_schedule`` is
    'constant' or 'linear_decay' (the learning rate falls linearly from ``lr``
    to zero over the run). ``progress`` shows a tqdm progress bar. Is a
    generator yielding ``(model, row)`` per step, where ``model`` is the trained
    weights after that step and ``row`` is a log dict (step, loss, reward,
    yx_entropy, r_entropy, value_loss, value, final_mismatch, elapsed). ``elapsed``
    is seconds since the first step.
    """

    def entropy_at(it: int) -> float:
        if entropy_schedule == "constant":
            return entropy_weight
        if entropy_schedule == "linear_decay":
            return entropy_weight * (1 - it / max(steps - 1, 1))
        raise ValueError(f"unknown entropy_schedule {entropy_schedule!r}")

    rate = (
        optax.linear_schedule(lr, 0.0, steps) if lr_schedule == "linear_decay" else lr
    )
    opt = optax.adamw(rate, b1=beta1, b2=beta2, weight_decay=wd)
    opt_state = opt.init(model)
    step = jax.jit(
        jax.value_and_grad(reinforce_step, argnums=0, has_aux=True),
        static_argnames=("n_shots",),
    )
    start = time.perf_counter()
    for it in tqdm(range(steps), disable=not progress):
        key, idx_key = jax.random.split(key)
        idx = jax.random.randint(idx_key, (batch,), 0, len(patches))
        targets = jnp.asarray((patches[idx] > 127).astype(np.float32))
        key, subkey = jax.random.split(key)
        (loss, (reward, yx_ent, r_ent, _, value, value_loss)), grads = step(
            model,
            targets,
            subkey,
            n_shots=n_shots,
            discount=discount,
            entropy_weight=entropy_at(it),
        )
        updates, opt_state = opt.update(grads, opt_state, model)
        model = eqx.apply_updates(model, updates)
        init_mismatch = jnp.mean(targets, axis=(-2, -1))  # all-blank init state
        final_mismatch = init_mismatch - jnp.sum(reward, axis=-1)
        row = {
            "step": it,
            "loss": float(loss),
            "reward": float(reward.mean()),
            "yx_entropy": float(yx_ent.mean()),
            "r_entropy": float(r_ent.mean()),
            "value": float(value.mean()),
            "value_loss": float(value_loss),
            "final_mismatch": float(final_mismatch.mean()),
            "elapsed": float(time.perf_counter() - start),
        }
        yield model, row


def train(
    patches: np.ndarray,
    n_shots: int,
    seed: int = 0,
    **kwargs,
) -> tuple[Model, list[dict]]:
    """Build and train a policy in one call from a ``seed``.

    ``kwargs`` are split between the ``Model`` constructor (width, depth,
    n_radius) and ``train_model`` (steps, lr, batch, ...); ``n_shots`` is
    shared and required. The seed is folded (non-zero salts) into separate
    model-init and training streams.
    """
    model_params = set(inspect.signature(Model.__init__).parameters) - {"self", "key"}
    train_params = set(inspect.signature(train_model).parameters) - {"model", "patches"}
    unknown = set(kwargs) - model_params - train_params
    if unknown:
        raise TypeError(f"unexpected arguments to train: {sorted(unknown)}")
    model_kw = {k: v for k, v in kwargs.items() if k in model_params}
    train_kw = {k: v for k, v in kwargs.items() if k in train_params}
    key = jax.random.key(seed)
    model = Model(n_shots=n_shots, key=jax.random.fold_in(key, 0x51ED), **model_kw)
    log = []
    for trained, row in train_model(
        model,
        patches,
        n_shots=n_shots,
        key=jax.random.fold_in(key, 0x71A1),
        **train_kw,
    ):
        model = trained
        log.append(row)
    return model, log


# ----------------------------------------------------------------------------
# Checkpointing: single self-describing file = JSON header + eqx leaf stream.


def save_checkpoint(path: Path, model: Model) -> None:
    """Write ``model`` to ``path`` as a JSON header line plus its eqx leaf stream.

    The header is ``model.config`` (version tag, class name, ctor args), so the
    file alone is enough to rebuild the module with ``load_checkpoint``.
    """
    with open(path, "wb") as f:
        f.write(json.dumps(model.config, sort_keys=True).encode() + b"\n")
        eqx.tree_serialise_leaves(f, model)


def load_checkpoint(path: Path, cls: type[Model] = Model) -> Model:
    """Load a checkpoint written by ``save_checkpoint``, verifying version + class.

    ``cls`` must produce a module whose static fields (architecture choices)
    match the checkpoint; the ctor args come from the header. Raises on a
    ``VERSION`` or class-name mismatch.
    """
    with open(path, "rb") as f:
        config = json.loads(f.readline())
        if config["version"] != cls.VERSION:
            raise ValueError(
                f"checkpoint version {config['version']!r} != {cls.VERSION!r}"
            )
        if config["class"] != cls.__name__:
            raise ValueError(
                f"checkpoint class {config['class']!r} != {cls.__name__!r}"
            )
        like = cls(**config["ctor"], key=jax.random.key(0))
        model = eqx.tree_deserialise_leaves(f, like)
    return model


# ----------------------------------------------------------------------------
# Greedy (argmax) inference.


def greedy_shot(model: Model, state: Array, remaining: int) -> Array:
    """Best (r, y, x) shot for a (H, W) ``state`` with ``remaining`` shots left."""
    h = model.embed(state, jnp.asarray(remaining))
    y, x = jnp.divmod(jnp.argmax(model.yx_logits(h)), state.shape[-1])
    r = jnp.argmax(model.r_logits(h, y, x))
    return jnp.stack([r, y, x])


def greedy_rollout(model: Model, targets: Array, n_shots: int) -> tuple[Array, Array]:
    """Greedy (argmax) rollout of ``n_shots`` shots per item.

    Returns (states, shots): ``states`` is (B, n_shots, H, W), the painted
    state after each shot; ``shots`` is (B, n_shots, 3) in cannon (r, y, x)
    order.
    """

    def _step(carry: tuple, _) -> tuple:
        state, remaining = carry
        shot = jax.vmap(greedy_shot, in_axes=(None, 0, None))(model, state, remaining)
        state_next = advance_state(state, shot)
        return (state_next, remaining - 1), (state_next, shot)

    state = init_state(targets)
    _, (states, shots) = jax.lax.scan(_step, (state, n_shots), xs=None, length=n_shots)
    return states.transpose(1, 0, 2, 3), shots.transpose(1, 0, 2)


def solve(model: Model, target: Array, n_shots: int) -> Array:
    """Greedy-argmax ``n_shots``-shot painting of a single (H, W) ``target``.

    Returns (n_shots, 3) integer shots in cannon (r, y, x) order, ready for
    ``render``, ``refine`` or ``quantise``.
    """
    _, shots = greedy_rollout(model, target[None], n_shots)
    return shots[0]
