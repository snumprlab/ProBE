"""Stage 3: Task-preserving sharing-guided quadratic anchor regularization.

Adds the gradient of:
    R(theta) = (lambda / 2) * sum_l w_l * ||theta_l - theta_l^prep||_2^2
directly to the parameter gradients before AdamW gradient clipping and moment estimation.

Layer weights w_l:
  - "sharing" (ProBE default):  w_l = 1 - s_l^k  (k = 10)
  - "uniform":                  w_l = 1
  - "inverted":                 w_l = s_l^k
  - "none":                     w_l = 0

Action input/output projections, timestep MLP, vision patch/pos embeddings and head have
w = 0 (unregularized). Biases and layer norms inherit their own scanned layer's w_l.
"""

from __future__ import annotations

import math
import re
from typing import Any, Literal, NamedTuple

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import optax

RegMode = Literal["sharing", "uniform", "inverted", "none"]


class AnchorState(NamedTuple):
    inner_state: optax.OptState
    reference: Any
    weights: Any
    penalty_loss: jax.Array
    grad_norm: jax.Array


def parameter_path(keys: tuple) -> str:
    """Convert a JAX pytree KeyPath into a slash-separated parameter path."""
    parts = []
    for key in keys:
        if isinstance(key, jax.tree_util.DictKey):
            parts.append(str(key.key))
        elif isinstance(key, jax.tree_util.GetAttrKey) and key.name == "value":
            continue
        else:
            raise ValueError(f"Unsupported pytree key path: {keys}")
    return "/".join(parts)


def is_non_llm_parameter(path: str) -> bool:
    """True for vision encoder, action expert (_1 suffix in llm subtree), and action/time IO."""
    return (
        path.startswith("PaliGemma/img/")
        or (path.startswith("PaliGemma/llm/") and re.search(r"/[^/]+_1(?:/|$)", path) is not None)
        or path.split("/", 1)[0] in {"action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"}
    )


def is_llm_layer_parameter(path: str) -> bool:
    """True for scanned base-LLM layer parameters (only trainable with --no-freeze-llm)."""
    return path.startswith("PaliGemma/llm/layers/") and not is_non_llm_parameter(path)


def is_scanned_layer(path: str) -> bool:
    return "/encoderblock/" in path or path.startswith("PaliGemma/llm/layers/")


def _tower_for_scanned_path(path: str) -> Literal["vision", "expert", "llm"] | None:
    if "/encoderblock/" in path and path.startswith("PaliGemma/img/"):
        return "vision"
    if path.startswith("PaliGemma/llm/layers/"):
        return "expert" if is_non_llm_parameter(path) else "llm"
    return None


def make_llm_freeze_filter() -> nnx.filterlib.Filter:
    """Return an NNX filter selecting base-LLM parameters to freeze during target adaptation."""
    def _is_llm(path, _val) -> bool:
        joined = "/".join(str(p) for p in path)
        return not is_non_llm_parameter(joined)

    return _is_llm


def _layer_weights_for_tower(
    ratios: list[float],
    *,
    mode: RegMode,
    k: float,
) -> list[float]:
    if mode == "none":
        return [0.0] * len(ratios)
    if mode == "uniform":
        return [1.0] * len(ratios)
    if mode == "sharing":
        return [float(1.0 - s**k) for s in ratios]
    if mode == "inverted":
        return [float(s**k) for s in ratios]
    raise ValueError(f"Unknown reg_mode: {mode!r}")


def build_anchor_weight_tree(
    trainable_params: Any,
    sharing_data: dict[str, Any] | None,
    *,
    mode: RegMode = "sharing",
    k: float = 10.0,
    allow_llm_layers: bool = False,
) -> Any:
    """Construct a pytree of per-layer anchor weights matching `trainable_params`.

    For scanned vision/action-expert (and optionally LLM) layers, every matrix, bias,
    and normalization tensor in layer l receives weight w_l (shape [num_layers]).
    Unregularized modules (action in/out, time MLP, vision patch/pos/head, final norms)
    receive weight 0.
    """
    if mode in ("sharing", "inverted") and sharing_data is None:
        raise ValueError(f"reg_mode={mode!r} requires sharing_ratios.json.")

    tower_weights: dict[str, list[float]] = {}
    if sharing_data is not None:
        for tower in ("vision", "expert", "llm"):
            if tower in sharing_data:
                ratios = sharing_data[tower]["sharing_ratios"]
                tower_weights[tower] = _layer_weights_for_tower(ratios, mode=mode, k=k)

    def _weight_for_leaf(keys, value):
        path = parameter_path(keys)
        if not is_non_llm_parameter(path) and not (allow_llm_layers and is_llm_layer_parameter(path)):
            raise ValueError(f"Unexpected trainable parameter for target adaptation: {path}")

        tower = _tower_for_scanned_path(path)
        if tower is None:
            # Vision stem/pos/head/encoder_norm, action_in_proj, action_out_proj, time_mlp_*, final_norm_1 -> w = 0
            return jnp.zeros((), dtype=jnp.float32)

        num_layers = value.shape[0]
        if mode == "none":
            w = [0.0] * num_layers
        elif mode == "uniform":
            w = [1.0] * num_layers
        else:
            if tower not in tower_weights:
                raise ValueError(f"Missing tower {tower!r} in sharing ratios JSON.")
            w = tower_weights[tower]
            if len(w) != num_layers:
                raise ValueError(f"Layer count mismatch for {path}: expected {num_layers}, got {len(w)}.")
        return jnp.asarray(w, dtype=jnp.float32)

    weights = jax.tree_util.tree_map_with_path(_weight_for_leaf, trainable_params)
    # Copy leaves so donated JIT optimizer states never alias shared buffers.
    return jax.tree.map(jnp.copy, weights)


def wrap_with_sharing_anchor(
    base_optimizer: optax.GradientTransformation,
    *,
    sharing_data: dict[str, Any] | None,
    reg_lambda: float,
    reg_k: float = 10.0,
    reg_mode: RegMode = "sharing",
    allow_llm_layers: bool = False,
) -> optax.GradientTransformation:
    """Wrap an optax optimizer with ProBE's sharing-guided quadratic anchor toward pi_prep."""
    if not math.isfinite(reg_lambda) or reg_lambda < 0:
        raise ValueError(f"reg_lambda must be finite and nonnegative, got {reg_lambda}.")

    def init_fn(params):
        weights = build_anchor_weight_tree(
            params,
            sharing_data,
            mode=reg_mode,
            k=reg_k,
            allow_llm_layers=allow_llm_layers,
        )
        reference = jax.tree.map(lambda x: jnp.array(x, dtype=jnp.float32, copy=True), params)
        return AnchorState(
            inner_state=base_optimizer.init(params),
            reference=reference,
            weights=weights,
            penalty_loss=jnp.zeros((), dtype=jnp.float32),
            grad_norm=jnp.zeros((), dtype=jnp.float32),
        )

    def update_fn(grads, state: AnchorState, params=None):
        if params is None:
            raise ValueError("Sharing-guided anchor requires current parameters.")
        delta = jax.tree.map(lambda x, ref: x.astype(jnp.float32) - ref, params, state.reference)

        def _weighted_grad(d, w):
            return reg_lambda * w.reshape(w.shape + (1,) * (d.ndim - w.ndim)) * d

        reg_grads = jax.tree.map(_weighted_grad, delta, state.weights)
        penalty_loss = 0.5 * sum(
            jnp.sum(d * g) for d, g in zip(jax.tree.leaves(delta), jax.tree.leaves(reg_grads), strict=True)
        )
        combined = jax.tree.map(lambda g, rg: (g + rg).astype(g.dtype), grads, reg_grads)
        updates, inner = base_optimizer.update(combined, state.inner_state, params)
        return updates, state._replace(
            inner_state=inner,
            penalty_loss=penalty_loss,
            grad_norm=optax.global_norm(combined),
        )

    return optax.GradientTransformation(init_fn, update_fn)
