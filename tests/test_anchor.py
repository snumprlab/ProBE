"""Unit tests for Stage 3 sharing-guided quadratic anchor and LLM freeze filter."""

from __future__ import annotations

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from openpi.models import pi0_config

from probe import anchor as _anchor
from probe import model as _probe_model


def _tiny_config() -> pi0_config.Pi0Config:
    return pi0_config.Pi0Config(
        pi05=True,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        action_dim=32,
        action_horizon=10,
        max_token_len=48,
        discrete_state_input=True,
    )


def _dummy_sharing(num_vision: int = 27, num_expert: int = 4) -> dict:
    return {
        "vision": {"sharing_ratios": np.linspace(0.95, 0.50, num_vision).tolist()},
        "expert": {"sharing_ratios": np.linspace(0.98, 0.40, num_expert).tolist()},
        "llm": {"sharing_ratios": np.linspace(0.90, 0.30, num_expert).tolist()},
    }


def test_llm_freeze_filter_separates_base_llm_and_expert():
    cfg = _tiny_config()
    model = _probe_model.create_probe_model(cfg, rng=jax.random.key(0))
    freeze_filter = _anchor.make_llm_freeze_filter()
    trainable_filter = nnx.All(nnx.Param, nnx.Not(freeze_filter))
    _, trainable, frozen = nnx.split(model, trainable_filter, ...)

    trainable_paths = [_anchor.parameter_path(k) for k, _ in jax.tree_util.tree_flatten_with_path(trainable)[0]]
    frozen_paths = [_anchor.parameter_path(k) for k, _ in jax.tree_util.tree_flatten_with_path(frozen)[0]]

    # Vision encoder, action expert (_1), action IO, and time MLP must be trainable.
    assert any(p.startswith("PaliGemma/img/") for p in trainable_paths)
    assert any("mlp_1" in p for p in trainable_paths)
    assert any(p.startswith("action_in_proj/") for p in trainable_paths)
    assert any(p.startswith("action_out_proj/") for p in trainable_paths)
    assert any(p.startswith("time_mlp_in/") for p in trainable_paths)

    # Base LLM embedding, layers (without _1), and final_norm must be frozen.
    assert any("embedder" in p for p in frozen_paths)
    assert any("PaliGemma/llm/layers/mlp/" in p for p in frozen_paths)
    assert all(_anchor.is_non_llm_parameter(p) for p in trainable_paths)
    assert all(not _anchor.is_non_llm_parameter(p) for p in frozen_paths)


def test_anchor_weights_match_formula_and_zero_out_io():
    cfg = _tiny_config()
    model = _probe_model.create_probe_model(cfg, rng=jax.random.key(0))
    freeze_filter = _anchor.make_llm_freeze_filter()
    _, trainable, _ = nnx.split(model, nnx.All(nnx.Param, nnx.Not(freeze_filter)), ...)

    sharing = _dummy_sharing(num_vision=27, num_expert=4)
    k = 10.0
    weights = _anchor.build_anchor_weight_tree(trainable, sharing, mode="sharing", k=k)

    expected_vision = np.array([1.0 - s**k for s in sharing["vision"]["sharing_ratios"]], dtype=np.float32)
    expected_expert = np.array([1.0 - s**k for s in sharing["expert"]["sharing_ratios"]], dtype=np.float32)

    for keys, w in jax.tree_util.tree_flatten_with_path(weights)[0]:
        path = _anchor.parameter_path(keys)
        w_np = np.asarray(w)
        if "/encoderblock/" in path:
            np.testing.assert_allclose(w_np, expected_vision, atol=1e-6)
        elif path.startswith("PaliGemma/llm/layers/"):
            np.testing.assert_allclose(w_np, expected_expert, atol=1e-6)
        else:
            # Action in/out, time MLP, vision stem/pos/head, encoder_norm, final_norm_1 -> unregularized (0).
            assert w_np.shape == () and float(w_np) == 0.0, f"Expected 0 for {path}, got {w_np}"


def test_anchor_gradient_and_penalty_math():
    cfg = _tiny_config()
    model = _probe_model.create_probe_model(cfg, rng=jax.random.key(0))
    freeze_filter = _anchor.make_llm_freeze_filter()
    _, trainable, _ = nnx.split(model, nnx.All(nnx.Param, nnx.Not(freeze_filter)), ...)

    sharing = _dummy_sharing(num_vision=27, num_expert=4)
    lam = 5e-2
    tx = _anchor.wrap_with_sharing_anchor(
        optax.sgd(learning_rate=1.0),
        sharing_data=sharing,
        reg_lambda=lam,
        reg_k=10.0,
        reg_mode="sharing",
    )
    opt_state = tx.init(trainable)

    # Shift params by +0.1 from reference and pass zero IDM gradient.
    shifted = jax.tree.map(lambda x: x + 0.1, trainable)
    zero_grads = jax.tree.map(jnp.zeros_like, shifted)
    updates, new_state = tx.update(zero_grads, opt_state, shifted)

    # With SGD(lr=1.0), update = -reg_grad = -lam * w * (param - ref).
    expected_penalty = 0.0
    for (k1, upd), (k2, w), (_, p), (_, ref) in zip(
        jax.tree_util.tree_flatten_with_path(updates)[0],
        jax.tree_util.tree_flatten_with_path(opt_state.weights)[0],
        jax.tree_util.tree_flatten_with_path(shifted)[0],
        jax.tree_util.tree_flatten_with_path(opt_state.reference)[0],
        strict=True,
    ):
        assert k1 == k2
        d = p.astype(jnp.float32) - ref
        w_b = w.reshape(w.shape + (1,) * (d.ndim - w.ndim))
        expected_reg_grad = lam * w_b * d
        np.testing.assert_allclose(np.asarray(upd), np.asarray(-expected_reg_grad), atol=1e-5)
        expected_penalty += float(0.5 * jnp.sum(d * expected_reg_grad))

    np.testing.assert_allclose(float(new_state.penalty_loss), expected_penalty, rtol=1e-5)
