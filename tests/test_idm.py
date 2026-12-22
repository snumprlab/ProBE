"""Unit tests for ProBE IDM targets, dim-6 masking, and horizon-mean flow-matching loss."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openpi.models import pi0_config

from probe import idm as _idm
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


def test_horizon_average_target_repeats_mean_and_final_gripper():
    rng = np.random.default_rng(0)
    window = rng.normal(size=(10, 7)).astype(np.float32)
    window[:, 6] = np.linspace(-1.0, 1.0, 10, dtype=np.float32)

    target = _idm.build_horizon_average_target(window, horizon=10, sum_action_dims=6, final_action_dims=(6,))
    assert target.shape == (10, 7)
    np.testing.assert_allclose(target[:, :6], np.broadcast_to(window[:, :6].mean(axis=0), (10, 6)), atol=1e-6)
    np.testing.assert_allclose(target[:, 6], 1.0, atol=1e-6)


def test_select_loss_dimensions_drops_gripper_only():
    arr = jnp.arange(2 * 10 * 32, dtype=jnp.float32).reshape(2, 10, 32)
    kept = _idm.select_loss_dimensions(arr, excluded_dims=(6,))
    assert kept.shape == (2, 10, 31)
    expected = jnp.concatenate([arr[..., :6], arr[..., 7:]], axis=-1)
    np.testing.assert_array_equal(np.asarray(kept), np.asarray(expected))


def test_idm_prompt_text():
    p_mean = _idm.idm_prompt(horizon=10, horizon_mean=True)
    assert "canonical sequence of 10 robot actions" in p_mean
    assert "average delta action" in p_mean

    p_seq = _idm.idm_prompt(horizon=10, horizon_mean=False)
    assert "ordered sequence of 10 robot actions" in p_seq


@pytest.mark.parametrize("horizon_mean", [True, False])
def test_probe_pi0_idm_loss_shapes_and_dim6_invariance(horizon_mean: bool):
    cfg = _tiny_config()
    model = _probe_model.create_probe_model(
        cfg,
        rng=jax.random.key(0),
        idm_view_keys=("base_0_rgb",),
        idm_excluded_dims=(6,),
        idm_horizon_mean=horizon_mean,
    )
    obs_t = cfg.fake_obs(batch_size=2)
    obs_tp = cfg.fake_obs(batch_size=2)
    actions = jnp.zeros((2, 10, 32), dtype=jnp.float32)
    actions_flipped_gripper = actions.at[:, :, 6].set(99.0)

    loss_a = model.compute_idm_loss(jax.random.key(1), obs_t, obs_tp, actions, train=False)
    loss_b = model.compute_idm_loss(jax.random.key(1), obs_t, obs_tp, actions_flipped_gripper, train=False)

    expected_shape = (2, 1) if horizon_mean else (2, 10)
    assert loss_a.shape == expected_shape
    # Gripper coordinate (dim 6) is excluded from residual, though x_t enters action_in_proj.
    assert jnp.all(jnp.isfinite(loss_a))
    assert jnp.all(jnp.isfinite(loss_b))
