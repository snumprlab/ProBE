"""Unit tests for ProBEPi0 pytree compatibility and eval-time separate wrist encoder."""

from __future__ import annotations

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import pi0_config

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


def test_training_pytree_matches_upstream_pi0_exactly():
    cfg = _tiny_config()
    upstream = cfg.create(jax.random.key(0))
    probe = _probe_model.create_probe_model(cfg, rng=jax.random.key(0))

    up_dict = nnx.state(upstream).to_pure_dict()
    pr_dict = nnx.state(probe).to_pure_dict()
    assert jax.tree.structure(up_dict) == jax.tree.structure(pr_dict)
    for u, p in zip(jax.tree.leaves(up_dict), jax.tree.leaves(pr_dict), strict=True):
        assert u.shape == p.shape
        np.testing.assert_array_equal(np.asarray(u), np.asarray(p))


def test_separate_wrist_encoder_routes_wrist_camera_to_prep_encoder():
    cfg = _tiny_config()
    tgt_model = _probe_model.create_probe_model(cfg, rng=jax.random.key(1))
    prep_model = _probe_model.create_probe_model(cfg, rng=jax.random.key(2))

    tgt_params = nnx.state(tgt_model).to_pure_dict()
    prep_img_params = nnx.state(prep_model).to_pure_dict()["PaliGemma"]["img"]

    split_model = _probe_model.create_probe_model(cfg, params=tgt_params, wrist_img_params=prep_img_params)
    assert split_model.separate_wrist_encoder

    obs = cfg.fake_obs(batch_size=1)
    base_tokens_split = split_model._embed_image(obs.images["base_0_rgb"], "base_0_rgb")
    base_tokens_tgt = tgt_model._embed_image(obs.images["base_0_rgb"], "base_0_rgb")
    np.testing.assert_allclose(
        np.asarray(base_tokens_split, dtype=np.float32), np.asarray(base_tokens_tgt, dtype=np.float32), atol=1e-5
    )

    wrist_tokens_split = split_model._embed_image(obs.images["left_wrist_0_rgb"], "left_wrist_0_rgb")
    wrist_tokens_prep = prep_model._embed_image(obs.images["left_wrist_0_rgb"], "left_wrist_0_rgb")
    np.testing.assert_allclose(
        np.asarray(wrist_tokens_split, dtype=np.float32), np.asarray(wrist_tokens_prep, dtype=np.float32), atol=1e-5
    )

    actions = split_model.sample_actions(jax.random.key(0), obs, num_steps=2)
    assert actions.shape == (1, 10, 32)
    assert jnp.all(jnp.isfinite(actions))
