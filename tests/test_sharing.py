"""Unit tests for Stage 2 neuron sharing ratio measurement."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import pi0_config

from probe import model as _probe_model
from probe import sharing as _sharing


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


def test_compute_sharing_ratios_exact_formula():
    # Layer 0: neuron 0 inactive (<0.01), neuron 1 shared (0.20 vs 0.30, ratio 1.5 < 2),
    # neuron 2 policy-only (0.40 vs 0.10, ratio 4 >= 2), neuron 3 idm-only (0.00 vs 0.05).
    p_pol = {"vision": np.array([[0.005, 0.20, 0.40, 0.00]])}
    p_idm = {"vision": np.array([[0.004, 0.30, 0.10, 0.05]])}

    out = _sharing.compute_sharing_ratios(p_pol, p_idm, active_threshold=0.01, ratio_threshold=2.0)
    layer = out["vision"]["layers"][0]
    assert layer["active"] == 3
    assert layer["shared"] == 1
    assert layer["policy_only"] == 1
    assert layer["idm_only"] == 1
    np.testing.assert_allclose(layer["shared_frac"], 1.0 / 3.0)


def test_measure_sharing_ratios_hooks_on_unmodified_openpi():
    cfg = _tiny_config()
    model = _probe_model.create_probe_model(cfg, rng=jax.random.key(0))
    model.eval()

    obs = cfg.fake_obs(batch_size=2)
    act = jnp.zeros((2, 10, 32), dtype=jnp.float32)
    demo_batches = [(obs, act), (obs, act)]
    probe_batches = [(obs, obs, act), (obs, obs, act)]

    out = _sharing.measure_sharing_ratios(model, demo_batches, probe_batches, seed=1701)
    assert len(out["vision"]["sharing_ratios"]) == 27
    assert len(out["expert"]["sharing_ratios"]) == 4
    assert len(out["llm"]["sharing_ratios"]) == 4
    for tower in ("vision", "expert", "llm"):
        ratios = out[tower]["sharing_ratios"]
        assert all(0.0 <= s <= 1.0 for s in ratios)
