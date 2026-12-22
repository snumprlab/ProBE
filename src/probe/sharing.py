"""Stage 2: Layer-wise neuron sharing ratio measurement.

Measures MLP neuron activation probabilities p^r_{l,i} (fraction of tokens whose gate
pre-activation is positive) on pi_prep for two forward-only runs at tau = 1:
  - manipulation on source demonstrations
  - IDM on source probing segments

A neuron is active if max_r p^r_{l,i} >= 0.01 and shared if, in addition,
max_r p^r_{l,i} < 2 * min_r p^r_{l,i}. The layer sharing ratio is s_l = shared / active.

Uses Flax `mutable=["intermediates"]` with scoped context hooks so upstream openpi's
SigLIP and Gemma implementations require zero edits.
"""

from __future__ import annotations

from collections.abc import Iterable
import contextlib
import json
import pathlib
from typing import Any

import flax.linen as nn
import flax.nnx as nnx
from flax.nnx.bridge import variables as bridge_variables
import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import lora as _lora
from openpi.models import model as _model
from openpi.models import pi0 as _pi0
from openpi.models import siglip as _siglip

from probe import model as _probe_model

TOWERS = ("vision", "expert", "llm")


def compute_sharing_ratios(
    p_policy: dict[str, np.ndarray],
    p_idm: dict[str, np.ndarray],
    *,
    active_threshold: float = 0.01,
    ratio_threshold: float = 2.0,
) -> dict[str, Any]:
    """Compute per-layer sharing ratios s_l from per-neuron activation probabilities.

    Args:
        p_policy: dict mapping tower name ("vision", "expert", "llm") to float array [num_layers, num_neurons].
        p_idm: same shape as p_policy, measured on the IDM path.
        active_threshold: minimum max_r p^r_{l,i} for a neuron to be considered active (default 0.01).
        ratio_threshold: maximum max_r p / min_r p for an active neuron to be shared (default 2.0).

    Returns:
        Dictionary with per-tower sharing ratios and detailed per-layer neuron counts.
    """
    result: dict[str, Any] = {
        "active_threshold": active_threshold,
        "ratio_threshold": ratio_threshold,
    }
    for tower in p_policy:
        pp = np.asarray(p_policy[tower], dtype=np.float64)
        pi = np.asarray(p_idm[tower], dtype=np.float64)
        if pp.shape != pi.shape or pp.ndim != 2:
            raise ValueError(f"Expected 2D matching arrays for tower {tower!r}, got {pp.shape} vs {pi.shape}.")

        p_max = np.maximum(pp, pi)
        p_min = np.minimum(pp, pi)
        active = p_max >= active_threshold
        # Equivalent to max_r p < ratio_threshold * min_r p (safely handles p_min == 0).
        shared = active & (p_max < ratio_threshold * p_min)
        policy_only = active & ~shared & (pp > pi)
        idm_only = active & ~shared & (pi > pp)

        layers = []
        ratios = []
        for layer_idx in range(pp.shape[0]):
            n_active = int(active[layer_idx].sum())
            n_shared = int(shared[layer_idx].sum())
            ratio = float(n_shared / n_active) if n_active > 0 else 1.0
            ratios.append(ratio)
            layers.append(
                {
                    "layer": layer_idx,
                    "active": n_active,
                    "shared": n_shared,
                    "policy_only": int(policy_only[layer_idx].sum()),
                    "idm_only": int(idm_only[layer_idx].sum()),
                    "shared_frac": ratio,
                }
            )
        result[tower] = {"sharing_ratios": ratios, "layers": layers}
    return result


@contextlib.contextmanager
def _capture_mlp_activation_hooks():
    """Temporarily instrument Flax scan + SigLIP/Gemma MLPs to sow pre-activation > 0 counts."""
    orig_scan = nn.scan
    orig_ff_call = _lora.FeedForward.__call__
    orig_mlp_call = _siglip.MlpBlock.__call__
    token_weight: list[jax.Array | None] = [None]

    def _scan_with_intermediates(target, *args, variable_axes=None, **kwargs):
        return orig_scan(target, *args, variable_axes={**(variable_axes or {}), "intermediates": 0}, **kwargs)

    def _ff_call(self, x):
        out = orig_ff_call(self, x)
        if self.name == "mlp_1" or (self.name == "mlp" and token_weight[0] is not None):
            xf = x.astype(jnp.float32)
            gate_w = self.w_gating[0].astype(jnp.float32)
            on = (xf @ gate_w > 0).astype(jnp.float32)
            if self.name == "mlp":
                on = on * token_weight[0][..., None]
            self.sow("intermediates", "act_count", jnp.sum(on, axis=tuple(range(on.ndim - 1))))
        return out

    def _mlp_call(self, x, deterministic=True):
        out = orig_mlp_call(self, x, deterministic=deterministic)
        dense = self.variables["params"]["Dense_0"]
        z = x.astype(jnp.float32) @ dense["kernel"].astype(jnp.float32) + dense["bias"].astype(jnp.float32)
        on = (z > 0).astype(jnp.float32)
        self.sow("intermediates", "act_count", jnp.sum(on, axis=tuple(range(on.ndim - 1))))
        return out

    nn.scan = _scan_with_intermediates
    _lora.FeedForward.__call__ = _ff_call
    _siglip.MlpBlock.__call__ = _mlp_call
    try:
        yield token_weight
    finally:
        nn.scan = orig_scan
        _lora.FeedForward.__call__ = orig_ff_call
        _siglip.MlpBlock.__call__ = orig_mlp_call


def _apply_recording(bridged, *args, want: str | None = None, **kwargs):
    """Run a ToNNX-bridged Linen module with mutable intermediates without mutating NNX state."""
    variables = bridge_variables.nnx_attrs_to_linen_vars({k: getattr(bridged, k) for k in bridged.linen_attributes})
    out, updates = bridged.module.apply(variables, *args, mutable=["intermediates"], **kwargs)
    flat = jax.tree_util.tree_flatten_with_path(updates["intermediates"])[0]
    keep = [v for path, v in flat if want is None or any(getattr(k, "key", None) == want for k in path)]
    if len(keep) != 1:
        raise RuntimeError(f"Expected 1 recorded intermediate for {want!r}, got {len(keep)}.")
    return out, keep[0]


def measure_sharing_ratios(
    model: _probe_model.ProBEPi0,
    demo_batches: Iterable[tuple[_model.Observation, jax.Array]],
    probe_batches: Iterable[tuple[_model.Observation, _model.Observation, jax.Array]],
    *,
    active_threshold: float = 0.01,
    ratio_threshold: float = 2.0,
    seed: int = 1701,
) -> dict[str, Any]:
    """Run forward passes on pi_prep at tau = 1 and return layer-wise sharing ratios."""
    graphdef, state = nnx.split(model)
    view_keys = model.idm_view_keys

    with _capture_mlp_activation_hooks() as token_weight:
        vision_acc: list[tuple[jax.Array, int]] = []
        orig_embed_image = _probe_model.ProBEPi0._embed_image

        def _recording_embed_image(self, image, name):
            (tokens, _), counts = _apply_recording(self.PaliGemma.img, image, train=False)
            vision_acc.append((counts, image.shape[0] * tokens.shape[1]))
            return tokens

        _probe_model.ProBEPi0._embed_image = _recording_embed_image
        try:

            def _run_towers(m, prefix_tokens, prefix_mask, prefix_ar, obs, noise):
                token_weight[0] = prefix_mask.astype(jnp.float32)
                (_, kv_cache), llm_counts = _apply_recording(
                    m.PaliGemma.llm,
                    [prefix_tokens, None],
                    mask=_pi0.make_attn_mask(prefix_mask, prefix_ar),
                    positions=jnp.cumsum(prefix_mask, axis=1) - 1,
                    want="mlp",
                )
                token_weight[0] = None

                batch_size = noise.shape[0]
                tau = jnp.ones((batch_size,), dtype=jnp.float32)  # tau = 1 (first denoising step)
                suffix_tokens, suffix_mask, suffix_ar, adarms_cond = m.embed_suffix(obs, noise, tau)
                prefix_part = jnp.broadcast_to(
                    prefix_mask[:, None, :], (batch_size, suffix_tokens.shape[1], prefix_mask.shape[1])
                )
                full_mask = jnp.concatenate([prefix_part, _pi0.make_attn_mask(suffix_mask, suffix_ar)], axis=-1)
                positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
                _, expert_counts = _apply_recording(
                    m.PaliGemma.llm,
                    [None, suffix_tokens],
                    mask=full_mask,
                    positions=positions,
                    kv_cache=kv_cache,
                    adarms_cond=[None, adarms_cond],
                    want="mlp_1",
                )

                vision_counts = sum(v for v, _ in vision_acc)
                vision_tokens = sum(c for _, c in vision_acc)
                vision_acc.clear()
                return {
                    "vision": (vision_counts, jnp.asarray(vision_tokens, dtype=jnp.float32)),
                    "llm": (llm_counts, jnp.sum(prefix_mask).astype(jnp.float32)),
                    "expert": (expert_counts, jnp.asarray(batch_size * suffix_tokens.shape[1], dtype=jnp.float32)),
                }

            @jax.jit
            def run_policy(st, obs, noise):
                m = nnx.merge(graphdef, st)
                obs = _model.preprocess_observation(None, obs, train=False)
                p, pm, par = m.embed_prefix(obs)
                return _run_towers(m, p, pm, par, obs, noise)

            @jax.jit
            def run_idm(st, obs_t, obs_tp, noise):
                m = nnx.merge(graphdef, st)
                p, pm, par = m.embed_idm_prefix(obs_t, obs_tp, image_keys=view_keys, train=False)
                obs_t = _model.preprocess_observation(None, obs_t, train=False, image_keys=view_keys)
                return _run_towers(m, p, pm, par, obs_t, noise)

            rng = np.random.default_rng(seed)

            def _accumulate(batches, is_idm: bool) -> dict[str, np.ndarray]:
                sums: dict[str, np.ndarray] = {}
                totals: dict[str, float] = {}
                for batch in batches:
                    if is_idm:
                        obs_t, obs_tp, _ = batch
                        bs = obs_t.state.shape[0]
                        noise = jnp.asarray(
                            rng.standard_normal((bs, model.action_horizon, model.action_dim)).astype(np.float32)
                        )
                        out = run_idm(state, obs_t, obs_tp, noise)
                    else:
                        obs, _ = batch
                        bs = obs.state.shape[0]
                        noise = jnp.asarray(
                            rng.standard_normal((bs, model.action_horizon, model.action_dim)).astype(np.float32)
                        )
                        out = run_policy(state, obs, noise)
                    for tower, (cnt, n_tok) in out.items():
                        cnt_np = np.asarray(jax.device_get(cnt), dtype=np.float64)
                        n_np = float(jax.device_get(n_tok))
                        sums[tower] = cnt_np if tower not in sums else sums[tower] + cnt_np
                        totals[tower] = totals.get(tower, 0.0) + n_np
                return {tower: sums[tower] / totals[tower] for tower in sums}

            p_policy = _accumulate(demo_batches, is_idm=False)
            p_idm = _accumulate(probe_batches, is_idm=True)
        finally:
            _probe_model.ProBEPi0._embed_image = orig_embed_image

    return compute_sharing_ratios(
        p_policy,
        p_idm,
        active_threshold=active_threshold,
        ratio_threshold=ratio_threshold,
    )


def save_sharing_ratios(path: str | pathlib.Path, data: dict[str, Any]) -> None:
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(out)


def load_sharing_ratios(path: str | pathlib.Path) -> dict[str, Any]:
    return json.loads(pathlib.Path(path).read_text())
