"""ProBE wrapper on top of upstream openpi Pi0 (zero edits to third_party/openpi).

Provides:
1. Shared-decoder IDM prefix embedding and horizon-mean flow-matching loss.
2. Optional eval-time separate wrist vision encoder, encoding wrist images with
   pi_prep's vision encoder without modifying training parameter pytrees or checkpoints.
"""

from __future__ import annotations

from collections.abc import Sequence

import einops
import flax.nnx as nnx
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
from openpi.models import pi0 as _pi0
from openpi.models import pi0_config
from openpi.shared import array_typing as at

from probe import idm as _idm

WRIST_CAMERA_KEYS = ("left_wrist_0_rgb", "right_wrist_0_rgb")


class ProBEPi0(_pi0.Pi0):
    """pi0.5 policy extended with ProBE's shared-decoder IDM loss and eval wrist-encoder split.

    During Stage 1 (source preparation) and Stage 3 (target adaptation), `separate_wrist_encoder`
    is False, so the parameter pytree is 100% identical to upstream `openpi.models.pi0.Pi0` and
    directly loads/saves standard `pi05_libero` orbax checkpoints.
    """

    def __init__(
        self,
        config: pi0_config.Pi0Config,
        rngs: nnx.Rngs,
        *,
        idm_view_keys: Sequence[str] = ("base_0_rgb",),
        idm_excluded_dims: tuple[int, ...] = (6,),
        idm_horizon_mean: bool = True,
        separate_wrist_encoder: bool = False,
    ):
        super().__init__(config, rngs)
        self.idm_view_keys = tuple(idm_view_keys)
        self.idm_excluded_dims = tuple(idm_excluded_dims)
        self.idm_horizon_mean = bool(idm_horizon_mean)
        self.separate_wrist_encoder = bool(separate_wrist_encoder)
        if self.separate_wrist_encoder:
            self.wrist_img = nnx.clone(self.PaliGemma.img)

    def _embed_image(self, image: at.Float[at.Array, "b h w c"], name: str) -> at.Float[at.Array, "b s emb"]:
        encoder = (
            self.wrist_img
            if self.separate_wrist_encoder and name in WRIST_CAMERA_KEYS
            else self.PaliGemma.img
        )
        tokens, _ = encoder(image, train=False)
        return tokens

    @override
    @at.typecheck
    def embed_prefix(
        self, obs: _model.Observation
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Bool[at.Array, " s"]]:
        input_mask = []
        ar_mask = []
        tokens = []
        for name in obs.images:
            image_tokens = self._embed_image(obs.images[name], name)
            tokens.append(image_tokens)
            input_mask.append(einops.repeat(obs.image_masks[name], "b -> b s", s=image_tokens.shape[1]))
            ar_mask += [False] * image_tokens.shape[1]

        if obs.tokenized_prompt is not None:
            tokenized_inputs = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
            tokens.append(tokenized_inputs)
            input_mask.append(obs.tokenized_prompt_mask)
            ar_mask += [False] * tokenized_inputs.shape[1]

        return jnp.concatenate(tokens, axis=1), jnp.concatenate(input_mask, axis=1), jnp.array(ar_mask)

    @at.typecheck
    def embed_idm_prefix(
        self,
        observation_t: _model.Observation,
        observation_tp: _model.Observation,
        *,
        image_keys: Sequence[str] | None = None,
        rng: at.KeyArrayLike | None = None,
        train: bool = False,
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Bool[at.Array, " s"]]:
        """Concatenate visual tokens of o_t and o_{t+H} followed by the fixed IDM prompt tokens."""
        keys = tuple(image_keys or self.idm_view_keys)
        if train and rng is None:
            raise ValueError("An RNG key is required for training-time IDM preprocessing.")
        rng_t, rng_tp = (None, None) if rng is None else jax.random.split(rng)

        obs_t = _model.preprocess_observation(rng_t, observation_t, train=train, image_keys=keys)
        obs_tp = _model.preprocess_observation(rng_tp, observation_tp, train=train, image_keys=keys)
        if obs_t.tokenized_prompt is None or obs_t.tokenized_prompt_mask is None:
            raise ValueError("IDM prefix requires tokenized_prompt and tokenized_prompt_mask.")

        tokens, input_mask, ar_mask = [], [], []
        for obs in (obs_t, obs_tp):
            for name in keys:
                image_tokens = self._embed_image(obs.images[name], name)
                tokens.append(image_tokens)
                input_mask.append(einops.repeat(obs.image_masks[name], "b -> b s", s=image_tokens.shape[1]))
                ar_mask += [False] * image_tokens.shape[1]

        prompt_tokens = self.PaliGemma.llm(obs_t.tokenized_prompt, method="embed")
        tokens.append(prompt_tokens)
        input_mask.append(obs_t.tokenized_prompt_mask)
        ar_mask += [False] * prompt_tokens.shape[1]

        return jnp.concatenate(tokens, axis=1), jnp.concatenate(input_mask, axis=1), jnp.array(ar_mask)

    @at.typecheck
    def compute_idm_loss(
        self,
        rng: at.KeyArrayLike,
        observation_t: _model.Observation,
        observation_tp: _model.Observation,
        target_actions: _model.Actions,
        *,
        train: bool = False,
    ) -> at.Float[at.Array, "b ..."]:
        """Shared-decoder flow-matching IDM loss.

        When `self.idm_horizon_mean` is True (default), averages the velocity residual
        across the H steps before squaring -> shape [B, 1]. Otherwise computes per-step
        squared error -> shape [B, H].
        """
        prefix_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_idm_prefix(
            observation_t, observation_tp, rng=prefix_rng, train=train
        )

        batch_shape = target_actions.shape[:-2]
        noise = jax.random.normal(noise_rng, target_actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        time_expanded = time[..., None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * target_actions
        u_t = noise - target_actions

        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation_t, x_t, time)
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask = _pi0.make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1

        (_, suffix_out), _ = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens],
            mask=attn_mask,
            positions=positions,
            adarms_cond=[None, adarms_cond],
        )
        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])
        residual = _idm.select_loss_dimensions(v_t - u_t, self.idm_excluded_dims)
        if self.idm_horizon_mean:
            residual = jnp.mean(residual, axis=-2, keepdims=True)
        return jnp.mean(jnp.square(residual), axis=-1)


def create_probe_model(
    config: pi0_config.Pi0Config,
    *,
    rng: jax.Array | None = None,
    params: at.Params | None = None,
    wrist_img_params: at.Params | None = None,
    idm_view_keys: Sequence[str] = ("base_0_rgb",),
    idm_excluded_dims: tuple[int, ...] = (6,),
    idm_horizon_mean: bool = True,
) -> ProBEPi0:
    """Instantiate a ProBEPi0 model, optionally loading params and an eval wrist encoder."""
    separate_wrist = wrist_img_params is not None
    if params is None:
        return ProBEPi0(
            config,
            rngs=nnx.Rngs(rng if rng is not None else jax.random.key(0)),
            idm_view_keys=idm_view_keys,
            idm_excluded_dims=idm_excluded_dims,
            idm_horizon_mean=idm_horizon_mean,
            separate_wrist_encoder=separate_wrist,
        )

    def _init():
        return ProBEPi0(
            config,
            rngs=nnx.Rngs(0),
            idm_view_keys=idm_view_keys,
            idm_excluded_dims=idm_excluded_dims,
            idm_horizon_mean=idm_horizon_mean,
            separate_wrist_encoder=separate_wrist,
        )

    model = nnx.eval_shape(_init)
    graphdef, state = nnx.split(model)
    merged = dict(params)
    if separate_wrist:
        merged["wrist_img"] = wrist_img_params
    state.replace_by_pure_dict(merged)
    return nnx.merge(graphdef, state)
