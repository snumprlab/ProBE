"""Serve a ProBE (or original / prepared pi0.5) policy over WebSocket for LIBERO evaluation.

Implements the simulation wrist-camera split at serving time:
pass `--wrist-checkpoint <pi_prep_ckpt>` alongside `--checkpoint <pi_tgt_ckpt>`
to encode the wrist camera with pi_prep's vision encoder without merging checkpoints on disk.

Example:
    uv run scripts/serve_policy.py \\
        --checkpoint hf://SNUMPR/ProBE-view-large/9999 \\
        --wrist-checkpoint hf://SNUMPR/ProBE-prepared \\
        --port 8000
"""

from __future__ import annotations

import dataclasses
import logging

import jax.numpy as jnp
import tyro

from openpi import transforms as _transforms
from openpi.models import tokenizer as _tokenizer
from openpi.policies import libero_policy
from openpi.policies import policy as _policy
from openpi.serving import websocket_policy_server

from probe import config as _config
from probe import data as _data
from probe import model as _model
from probe import train_utils as _tu

logger = logging.getLogger("probe")


@dataclasses.dataclass
class Args:
    # Local checkpoint directory, gs:// URI, or hf://owner/repo[/checkpoint_dir].
    checkpoint: str = _config.DEFAULT_PI05_LIBERO_CHECKPOINT
    # Optional pi_prep checkpoint (local, gs://, or hf://) for the wrist-camera vision encoder.
    wrist_checkpoint: str | None = None
    # Override the checkpoint's normalization assets.
    norm_stats_dir: str | None = None
    # Port for the WebSocket policy server.
    port: int = 8000
    # Host address for the WebSocket policy server.
    host: str = "0.0.0.0"


def create_serving_policy(args: Args) -> _policy.Policy:
    model_cfg = _config.make_pi05_libero_model_config()
    ckpt_dir = _tu.resolve_checkpoint_dir(args.checkpoint)
    norm_stats = _data.load_norm_stats(ckpt_dir, args.norm_stats_dir)
    params = _tu.load_params_from_checkpoint(ckpt_dir, dtype=jnp.bfloat16)

    wrist_img_params = None
    if args.wrist_checkpoint is not None:
        wrist_dir = _tu.resolve_checkpoint_dir(args.wrist_checkpoint)
        prep_params = _tu.load_params_from_checkpoint(wrist_dir, dtype=jnp.bfloat16)
        wrist_img_params = prep_params["PaliGemma"]["img"]
        logger.info("Loaded separate wrist vision encoder from %s.", wrist_dir)

    model = _model.create_probe_model(
        model_cfg,
        params=params,
        wrist_img_params=wrist_img_params,
    )
    model.eval()

    input_transforms = [
        _transforms.InjectDefaultPrompt(None),
        libero_policy.LiberoInputs(model_type=model_cfg.model_type),
        _transforms.Normalize(norm_stats, use_quantiles=True),
        _transforms.ResizeImages(224, 224),
        _transforms.TokenizePrompt(
            _tokenizer.PaligemmaTokenizer(model_cfg.max_token_len),
            discrete_state_input=model_cfg.discrete_state_input,
        ),
        _transforms.PadStatesAndActions(model_cfg.action_dim),
    ]
    output_transforms = [
        _transforms.Unnormalize(norm_stats, use_quantiles=True),
        libero_policy.LiberoOutputs(),
    ]
    return _policy.Policy(
        model,
        transforms=input_transforms,
        output_transforms=output_transforms,
        metadata={
            "checkpoint": str(ckpt_dir),
            "wrist_checkpoint": str(args.wrist_checkpoint) if args.wrist_checkpoint else None,
        },
    )


def main(args: Args) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
    policy = create_serving_policy(args)
    logger.info("Serving ProBE policy on ws://%s:%d", args.host, args.port)
    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host=args.host,
        port=args.port,
        metadata=policy.metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    main(tyro.cli(Args))
