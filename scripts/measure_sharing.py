"""Stage 2: Measure Layer-Wise Neuron Sharing Ratios s_l.

Runs forward-only passes on pi_prep at tau = 1 over 4,096 source demos and 4,096
source probing segments, then writes per-layer sharing ratios s_l to JSON.

Example:
    uv run scripts/measure_sharing.py \\
        --prep-checkpoint ./checkpoints/source_prep/10000 \\
        --probe-repo-id <your_source_probe_repo> \\
        --output-path ./outputs/sharing_ratios.json
"""

from __future__ import annotations

import logging
import math

import jax.numpy as jnp
import tyro

from probe import config as _config
from probe import data as _data
from probe import model as _model
from probe import sharing as _sharing
from probe import train_utils as _tu

logger = logging.getLogger("probe")


def main(cfg: _config.MeasureSharingConfig) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
    if not cfg.prep_checkpoint:
        raise ValueError("--prep-checkpoint is required.")
    if not cfg.probe_repo_id:
        raise ValueError("--probe-repo-id is required.")

    num_batches = math.ceil(cfg.num_samples / cfg.batch_size)
    model_cfg = _config.make_pi05_libero_model_config()
    ckpt_dir = _tu.resolve_checkpoint_dir(cfg.prep_checkpoint)
    norm_stats = _data.load_norm_stats(ckpt_dir, cfg.norm_stats_dir)
    params = _tu.load_params_from_checkpoint(ckpt_dir, dtype=jnp.bfloat16)

    model = _model.create_probe_model(
        model_cfg,
        params=params,
        idm_view_keys=cfg.idm_view_keys,
    )
    model.eval()

    logger.info("Loading %d demo batches and %d probe batches (batch_size=%d)...", num_batches, num_batches, cfg.batch_size)
    demo_batches = _data.create_demo_loader(
        cfg.demo_repo_id,
        model_cfg,
        norm_stats,
        batch_size=cfg.batch_size,
        root=cfg.demo_root,
        shuffle=True,
        seed=cfg.seed,
        num_workers=cfg.num_workers,
        num_batches=num_batches,
    )
    probe_batches = _data.create_probing_loader(
        cfg.probe_repo_id,
        model_cfg,
        norm_stats,
        horizon=cfg.horizon,
        batch_size=cfg.batch_size,
        root=cfg.probe_root,
        shuffle=True,
        seed=cfg.seed + 1,
        num_workers=cfg.num_workers,
        num_batches=num_batches,
    )

    ratios = _sharing.measure_sharing_ratios(
        model,
        demo_batches,
        probe_batches,
        active_threshold=cfg.active_threshold,
        ratio_threshold=cfg.ratio_threshold,
        seed=cfg.seed,
    )
    ratios["prep_checkpoint"] = str(ckpt_dir)
    ratios["num_samples_per_path"] = num_batches * cfg.batch_size
    _sharing.save_sharing_ratios(cfg.output_path, ratios)

    for tower in ("vision", "expert", "llm"):
        vals = " ".join(f"{s:.2f}" for s in ratios[tower]["sharing_ratios"])
        logger.info("%s sharing ratios s_l: %s", tower, vals)
    logger.info("Saved sharing ratios to %s", cfg.output_path)


if __name__ == "__main__":
    main(tyro.cli(_config.MeasureSharingConfig))
