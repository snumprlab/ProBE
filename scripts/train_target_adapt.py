"""Stage 3: Task-Preserving Target Adaptation.

Adapts pi_prep on target probing data using IDM loss + sharing-guided quadratic
anchor regularization toward pi_prep, with the LLM frozen.

Defaults:
  - Viewpoint shifts (--preset view): lambda = 5e-3, k = 10
  - Action-frame rotations (--preset afr): lambda = 5e-2, k = 10
  - lr = 5e-5 (constant after 500 warmup steps), batch_size = 32, 10,000 updates.

Example:
    uv run scripts/train_target_adapt.py \\
        --preset view \\
        --prep-checkpoint ./checkpoints/source_prep/10000 \\
        --sharing-ratios-path ./outputs/sharing_ratios.json \\
        --probe-repo-id <your_target_probe_repo> \\
        --checkpoint-dir ./checkpoints/target_view_large
"""

from __future__ import annotations

import functools
import logging
import pathlib
import time

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import optax
import tqdm
import tyro

from openpi.training import sharding as _sharding

from probe import anchor as _anchor
from probe import config as _config
from probe import data as _data
from probe import model as _model
from probe import sharing as _sharing
from probe import train_utils as _tu

logger = logging.getLogger("probe")


def main(cfg: _config.TargetAdaptConfig) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
    if not cfg.prep_checkpoint:
        raise ValueError("--prep-checkpoint is required.")
    if not cfg.probe_repo_id:
        raise ValueError("--probe-repo-id is required.")

    sharing_data = None
    if cfg.reg_mode in ("sharing", "inverted"):
        if not cfg.sharing_ratios_path:
            raise ValueError(f"--sharing-ratios-path is required for reg_mode={cfg.reg_mode!r}.")
        sharing_data = _sharing.load_sharing_ratios(cfg.sharing_ratios_path)

    reg_lambda = cfg.resolved_lambda
    logger.info(
        "Target adaptation: preset=%s reg_mode=%s lambda=%g k=%g freeze_llm=%s lr=%g steps=%d",
        cfg.preset,
        cfg.reg_mode,
        reg_lambda,
        cfg.reg_k,
        cfg.freeze_llm,
        cfg.learning_rate,
        cfg.num_train_steps,
    )

    mesh, data_sharding = _tu.make_mesh_and_data_sharding(cfg.fsdp_devices)
    model_cfg = _config.make_pi05_libero_model_config()

    ckpt_dir = _tu.resolve_checkpoint_dir(cfg.prep_checkpoint)
    norm_stats = _data.load_norm_stats(ckpt_dir, cfg.norm_stats_dir)
    param_dtype = jnp.bfloat16 if cfg.param_dtype == "bfloat16" else jnp.float32
    init_params = _tu.load_params_from_checkpoint(ckpt_dir, dtype=param_dtype)

    model = _model.create_probe_model(
        model_cfg,
        params=init_params,
        idm_view_keys=cfg.idm_view_keys,
        idm_excluded_dims=cfg.idm_excluded_dims,
        idm_horizon_mean=cfg.idm_horizon_mean,
    )

    if cfg.freeze_llm:
        freeze_filter = _anchor.make_llm_freeze_filter()
        trainable_filter = nnx.All(nnx.Param, nnx.Not(freeze_filter))
    else:
        trainable_filter = nnx.Param

    graphdef, trainable_params, frozen_params = nnx.split(model, trainable_filter, ...)
    # Keep frozen base-LLM weights in bfloat16 to save memory without affecting trainable precision.
    frozen_params = jax.tree.map(lambda x: x.astype(jnp.bfloat16) if hasattr(x, "astype") else x, frozen_params)

    base_tx = _tu.create_adamw_optimizer(
        peak_lr=cfg.learning_rate,
        warmup_steps=cfg.warmup_steps,
        b1=cfg.b1,
        b2=cfg.b2,
        eps=cfg.eps,
        weight_decay=cfg.weight_decay,
        clip_gradient_norm=cfg.clip_gradient_norm,
    )
    tx = _anchor.wrap_with_sharing_anchor(
        base_tx,
        sharing_data=sharing_data,
        reg_lambda=reg_lambda,
        reg_k=cfg.reg_k,
        reg_mode=cfg.reg_mode,
        allow_llm_layers=not cfg.freeze_llm,
    )
    opt_state = tx.init(trainable_params)

    trainable_params = _tu.shard_state(trainable_params, mesh)
    frozen_params = _tu.shard_state(frozen_params, mesh)
    opt_state = _tu.shard_state(opt_state, mesh)

    probe_iter = _data.create_probing_loader(
        cfg.probe_repo_id,
        model_cfg,
        norm_stats,
        horizon=cfg.horizon,
        horizon_mean=cfg.idm_horizon_mean,
        max_frames=cfg.max_probe_frames,
        batch_size=cfg.batch_size,
        root=cfg.probe_root,
        seed=cfg.seed,
        num_workers=cfg.num_workers,
        sharding=data_sharding,
    )

    @functools.partial(jax.jit, donate_argnums=(0, 2))
    def train_step(train_p, frozen_p, opt_st, step_rng, obs_t, obs_tp, actions):
        def loss_fn(cur_train_p):
            m = nnx.merge(graphdef, cur_train_p, frozen_p)
            m.train()
            return jnp.mean(m.compute_idm_loss(step_rng, obs_t, obs_tp, actions, train=True))

        idm_loss, grads = jax.value_and_grad(loss_fn)(train_p)
        updates, new_opt_st = tx.update(grads, opt_st, train_p)
        new_train_p = optax.apply_updates(train_p, updates)
        metrics = {
            "idm_loss": idm_loss,
            "anchor_penalty": new_opt_st.penalty_loss,
            "total_loss": idm_loss + new_opt_st.penalty_loss,
            "grad_norm": new_opt_st.grad_norm,
        }
        return new_train_p, new_opt_st, metrics

    if cfg.wandb_enabled:
        import wandb

        wandb.init(project=cfg.wandb_project, name=cfg.exp_name, config=vars(cfg))

    out_dir = pathlib.Path(cfg.checkpoint_dir)
    rng = jax.random.key(cfg.seed)
    t0 = time.monotonic()

    with _sharding.set_mesh(mesh):
        pbar = tqdm.trange(1, cfg.num_train_steps + 1, desc=f"Stage 3: Target Adapt ({cfg.preset})")
        for step in pbar:
            obs_t, obs_tp, actions = next(probe_iter)
            rng, step_rng = jax.random.split(rng)

            trainable_params, opt_state, metrics = train_step(
                trainable_params, frozen_params, opt_state, step_rng, obs_t, obs_tp, actions
            )

            if step % cfg.log_interval == 0 or step == 1:
                m = {k: float(jax.device_get(v)) for k, v in metrics.items()}
                elapsed = time.monotonic() - t0
                pbar.set_postfix(idm=f"{m['idm_loss']:.4f}", pen=f"{m['anchor_penalty']:.4f}")
                logger.info(
                    "step=%d/%d idm=%.4f penalty=%.4f total=%.4f grad=%.3f (%.1fs)",
                    step,
                    cfg.num_train_steps,
                    m["idm_loss"],
                    m["anchor_penalty"],
                    m["total_loss"],
                    m["grad_norm"],
                    elapsed,
                )
                if cfg.wandb_enabled:
                    wandb.log(m, step=step)

            if step % cfg.save_interval == 0 or step == cfg.num_train_steps:
                full_model = nnx.merge(
                    graphdef, jax.device_get(trainable_params), jax.device_get(frozen_params)
                )
                _, full_params = nnx.split(full_model)
                _tu.save_checkpoint(out_dir, step, full_params, norm_stats)

    logger.info("Target adaptation complete. Final checkpoint: %s/%d", out_dir, cfg.num_train_steps)


if __name__ == "__main__":
    main(tyro.cli(_config.TargetAdaptConfig))
