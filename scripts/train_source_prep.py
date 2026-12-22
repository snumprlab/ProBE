"""Stage 1: Source Preparation.

Jointly fine-tunes pi_src (pi0.5-LIBERO) on source expert demonstrations (L_policy)
and source probing segments (L_IDM) with equal weight (beta = 1.0) for 10,000 updates.

Example:
    uv run scripts/train_source_prep.py \\
        --probe-repo-id <your_source_probe_repo> \\
        --checkpoint-dir ./checkpoints/source_prep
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

from probe import config as _config
from probe import data as _data
from probe import model as _model
from probe import train_utils as _tu

logger = logging.getLogger("probe")


def main(cfg: _config.SourcePrepConfig) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
    if not cfg.probe_repo_id:
        raise ValueError("--probe-repo-id is required for source preparation.")

    mesh, data_sharding = _tu.make_mesh_and_data_sharding(cfg.fsdp_devices)
    model_cfg = _config.make_pi05_libero_model_config()

    ckpt_dir = _tu.resolve_checkpoint_dir(cfg.init_checkpoint)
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
    graphdef, params = nnx.split(model)

    tx = _tu.create_adamw_optimizer(
        peak_lr=cfg.learning_rate,
        warmup_steps=cfg.warmup_steps,
        b1=cfg.b1,
        b2=cfg.b2,
        eps=cfg.eps,
        weight_decay=cfg.weight_decay,
        clip_gradient_norm=cfg.clip_gradient_norm,
        mu_dtype=param_dtype if cfg.param_dtype == "bfloat16" else None,
    )
    opt_state = tx.init(params)

    params = _tu.shard_state(params, mesh)
    opt_state = _tu.shard_state(opt_state, mesh)

    demo_iter = _data.create_demo_loader(
        cfg.demo_repo_id,
        model_cfg,
        norm_stats,
        batch_size=cfg.batch_size,
        root=cfg.demo_root,
        seed=cfg.seed,
        num_workers=cfg.num_workers,
        sharding=data_sharding,
    )
    probe_iter = _data.create_probing_loader(
        cfg.probe_repo_id,
        model_cfg,
        norm_stats,
        horizon=cfg.horizon,
        horizon_mean=cfg.idm_horizon_mean,
        max_frames=cfg.max_probe_frames,
        batch_size=cfg.batch_size,
        root=cfg.probe_root,
        seed=cfg.seed + 1,
        num_workers=cfg.num_workers,
        sharding=data_sharding,
    )

    beta = jnp.asarray(cfg.idm_loss_weight, dtype=jnp.float32)

    @functools.partial(jax.jit, donate_argnums=(0, 1))
    def train_step(p, opt_st, step_rng, demo_obs, demo_actions, probe_obs_t, probe_obs_tp, probe_actions):
        policy_rng, idm_rng = jax.random.split(step_rng)

        # Compute policy and IDM gradients sequentially so peak activation memory is halved.
        def policy_loss_fn(cur_params):
            m = nnx.merge(graphdef, cur_params)
            m.train()
            return jnp.mean(m.compute_loss(policy_rng, demo_obs, demo_actions, train=True))

        def idm_loss_fn(cur_params):
            m = nnx.merge(graphdef, cur_params)
            m.train()
            return jnp.mean(m.compute_idm_loss(idm_rng, probe_obs_t, probe_obs_tp, probe_actions, train=True))

        l_policy, g_policy = jax.value_and_grad(policy_loss_fn)(p)
        l_idm, g_idm = jax.value_and_grad(idm_loss_fn)(p)
        total_loss = l_policy + beta * l_idm
        grads = jax.tree.map(lambda gp, gi: gp + beta.astype(gi.dtype) * gi, g_policy, g_idm)
        updates, new_opt_st = tx.update(grads, opt_st, p)
        new_p = optax.apply_updates(p, updates)
        metrics = {
            "loss": total_loss,
            "policy_loss": l_policy,
            "idm_loss": l_idm,
            "grad_norm": optax.global_norm(grads),
        }
        return new_p, new_opt_st, metrics

    if cfg.wandb_enabled:
        import wandb

        wandb.init(project=cfg.wandb_project, name=cfg.exp_name, config=vars(cfg))

    out_dir = pathlib.Path(cfg.checkpoint_dir)
    rng = jax.random.key(cfg.seed)
    t0 = time.monotonic()

    with _sharding.set_mesh(mesh):
        pbar = tqdm.trange(1, cfg.num_train_steps + 1, desc="Stage 1: Source Prep")
        for step in pbar:
            demo_obs, demo_actions = next(demo_iter)
            probe_obs_t, probe_obs_tp, probe_actions = next(probe_iter)
            rng, step_rng = jax.random.split(rng)

            params, opt_state, metrics = train_step(
                params, opt_state, step_rng, demo_obs, demo_actions, probe_obs_t, probe_obs_tp, probe_actions
            )

            if step % cfg.log_interval == 0 or step == 1:
                m = {k: float(jax.device_get(v)) for k, v in metrics.items()}
                elapsed = time.monotonic() - t0
                pbar.set_postfix(loss=f"{m['loss']:.4f}", pol=f"{m['policy_loss']:.4f}", idm=f"{m['idm_loss']:.4f}")
                logger.info(
                    "step=%d/%d loss=%.4f policy=%.4f idm=%.4f grad=%.3f (%.1fs)",
                    step,
                    cfg.num_train_steps,
                    m["loss"],
                    m["policy_loss"],
                    m["idm_loss"],
                    m["grad_norm"],
                    elapsed,
                )
                if cfg.wandb_enabled:
                    wandb.log(m, step=step)

            if step % cfg.save_interval == 0 or step == cfg.num_train_steps:
                _tu.save_checkpoint(out_dir, step, jax.device_get(params), norm_stats)

    logger.info("Source preparation complete. Final checkpoint: %s/%d", out_dir, cfg.num_train_steps)


if __name__ == "__main__":
    main(tyro.cli(_config.SourcePrepConfig))
