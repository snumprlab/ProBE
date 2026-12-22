"""Shared JAX / FSDP / optimizer / orbax checkpoint utilities for ProBE training."""

from __future__ import annotations

import logging
import pathlib
import shutil
from typing import Any

import flax.nnx as nnx
import huggingface_hub
import jax
import jax.numpy as jnp
import optax
import orbax.checkpoint as ocp

from openpi.models import model as _model
from openpi.shared import download as _download
from openpi.shared import normalize as _normalize
from openpi.training import sharding as _sharding

logger = logging.getLogger("probe")


def create_warmup_constant_schedule(peak_lr: float, warmup_steps: int) -> optax.Schedule:
    """Linear warmup followed by a constant learning rate."""
    if warmup_steps <= 0:
        return optax.constant_schedule(peak_lr)
    return optax.join_schedules(
        schedules=[
            optax.linear_schedule(
                init_value=peak_lr / (warmup_steps + 1),
                end_value=peak_lr,
                transition_steps=warmup_steps,
            ),
            optax.constant_schedule(peak_lr),
        ],
        boundaries=[warmup_steps],
    )


def create_adamw_optimizer(
    *,
    peak_lr: float,
    warmup_steps: int,
    b1: float = 0.9,
    b2: float = 0.95,
    eps: float = 1e-8,
    weight_decay: float = 1e-10,
    clip_gradient_norm: float = 1.0,
    mu_dtype: jnp.dtype | None = None,
) -> optax.GradientTransformation:
    """Standard openpi AdamW optimizer with warmup-to-constant schedule."""
    lr = create_warmup_constant_schedule(peak_lr, warmup_steps)
    return optax.chain(
        optax.clip_by_global_norm(clip_gradient_norm),
        optax.adamw(learning_rate=lr, b1=b1, b2=b2, eps=eps, weight_decay=weight_decay, mu_dtype=mu_dtype),
    )


def resolve_checkpoint_dir(checkpoint_path: str) -> pathlib.Path:
    """Resolve a local, gs://, or hf://owner/repo[/checkpoint_dir] checkpoint."""
    if checkpoint_path.startswith("hf://"):
        parts = checkpoint_path.removeprefix("hf://").rstrip("/").split("/")
        if len(parts) < 2 or any(part in ("", ".", "..") for part in parts):
            raise ValueError("Hugging Face checkpoints must use hf://owner/repo[/checkpoint_dir].")

        repo_id = "/".join(parts[:2])
        subdir = "/".join(parts[2:])
        prefix = f"{subdir}/" if subdir else ""
        snapshot = huggingface_hub.snapshot_download(
            repo_id=repo_id,
            allow_patterns=[f"{prefix}params/*", f"{prefix}assets/*", "LICENSE*", "NOTICE"],
        )
        checkpoint_dir = pathlib.Path(snapshot) / subdir
        if not (checkpoint_dir / "params").is_dir():
            raise FileNotFoundError(f"Missing params/ in Hugging Face checkpoint {checkpoint_path}.")
        return checkpoint_dir

    return pathlib.Path(_download.maybe_download(checkpoint_path))


def load_params_from_checkpoint(checkpoint_dir: pathlib.Path, *, dtype: jnp.dtype | None = None) -> dict[str, Any]:
    """Restore an orbax params checkpoint in standard openpi format."""
    params_dir = checkpoint_dir / "params" if (checkpoint_dir / "params").exists() else checkpoint_dir
    return _model.restore_params(params_dir, dtype=dtype)


def save_checkpoint(
    checkpoint_dir: pathlib.Path,
    step: int,
    params: nnx.State,
    norm_stats: dict[str, _normalize.NormStats],
) -> pathlib.Path:
    """Save params and LIBERO norm_stats in standard openpi checkpoint layout."""
    step_dir = checkpoint_dir / str(step)
    params_dir = step_dir / "params"
    step_dir.mkdir(parents=True, exist_ok=True)
    if params_dir.exists():
        shutil.rmtree(params_dir)

    with ocp.PyTreeCheckpointer() as ckptr:
        ckptr.save(params_dir.resolve(), {"params": params.to_pure_dict()})

    _normalize.save(step_dir / "assets" / "physical-intelligence" / "libero", norm_stats)
    logger.info("Saved checkpoint to %s", step_dir)
    return step_dir


def make_mesh_and_data_sharding(fsdp_devices: int) -> tuple[jax.sharding.Mesh, jax.sharding.NamedSharding]:
    mesh = _sharding.make_mesh(fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(_sharding.DATA_AXIS))
    return mesh, data_sharding


def shard_state(state: Any, mesh: jax.sharding.Mesh) -> Any:
    sharding_tree = _sharding.fsdp_sharding(jax.eval_shape(lambda: state), mesh, log=False)
    return jax.device_put(state, sharding_tree)
