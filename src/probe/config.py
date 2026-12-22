"""Default configurations for ProBE on LIBERO with pi0.5."""

from __future__ import annotations

import dataclasses
from typing import Literal

from openpi.models import pi0_config

DEFAULT_PI05_LIBERO_CHECKPOINT = "gs://openpi-assets/checkpoints/pi05_libero"
DEFAULT_LIBERO_DEMO_REPO = "physical-intelligence/libero"

# lambda = 5e-3 for viewpoint shifts, 5e-2 for action-frame rotations.
TARGET_LAMBDA_BY_PRESET: dict[str, float] = {
    "view": 5e-3,
    "afr": 5e-2,
}


def make_pi05_libero_model_config() -> pi0_config.Pi0Config:
    """Return the exact upstream pi0.5-LIBERO model config."""
    return pi0_config.Pi0Config(
        pi05=True,
        action_dim=32,
        action_horizon=10,
        max_token_len=200,
        discrete_state_input=True,
    )


@dataclasses.dataclass(frozen=True)
class SourcePrepConfig:
    """Stage 1: Source preparation.

    Jointly trains pi_src on source demonstrations (L_policy) and source probing
    segments (L_IDM) with equal weight (beta = 1.0). All parameters are updated.
    """

    exp_name: str = "probe_libero_source_prep"
    init_checkpoint: str = DEFAULT_PI05_LIBERO_CHECKPOINT
    demo_repo_id: str = DEFAULT_LIBERO_DEMO_REPO
    probe_repo_id: str = ""
    probe_root: str | None = None
    demo_root: str | None = None
    norm_stats_dir: str | None = None
    checkpoint_dir: str = "./checkpoints/source_prep"

    # Hyperparameters
    horizon: int = 10
    batch_size: int = 32  # 32 demo + 32 probe per update
    num_train_steps: int = 10_000
    learning_rate: float = 1e-5
    warmup_steps: int = 100
    idm_loss_weight: float = 1.0  # beta
    idm_view_keys: tuple[str, ...] = ("base_0_rgb",)
    idm_excluded_dims: tuple[int, ...] = (6,)  # exclude gripper
    idm_horizon_mean: bool = True  # False -> per-step IDM target
    max_probe_frames: int | None = None  # cap on the number of probing frames

    # Optimizer (openpi AdamW defaults)
    b1: float = 0.9
    b2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 1e-10
    clip_gradient_norm: float = 1.0

    # Runtime
    seed: int = 42
    fsdp_devices: int = 1
    param_dtype: Literal["float32", "bfloat16"] = "float32"
    num_workers: int = 4
    log_interval: int = 100
    save_interval: int = 2_000
    wandb_enabled: bool = False
    wandb_project: str = "probe-vla"


@dataclasses.dataclass(frozen=True)
class MeasureSharingConfig:
    """Stage 2: Layer-wise neuron sharing ratio measurement.

    Runs forward passes on pi_prep at tau = 1 over 4,096 source demos and 4,096
    source probing segments without backward passes.
    """

    prep_checkpoint: str = ""
    demo_repo_id: str = DEFAULT_LIBERO_DEMO_REPO
    probe_repo_id: str = ""
    demo_root: str | None = None
    probe_root: str | None = None
    norm_stats_dir: str | None = None
    output_path: str = "./outputs/sharing_ratios.json"

    # Hyperparameters
    horizon: int = 10
    num_samples: int = 4_096  # 4,096 demos + 4,096 probing segments
    batch_size: int = 32
    active_threshold: float = 0.01  # max_r p_{l,i}^r >= 0.01
    ratio_threshold: float = 2.0  # max_r p < 2 * min_r p
    idm_view_keys: tuple[str, ...] = ("base_0_rgb",)
    seed: int = 1701
    num_workers: int = 4


@dataclasses.dataclass(frozen=True)
class TargetAdaptConfig:
    """Stage 3: Task-preserving target adaptation.

    Adapts pi_prep on target probing data using IDM loss + sharing-guided
    quadratic anchor regularization with the LLM frozen.
    """

    exp_name: str = "probe_libero_target_adapt"
    prep_checkpoint: str = ""
    sharing_ratios_path: str = ""
    probe_repo_id: str = ""
    probe_root: str | None = None
    norm_stats_dir: str | None = None
    checkpoint_dir: str = "./checkpoints/target_adapt"

    # Shift preset sets default lambda: "view" -> 5e-3, "afr" -> 5e-2
    preset: Literal["view", "afr"] = "view"
    reg_lambda: float | None = None  # None -> use preset default
    reg_k: float = 10.0  # exponent k of the sharing-guided layer weight
    reg_mode: Literal["sharing", "uniform", "inverted", "none"] = "sharing"  # layer-wise regularization distribution
    freeze_llm: bool = True  # False -> also train the LLM

    # Hyperparameters
    horizon: int = 10
    batch_size: int = 32
    num_train_steps: int = 10_000
    learning_rate: float = 5e-5
    warmup_steps: int = 500
    idm_view_keys: tuple[str, ...] = ("base_0_rgb",)
    idm_excluded_dims: tuple[int, ...] = (6,)
    idm_horizon_mean: bool = True
    max_probe_frames: int | None = None  # cap on the number of probing frames

    # Optimizer (openpi AdamW defaults)
    b1: float = 0.9
    b2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 1e-10
    clip_gradient_norm: float = 1.0

    # Runtime
    seed: int = 42
    fsdp_devices: int = 1
    param_dtype: Literal["float32", "bfloat16"] = "float32"
    num_workers: int = 4
    log_interval: int = 100
    save_interval: int = 2_000
    wandb_enabled: bool = False
    wandb_project: str = "probe-vla"

    @property
    def resolved_lambda(self) -> float:
        if self.reg_lambda is not None:
            return self.reg_lambda
        return TARGET_LAMBDA_BY_PRESET[self.preset]
