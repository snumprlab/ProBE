"""Data loaders for LIBERO demonstrations (policy) and probing segments (IDM).

Reuses upstream openpi's LIBERO transforms, quantile normalization, and PaliGemma
tokenization while adding a clean H-step observation-pair dataset for ProBE IDM.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import dataclasses
import logging
import pathlib
from typing import SupportsIndex

import jax
import lerobot.common.datasets.lerobot_dataset as lerobot_dataset
import numpy as np
import torch

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.models import tokenizer as _tokenizer
from openpi.policies import libero_policy
from openpi.shared import normalize as _normalize
from openpi.training import data_loader as _openpi_data_loader

from probe import idm as _idm

logger = logging.getLogger("probe")


def _libero_repack_transform() -> _transforms.RepackTransform:
    return _transforms.RepackTransform(
        {
            "observation/image": "image",
            "observation/wrist_image": "wrist_image",
            "observation/state": "state",
            "actions": "actions",
            "prompt": "prompt",
        }
    )


def build_libero_transforms(
    model_config: pi0_config.Pi0Config,
    norm_stats: dict[str, _normalize.NormStats],
    *,
    is_idm: bool = False,
    horizon: int = 10,
    horizon_mean: bool = True,
) -> _transforms.CompositeTransform:
    """Build the exact LIBERO transform pipeline for either policy demos or IDM pairs."""
    steps: list[_transforms.DataTransformFn] = []
    if is_idm:
        steps.append(_idm.FormatIDMPrompt(horizon=horizon, horizon_mean=horizon_mean))
    steps.extend(
        [
            _libero_repack_transform(),
            libero_policy.LiberoInputs(model_type=model_config.model_type),
            _transforms.Normalize(norm_stats, use_quantiles=True),
            _transforms.ResizeImages(224, 224),
            _transforms.TokenizePrompt(
                _tokenizer.PaligemmaTokenizer(model_config.max_token_len),
                discrete_state_input=model_config.discrete_state_input,
            ),
            _transforms.PadStatesAndActions(model_config.action_dim),
        ]
    )
    return _transforms.CompositeTransform(steps)


def load_norm_stats(checkpoint_dir: pathlib.Path, norm_stats_dir: str | None = None) -> dict[str, _normalize.NormStats]:
    """Load quantile normalization stats from an explicit dir or the checkpoint's assets."""
    if norm_stats_dir is not None:
        return _normalize.load(pathlib.Path(norm_stats_dir))
    candidates = [
        checkpoint_dir / "assets" / "physical-intelligence" / "libero",
        checkpoint_dir / "assets" / "donghyun" / "libero",
        checkpoint_dir / "assets" / "libero",
        checkpoint_dir / "assets",
    ]
    for path in candidates:
        if (path / "norm_stats.json").exists():
            return _normalize.load(path)
    raise FileNotFoundError(
        f"Could not locate norm_stats.json under {checkpoint_dir}/assets. Pass --norm-stats-dir explicitly."
    )


def _episode_windows(
    dataset: lerobot_dataset.LeRobotDataset,
    horizon: int,
    max_frames: int | None = None,
) -> np.ndarray:
    """Return all valid start indices t such that t and t + H lie in the same episode."""
    if hasattr(dataset, "episode_data_index"):
        starts = np.asarray(dataset.episode_data_index["from"], dtype=np.int64)
        ends = np.asarray(dataset.episode_data_index["to"], dtype=np.int64)
    else:
        raise ValueError("Dataset must expose episode_data_index (LeRobotDataset).")

    # When max_frames is specified, distribute frames
    # uniformly across episodes while preserving episode boundaries.
    num_episodes = len(starts)
    per_episode_limit = None
    if max_frames is not None:
        if max_frames <= horizon:
            raise ValueError(f"max_frames={max_frames} must exceed horizon={horizon}.")
        per_episode_limit = max(horizon + 1, max_frames // max(1, num_episodes))

    windows: list[np.ndarray] = []
    total_frames = 0
    for ep_start, ep_end in zip(starts, ends, strict=True):
        ep_len = int(ep_end - ep_start)
        if per_episode_limit is not None:
            ep_len = min(ep_len, per_episode_limit)
            if max_frames is not None and total_frames + ep_len > max_frames:
                ep_len = max(0, max_frames - total_frames)
        if ep_len > horizon:
            windows.append(np.arange(ep_start, ep_start + ep_len - horizon, dtype=np.int64))
        total_frames += ep_len
        if max_frames is not None and total_frames >= max_frames:
            break

    if not windows:
        raise ValueError(f"No valid {horizon}-step windows found in dataset (max_frames={max_frames}).")
    return np.concatenate(windows, axis=0)


class ProbingPairDataset(torch.utils.data.Dataset):
    """Yields transformed (obs_t, obs_{t+H}, target_actions) tuples from a probing LeRobot dataset."""

    def __init__(
        self,
        dataset: lerobot_dataset.LeRobotDataset,
        transform: _transforms.DataTransformFn,
        *,
        horizon: int = 10,
        horizon_mean: bool = True,
        max_frames: int | None = None,
    ):
        self._dataset = dataset
        self._transform = transform
        self._horizon = horizon
        self._horizon_mean = horizon_mean
        self._windows = _episode_windows(dataset, horizon, max_frames=max_frames)
        # Cache all actions in RAM so __getitem__ only decodes the 2 endpoint images.
        self._actions = np.asarray(dataset.hf_dataset["actions"], dtype=np.float32)

    def __len__(self) -> int:
        return len(self._windows)

    def __getitem__(self, index: SupportsIndex) -> tuple[dict, dict, np.ndarray]:
        t = int(self._windows[index.__index__()])
        tp = t + self._horizon
        start = dict(self._dataset[t])
        end = dict(self._dataset[tp])

        action_window = self._actions[t:tp]
        if self._horizon_mean:
            target_actions = _idm.build_horizon_average_target(
                action_window, horizon=self._horizon, sum_action_dims=6, final_action_dims=(6,)
            )
        else:
            target_actions = _idm.build_sequence_target(action_window, horizon=self._horizon)

        start["actions"] = target_actions
        end["actions"] = target_actions
        transformed_t = self._transform(start)
        transformed_tp = self._transform(end)
        actions = transformed_t.pop("actions")
        transformed_tp.pop("actions", None)
        return transformed_t, transformed_tp, actions


class DemoDataset(torch.utils.data.Dataset):
    """Yields transformed (obs, actions) tuples from a LIBERO demonstration LeRobot dataset."""

    def __init__(
        self,
        dataset: lerobot_dataset.LeRobotDataset,
        transform: _transforms.DataTransformFn,
    ):
        self._dataset = dataset
        self._transform = transform

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: SupportsIndex) -> tuple[dict, np.ndarray]:
        sample = self._transform(dict(self._dataset[index.__index__()]))
        actions = sample.pop("actions")
        return sample, actions


def _collate_numpy(items):
    return jax.tree.map(lambda *xs: np.stack(xs, axis=0), *items)


def _to_sharded_array(arr: np.ndarray, sharding: jax.sharding.Sharding | None) -> jax.Array:
    if sharding is None:
        return jax.numpy.asarray(arr)
    return jax.make_array_from_process_local_data(sharding, arr)


def create_demo_loader(
    repo_id: str,
    model_config: pi0_config.Pi0Config,
    norm_stats: dict[str, _normalize.NormStats],
    *,
    batch_size: int = 32,
    root: str | None = None,
    shuffle: bool = True,
    seed: int = 42,
    num_workers: int = 4,
    num_batches: int | None = None,
    sharding: jax.sharding.Sharding | None = None,
) -> Iterator[tuple[_model.Observation, jax.Array]]:
    """Create an infinite (or bounded) loader of LIBERO demonstration (obs, actions) batches."""
    meta = lerobot_dataset.LeRobotDatasetMetadata(repo_id, root=root)
    raw = lerobot_dataset.LeRobotDataset(
        repo_id,
        root=root,
        delta_timestamps={"actions": [t / meta.fps for t in range(model_config.action_horizon)]},
    )
    prompt_from_task = _transforms.PromptFromLeRobotTask(meta.tasks)
    base_transform = build_libero_transforms(model_config, norm_stats, is_idm=False)
    transform = _transforms.CompositeTransform([prompt_from_task, base_transform])

    torch_ds = DemoDataset(raw, transform)
    generator = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(
        torch_ds,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=True,
        num_workers=num_workers,
        collate_fn=_collate_numpy,
        generator=generator,
        persistent_workers=num_workers > 0,
    )

    count = 0
    while True:
        for obs_dict, actions in loader:
            obs = _model.Observation.from_dict(jax.tree.map(lambda x: _to_sharded_array(x, sharding), obs_dict))
            act = _to_sharded_array(actions, sharding)
            yield obs, act
            count += 1
            if num_batches is not None and count >= num_batches:
                return


def create_probing_loader(
    repo_id: str,
    model_config: pi0_config.Pi0Config,
    norm_stats: dict[str, _normalize.NormStats],
    *,
    horizon: int = 10,
    horizon_mean: bool = True,
    max_frames: int | None = None,
    batch_size: int = 32,
    root: str | None = None,
    shuffle: bool = True,
    seed: int = 42,
    num_workers: int = 4,
    num_batches: int | None = None,
    sharding: jax.sharding.Sharding | None = None,
) -> Iterator[tuple[_model.Observation, _model.Observation, jax.Array]]:
    """Create an infinite (or bounded) loader of probing (obs_t, obs_{t+H}, actions) batches."""
    raw = lerobot_dataset.LeRobotDataset(repo_id, root=root)
    transform = build_libero_transforms(
        model_config, norm_stats, is_idm=True, horizon=horizon, horizon_mean=horizon_mean
    )
    torch_ds = ProbingPairDataset(
        raw, transform, horizon=horizon, horizon_mean=horizon_mean, max_frames=max_frames
    )
    logger.info("Probing dataset %s: %d valid H=%d windows (max_frames=%s)", repo_id, len(torch_ds), horizon, max_frames)
    generator = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(
        torch_ds,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=True,
        num_workers=num_workers,
        collate_fn=_collate_numpy,
        generator=generator,
        persistent_workers=num_workers > 0,
    )

    count = 0
    while True:
        for obs_t_dict, obs_tp_dict, actions in loader:
            obs_t = _model.Observation.from_dict(jax.tree.map(lambda x: _to_sharded_array(x, sharding), obs_t_dict))
            obs_tp = _model.Observation.from_dict(jax.tree.map(lambda x: _to_sharded_array(x, sharding), obs_tp_dict))
            act = _to_sharded_array(actions, sharding)
            yield obs_t, obs_tp, act
            count += 1
            if num_batches is not None and count >= num_batches:
                return
