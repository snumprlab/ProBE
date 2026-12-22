"""Inverse Dynamics Modeling (IDM) target construction, prompt, and loss masking."""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses

import jax.numpy as jnp
import numpy as np

from openpi import transforms


def idm_prompt(horizon: int = 10, *, horizon_mean: bool = True) -> str:
    """Return the fixed text prompt l_IDM."""
    if horizon_mean:
        return (
            f"Compare the first scene image and the second scene image, then predict a canonical "
            f"sequence of {horizon} robot actions: repeat the average delta action that represents the total "
            "change between the scenes and repeat the final gripper command."
        )
    return (
        f"Compare the first scene image and the second scene image, then reconstruct the "
        f"ordered sequence of {horizon} robot actions that changes the first scene into the second scene."
    )


@dataclasses.dataclass(frozen=True)
class FormatIDMPrompt(transforms.DataTransformFn):
    """Replace the task prompt with the fixed task-agnostic IDM prompt."""

    horizon: int = 10
    horizon_mean: bool = True

    def __call__(self, data: transforms.DataDict) -> transforms.DataDict:
        return {**data, "prompt": np.asarray(idm_prompt(self.horizon, horizon_mean=self.horizon_mean))}


def build_horizon_average_target(
    action_window: Sequence,
    *,
    horizon: int = 10,
    sum_action_dims: int = 6,
    final_action_dims: tuple[int, ...] = (6,),
) -> np.ndarray:
    """Construct the repeated average action chunk A_tilde in R^{H x d}.

    The first `sum_action_dims` (translation + rotation increments) are averaged over
    the H-step segment and repeated across all H steps. `final_action_dims` (gripper)
    repeats the final command (and is excluded from the IDM loss by default).
    """
    actions = np.stack([np.asarray(a, dtype=np.float32) for a in action_window], axis=0)
    if actions.shape[0] != horizon:
        raise ValueError(f"Expected {horizon} actions in window, got {actions.shape[0]}.")
    action_dim = actions.shape[-1]
    target = np.zeros((horizon, action_dim), dtype=np.float32)
    if sum_action_dims > 0:
        target[:, :sum_action_dims] = actions[:, :sum_action_dims].sum(axis=0) / np.float32(horizon)
    if final_action_dims:
        dims = list(final_action_dims)
        target[:, dims] = actions[-1, dims]
    return target


def build_sequence_target(action_window: Sequence, *, horizon: int = 10) -> np.ndarray:
    """Construct the recorded per-step action sequence in R^{H x d}."""
    actions = np.stack([np.asarray(a, dtype=np.float32) for a in action_window], axis=0)
    if actions.shape[0] != horizon:
        raise ValueError(f"Expected {horizon} actions in window, got {actions.shape[0]}.")
    return actions


def select_loss_dimensions(values: jnp.ndarray, excluded_dims: tuple[int, ...] = (6,)) -> jnp.ndarray:
    """Drop excluded coordinates (e.g. gripper index 6) before evaluating the IDM loss.

    Preserves all remaining coordinates (including action padding dimensions in pi0.5)
    so the coordinate mean is normalized over the same dimensions.
    """
    if not excluded_dims:
        return values
    width = values.shape[-1]
    if len(set(excluded_dims)) != len(excluded_dims) or any(d < 0 or d >= width for d in excluded_dims):
        raise ValueError(f"Invalid excluded_dims={excluded_dims} for action width {width}.")
    included = tuple(d for d in range(width) if d not in excluded_dims)
    if not included:
        raise ValueError("IDM loss must supervise at least one action coordinate.")
    return jnp.take(values, jnp.asarray(included), axis=-1)
