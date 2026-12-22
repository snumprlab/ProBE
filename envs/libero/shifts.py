"""LIBERO configuration shifts and evaluation constants.

Six target configurations + source:
  - Viewpoint shifts (LIBERO_view):
      view_small  -> agentview_small  (offset  0.0, 0.3, -0.1 m)
      view_medium -> agentview_medium (offset -0.2, 0.7, -0.2 m)
      view_large  -> agentview_large  (offset -1.2, 1.0, -0.2 m)
  - Action-frame rotations (about vertical z-axis):
      afr_10 -> +10 deg
      afr_20 -> +20 deg
      afr_30 -> +30 deg
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

LIBERO_SUITES: tuple[str, ...] = (
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_10",
)

SUITE_MAX_STEPS: dict[str, int] = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}

LIBERO_DUMMY_ACTION: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0)
LIBERO_ENV_RESOLUTION: int = 256
LIBERO_FPS: int = 20
LIBERO_NUM_WAIT_STEPS: int = 10
LIBERO_REPLAN_STEPS: int = 5
LIBERO_TRIALS_PER_TASK: int = 50
LIBERO_EVAL_SEEDS: tuple[int, ...] = (7, 17, 27)


@dataclasses.dataclass(frozen=True)
class ShiftSpec:
    name: str
    camera_name: str = "agentview"
    action_yaw_deg: float = 0.0
    preset: str = "view"


SHIFTS: dict[str, ShiftSpec] = {
    "source": ShiftSpec(name="source", camera_name="agentview", action_yaw_deg=0.0, preset="view"),
    "view_small": ShiftSpec(name="view_small", camera_name="agentview_small", action_yaw_deg=0.0, preset="view"),
    "view_medium": ShiftSpec(name="view_medium", camera_name="agentview_medium", action_yaw_deg=0.0, preset="view"),
    "view_large": ShiftSpec(name="view_large", camera_name="agentview_large", action_yaw_deg=0.0, preset="view"),
    "afr_10": ShiftSpec(name="afr_10", camera_name="agentview", action_yaw_deg=10.0, preset="afr"),
    "afr_20": ShiftSpec(name="afr_20", camera_name="agentview", action_yaw_deg=20.0, preset="afr"),
    "afr_30": ShiftSpec(name="afr_30", camera_name="agentview", action_yaw_deg=30.0, preset="afr"),
}


def get_shift(name: str) -> ShiftSpec:
    if name not in SHIFTS:
        raise ValueError(f"Unknown shift {name!r}. Choose from: {sorted(SHIFTS)}")
    return SHIFTS[name]


def rotate_action_about_z(action: np.ndarray, degrees: float) -> np.ndarray:
    """Rotate both translational (0:3) and rotational (3:6) components about world z."""
    out = np.asarray(action, dtype=np.float64).copy()
    if degrees == 0.0:
        return out
    rad = math.radians(degrees)
    c, s = math.cos(rad), math.sin(rad)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    out[:3] = rot @ out[:3]
    out[3:6] = rot @ out[3:6]
    return out


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float64).copy()
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = math.sqrt(max(0.0, 1.0 - quat[3] * quat[3]))
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float64)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def extract_libero_state(obs: dict) -> np.ndarray:
    """8-D LIBERO proprioceptive state: EEF pos (3), axis-angle ori (3), gripper qpos (2)."""
    return np.concatenate(
        (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
    ).astype(np.float32)
