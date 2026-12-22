"""Stage 0a: Task-Agnostic LIBERO Probing Data Collection.

Runs inside the Python 3.8 LIBERO simulator environment (third_party/LIBERO_view)
with zero dependency on `lerobot`. Saves one `.npz` file per task plus a `manifest.json`,
which `scripts/convert_probe_to_lerobot.py` converts into a LeRobot dataset in the main
Python 3.11 training environment.

Defaults:
  - 4 cm grid around the initial end-effector position, >= 4 cm clearance from objects
  - Shortest collision-free path via BFS, fixed orientation, gripper open (-1.0)
  - 1,250 steps/task x 40 LIBERO tasks = 50,000 frames @ 20 Hz per configuration
  - For action-frame rotations (afr_10/20/30), executes the same collision-free physical
    trajectory while recording policy-space commands `a_policy = R(-theta) a_world`.

Example:
    python envs/libero/collect_probe.py \\
        --shift source \\
        --output-dir ./data/probe_source_raw
"""

from __future__ import annotations

import collections
import dataclasses
import json
import logging
import pathlib

from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import numpy as np
import tqdm
import tyro

from envs.libero import shifts as _shifts

logger = logging.getLogger("probe.collect")


@dataclasses.dataclass
class Args:
    shift: str = "source"
    suites: tuple[str, ...] = _shifts.LIBERO_SUITES
    output_dir: str = "./data/probe_source_raw"

    # Defaults: 4 cm grid, 4 cm object clearance, 1,250 steps/task = 50,000 frames
    steps_per_task: int = 1_250
    max_tasks_per_suite: int | None = None  # None -> all 10 tasks/suite (40 total)
    grid_step_m: float = 0.04
    object_clearance_m: float = 0.04
    grid_half_extent_xy: float = 0.24
    grid_extent_z_down: float = 0.08
    grid_extent_z_up: float = 0.20
    pos_gain: float = 6.0
    max_pos_cmd: float = 0.5
    waypoint_tol_m: float = 0.015
    resolution: int = _shifts.LIBERO_ENV_RESOLUTION
    seed: int = 42


def _scene_object_positions(env) -> np.ndarray:
    """Return 3D positions of movable/tabletop scene bodies to keep >= 4 cm clear."""
    sim = env.sim
    positions = []
    for body_id in range(1, sim.model.nbody):
        name = sim.model.body_id2name(body_id) or ""
        if any(tok in name.lower() for tok in ("robot", "gripper", "world", "table", "floor", "mount", "wall")):
            continue
        positions.append(sim.data.body_xpos[body_id].copy())
    return np.asarray(positions, dtype=np.float64) if positions else np.zeros((0, 3), dtype=np.float64)


def _build_free_grid(
    origin: np.ndarray,
    obj_positions: np.ndarray,
    *,
    step: float,
    clearance: float,
    half_xy: float,
    z_down: float,
    z_up: float,
) -> tuple[dict[tuple[int, int, int], np.ndarray], tuple[int, int, int]]:
    """Build 4 cm grid around initial EE position excluding cells within `clearance` of objects."""
    nx = int(round(half_xy / step))
    ny = int(round(half_xy / step))
    nz_lo = int(round(z_down / step))
    nz_hi = int(round(z_up / step))

    free: dict[tuple[int, int, int], np.ndarray] = {}
    for ix in range(-nx, nx + 1):
        for iy in range(-ny, ny + 1):
            for iz in range(-nz_lo, nz_hi + 1):
                pos = origin + np.array([ix * step, iy * step, iz * step], dtype=np.float64)
                if len(obj_positions) > 0:
                    dists = np.linalg.norm(obj_positions - pos[None, :], axis=-1)
                    if float(dists.min()) < clearance and (ix, iy, iz) != (0, 0, 0):
                        continue
                free[(ix, iy, iz)] = pos

    start = (0, 0, 0)
    reachable = {start: free[start]}
    queue = collections.deque([start])
    neighbors = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    while queue:
        cur = queue.popleft()
        for dx, dy, dz in neighbors:
            nxt = (cur[0] + dx, cur[1] + dy, cur[2] + dz)
            if nxt in free and nxt not in reachable:
                reachable[nxt] = free[nxt]
                queue.append(nxt)
    return reachable, start


def _bfs_path(
    grid: dict[tuple[int, int, int], np.ndarray],
    start: tuple[int, int, int],
    goal: tuple[int, int, int],
) -> list[tuple[int, int, int]]:
    """Shortest collision-free grid path via BFS."""
    if start == goal:
        return [goal]
    parent: dict[tuple[int, int, int], tuple[int, int, int] | None] = {start: None}
    queue = collections.deque([start])
    neighbors = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    while queue:
        cur = queue.popleft()
        if cur == goal:
            break
        for dx, dy, dz in neighbors:
            nxt = (cur[0] + dx, cur[1] + dy, cur[2] + dz)
            if nxt in grid and nxt not in parent:
                parent[nxt] = cur
                queue.append(nxt)
    if goal not in parent:
        return [start]
    path = []
    node: tuple[int, int, int] | None = goal
    while node is not None:
        path.append(node)
        node = parent[node]
    path.reverse()
    return path[1:]


def _render_image(obs: dict, key: str) -> np.ndarray:
    # LIBERO/OpenVLA convention rotates rendered frames by 180 degrees.
    return np.ascontiguousarray(obs[key][::-1, ::-1], dtype=np.uint8)


def collect(args: Args) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
    shift = _shifts.get_shift(args.shift)
    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    benchmark_dict = benchmark.get_benchmark_dict()

    episodes_meta = []
    episode_idx = 0
    total_frames = 0

    for suite_name in args.suites:
        suite = benchmark_dict[suite_name]()
        n_tasks = suite.n_tasks if args.max_tasks_per_suite is None else min(suite.n_tasks, args.max_tasks_per_suite)
        for task_id in tqdm.trange(n_tasks, desc=f"Probing {suite_name} ({shift.name})"):
            task = suite.get_task(task_id)
            init_states = suite.get_task_init_states(task_id)
            bddl_path = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file

            env = OffScreenRenderEnv(
                bddl_file_name=bddl_path,
                camera_heights=args.resolution,
                camera_widths=args.resolution,
                camera_names=[shift.camera_name, "robot0_eye_in_hand"],
            )
            try:
                env.seed(args.seed)
                env.reset()
                obs = env.set_init_state(init_states[0])
                for _ in range(_shifts.LIBERO_NUM_WAIT_STEPS):
                    obs, _, _, _ = env.step(list(_shifts.LIBERO_DUMMY_ACTION))

                origin = obs["robot0_eef_pos"].astype(np.float64).copy()
                obj_pos = _scene_object_positions(env)
                grid, cur_cell = _build_free_grid(
                    origin,
                    obj_pos,
                    step=args.grid_step_m,
                    clearance=args.object_clearance_m,
                    half_xy=args.grid_half_extent_xy,
                    z_down=args.grid_extent_z_down,
                    z_up=args.grid_extent_z_up,
                )
                cells = list(grid.keys())
                path_queue: collections.deque[tuple[int, int, int]] = collections.deque()

                images = np.empty((args.steps_per_task, args.resolution, args.resolution, 3), dtype=np.uint8)
                wrist_images = np.empty((args.steps_per_task, args.resolution, args.resolution, 3), dtype=np.uint8)
                states = np.empty((args.steps_per_task, 8), dtype=np.float32)
                actions = np.empty((args.steps_per_task, 7), dtype=np.float32)

                for step in range(args.steps_per_task):
                    if not path_queue:
                        goal_cell = cells[int(rng.integers(0, len(cells)))]
                        for cell in _bfs_path(grid, cur_cell, goal_cell):
                            path_queue.append(cell)

                    target_cell = path_queue[0]
                    target_pos = grid[target_cell]
                    cur_pos = obs["robot0_eef_pos"].astype(np.float64)
                    delta = target_pos - cur_pos

                    if float(np.linalg.norm(delta)) <= args.waypoint_tol_m:
                        cur_cell = path_queue.popleft()
                        if path_queue:
                            target_pos = grid[path_queue[0]]
                            delta = target_pos - cur_pos

                    world_action = np.zeros(7, dtype=np.float64)
                    world_action[:3] = np.clip(args.pos_gain * delta, -args.max_pos_cmd, args.max_pos_cmd)
                    world_action[6] = -1.0
                    policy_action = _shifts.rotate_action_about_z(world_action, -shift.action_yaw_deg)

                    images[step] = _render_image(obs, f"{shift.camera_name}_image")
                    wrist_images[step] = _render_image(obs, "robot0_eye_in_hand_image")
                    states[step] = _shifts.extract_libero_state(obs)
                    actions[step] = policy_action.astype(np.float32)

                    obs, _, _, _ = env.step(world_action.tolist())
                    total_frames += 1

                ep_file = f"episode_{episode_idx:04d}.npz"
                np.savez_compressed(
                    out_dir / ep_file,
                    image=images,
                    wrist_image=wrist_images,
                    state=states,
                    actions=actions,
                )
                episodes_meta.append(
                    {
                        "episode_index": episode_idx,
                        "file": ep_file,
                        "suite": suite_name,
                        "task_id": task_id,
                        "task": f"probing_{suite_name}_task_{task_id}",
                        "num_frames": args.steps_per_task,
                        "reachable_cells": len(grid),
                    }
                )
                episode_idx += 1
            finally:
                env.close()

    manifest = {
        "shift": shift.name,
        "camera_name": shift.camera_name,
        "action_yaw_deg": shift.action_yaw_deg,
        "fps": _shifts.LIBERO_FPS,
        "resolution": args.resolution,
        "total_episodes": episode_idx,
        "total_frames": total_frames,
        "episodes": episodes_meta,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    logger.info("Collected %d frames across %d episodes for shift=%s -> %s", total_frames, episode_idx, shift.name, out_dir)


if __name__ == "__main__":
    collect(tyro.cli(Args))
