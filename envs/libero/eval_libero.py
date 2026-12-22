"""Stage 4: LIBERO Evaluation across all 6 Configuration Shifts.

Evaluates a running ProBE WebSocket policy server (`scripts/serve_policy.py`) on
all 40 tasks of the four LIBERO suites (50 predefined initial states each = 2,000
episodes per seed).

Example:
    python envs/libero/eval_libero.py \\
        --shift view_large \\
        --port 8000 \\
        --seed 7 \\
        --output-dir ./outputs/eval_view_large_s7
"""

from __future__ import annotations

import collections
import dataclasses
import json
import logging
import pathlib
import time

from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import numpy as np
from openpi_client import image_tools
from openpi_client import websocket_client_policy
import tqdm
import tyro

from envs.libero import shifts as _shifts

logger = logging.getLogger("probe.eval")


@dataclasses.dataclass
class Args:
    shift: str = "view_large"
    suites: tuple[str, ...] = _shifts.LIBERO_SUITES
    host: str = "127.0.0.1"
    port: int = 8000
    seed: int = 7
    num_trials_per_task: int = _shifts.LIBERO_TRIALS_PER_TASK
    replan_steps: int = _shifts.LIBERO_REPLAN_STEPS
    num_steps_wait: int = _shifts.LIBERO_NUM_WAIT_STEPS
    resize_size: int = 224
    output_dir: str = "./outputs/eval"
    resume: bool = True


def _process_image(obs: dict, key: str, resize_size: int) -> np.ndarray:
    img = np.ascontiguousarray(obs[key][::-1, ::-1])
    return image_tools.convert_to_uint8(image_tools.resize_with_pad(img, resize_size, resize_size))


def _run_episode(
    *,
    env,
    client: websocket_client_policy.WebsocketClientPolicy,
    initial_state,
    task_description: str,
    shift: _shifts.ShiftSpec,
    max_steps: int,
    num_steps_wait: int,
    resize_size: int,
    replan_steps: int,
) -> tuple[bool, int]:
    env.reset()
    obs = env.set_init_state(initial_state)
    action_plan: collections.deque[np.ndarray] = collections.deque()

    for t in range(max_steps + num_steps_wait):
        if t < num_steps_wait:
            obs, _, done, _ = env.step(list(_shifts.LIBERO_DUMMY_ACTION))
            if done:
                return True, t
            continue

        if not action_plan:
            element = {
                "observation/image": _process_image(obs, f"{shift.camera_name}_image", resize_size),
                "observation/wrist_image": _process_image(obs, "robot0_eye_in_hand_image", resize_size),
                "observation/state": _shifts.extract_libero_state(obs),
                "prompt": task_description,
            }
            chunk = client.infer(element)["actions"]
            if len(chunk) < replan_steps:
                raise RuntimeError(f"Policy returned {len(chunk)} actions, expected >= {replan_steps}.")
            action_plan.extend(chunk[:replan_steps])

        action = action_plan.popleft()
        if shift.action_yaw_deg != 0.0:
            action = _shifts.rotate_action_about_z(action, shift.action_yaw_deg)
        obs, _, done, _ = env.step(np.asarray(action, dtype=np.float64).tolist())
        if done:
            return True, t

    return False, max_steps + num_steps_wait


def evaluate(args: Args) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
    shift = _shifts.get_shift(args.shift)
    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / f"{shift.name}_seed{args.seed}.jsonl"
    summary_path = out_dir / f"{shift.name}_seed{args.seed}_summary.json"

    completed: dict[tuple[str, int, int], bool] = {}
    if args.resume and results_path.exists():
        for line in results_path.read_text().splitlines():
            row = json.loads(line)
            completed[(row["suite"], row["task_id"], row["episode_idx"])] = bool(row["success"])
        logger.info("Resuming %s: %d episodes already completed.", results_path, len(completed))

    client = websocket_client_policy.WebsocketClientPolicy(host=args.host, port=args.port)
    benchmark_dict = benchmark.get_benchmark_dict()
    started_at = time.monotonic()
    suite_rates: dict[str, float] = {}

    with results_path.open("a", encoding="utf-8") as log_file:
        for suite_name in args.suites:
            suite = benchmark_dict[suite_name]()
            max_steps = _shifts.SUITE_MAX_STEPS[suite_name]
            suite_successes = 0
            suite_total = 0

            for task_id in tqdm.trange(suite.n_tasks, desc=f"Eval {suite_name} ({shift.name}, s={args.seed})"):
                task = suite.get_task(task_id)
                init_states = suite.get_task_init_states(task_id)
                bddl_path = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file

                pending = [
                    ep
                    for ep in range(args.num_trials_per_task)
                    if (suite_name, task_id, ep) not in completed
                ]
                for ep in range(args.num_trials_per_task):
                    if (suite_name, task_id, ep) in completed:
                        suite_successes += int(completed[(suite_name, task_id, ep)])
                        suite_total += 1
                if not pending:
                    continue

                env = OffScreenRenderEnv(
                    bddl_file_name=bddl_path,
                    camera_heights=_shifts.LIBERO_ENV_RESOLUTION,
                    camera_widths=_shifts.LIBERO_ENV_RESOLUTION,
                    camera_names=[shift.camera_name, "robot0_eye_in_hand"],
                )
                try:
                    env.seed(args.seed)
                    for ep in pending:
                        success, steps = _run_episode(
                            env=env,
                            client=client,
                            initial_state=init_states[ep],
                            task_description=str(task.language),
                            shift=shift,
                            max_steps=max_steps,
                            num_steps_wait=args.num_steps_wait,
                            resize_size=args.resize_size,
                            replan_steps=args.replan_steps,
                        )
                        suite_successes += int(success)
                        suite_total += 1
                        row = {
                            "shift": shift.name,
                            "seed": args.seed,
                            "suite": suite_name,
                            "task_id": task_id,
                            "episode_idx": ep,
                            "success": success,
                            "steps": steps,
                        }
                        log_file.write(json.dumps(row) + "\n")
                        log_file.flush()
                finally:
                    env.close()

            rate = suite_successes / max(1, suite_total)
            suite_rates[suite_name] = rate
            logger.info("Suite %-15s: %d/%d = %.2f%%", suite_name, suite_successes, suite_total, 100.0 * rate)

    avg_rate = float(np.mean(list(suite_rates.values()))) if suite_rates else 0.0
    summary = {
        "shift": shift.name,
        "seed": args.seed,
        "suite_success_rates": {k: round(100.0 * v, 2) for k, v in suite_rates.items()},
        "average_success_rate": round(100.0 * avg_rate, 2),
        "elapsed_seconds": round(time.monotonic() - started_at, 1),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logger.info("Overall %s (seed %d): %.2f%% -> %s", shift.name, args.seed, 100.0 * avg_rate, summary_path)


if __name__ == "__main__":
    evaluate(tyro.cli(Args))
