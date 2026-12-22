"""Stage 0b: Convert raw LIBERO probing `.npz` episodes to a LeRobot dataset.

Runs in the main Python 3.11 environment (`uv run scripts/convert_probe_to_lerobot.py`).

Example:
    uv run scripts/convert_probe_to_lerobot.py \\
        --input-dir ./data/probe_source_raw \\
        --output-dir ./data/probe_source \\
        --repo-id probe/libero_source_probe
"""

from __future__ import annotations

import dataclasses
import json
import logging
import pathlib

from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import numpy as np
import tqdm
import tyro

logger = logging.getLogger("probe.convert")


@dataclasses.dataclass
class Args:
    input_dir: str = "./data/probe_source_raw"
    output_dir: str = "./data/probe_source"
    repo_id: str = "probe/libero_source_probe"


def convert(args: Args) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
    in_dir = pathlib.Path(args.input_dir)
    out_dir = pathlib.Path(args.output_dir)
    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {out_dir}")

    manifest = json.loads((in_dir / "manifest.json").read_text(encoding="utf-8"))
    res = int(manifest["resolution"])
    fps = int(manifest["fps"])

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        root=out_dir,
        fps=fps,
        robot_type="panda",
        features={
            "image": {"dtype": "image", "shape": (res, res, 3), "names": ["height", "width", "channel"]},
            "wrist_image": {"dtype": "image", "shape": (res, res, 3), "names": ["height", "width", "channel"]},
            "state": {"dtype": "float32", "shape": (8,), "names": ["state"]},
            "actions": {"dtype": "float32", "shape": (7,), "names": ["actions"]},
        },
        image_writer_threads=4,
        image_writer_processes=0,
    )

    for ep in tqdm.tqdm(manifest["episodes"], desc="Converting probing episodes to LeRobot"):
        data = np.load(in_dir / ep["file"])
        images = data["image"]
        wrist_images = data["wrist_image"]
        states = data["state"]
        actions = data["actions"]
        task = ep["task"]
        for i in range(len(actions)):
            dataset.add_frame(
                {
                    "image": images[i],
                    "wrist_image": wrist_images[i],
                    "state": states[i],
                    "actions": actions[i],
                    "task": task,
                }
            )
        dataset.save_episode()

    if hasattr(dataset, "consolidate"):
        dataset.consolidate(run_compute_stats=False)
    logger.info(
        "Converted %d episodes (%d frames) -> %s (repo_id=%s)",
        manifest["total_episodes"],
        manifest["total_frames"],
        out_dir,
        args.repo_id,
    )


if __name__ == "__main__":
    convert(tyro.cli(Args))
