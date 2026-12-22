# Demonstration-Free VLA Adaptation by Inferring Actions from Task-Agnostic Probing

Official implementation of **"Demonstration-Free VLA Adaptation by Inferring Actions from Task-Agnostic Probing"**.

[`Donghyun Shin`](https://donghyun1228.github.io/)\* | [`Jimin Ryu`](https://github.com/nick11967)\* | [`Byeonghwi Kim`](https://bhkim94.github.io/) | [`Yejun Kim`](https://github.com/yela318) | [`Seongwon Cho`](https://seongwon980.github.io/) | [`Jonghyun Choi`](https://ppolon.github.io/)

<sub><span style="color:gray">\* Equal contribution</span></sub>

[Paper](https://arxiv.org/abs/2612.25949) | [Project Page](https://donghyun1228.github.io/projects/probe/) | [Checkpoints & Datasets](https://huggingface.co/collections/SNUMPR/probe-6b29fc14bf715b56162fa755)


## 🧭 Overview

> **TL;DR.** **ProBE** adapts a vision-language-action (VLA) policy to new camera viewpoints and reoriented robot bases **without any new demonstrations**, by inferring executed actions from task-agnostic random probing motions through the policy's own action expert with sharing-guided regularization.

ProBE runs in four stages on top of `π₀.₅`, followed by evaluation.

| Stage | What it does | Script |
| --- | --- | --- |
| 0. Probing | Collect task-agnostic waypoint probing data in the source and target configurations | [`envs/libero/collect_probe.py`](envs/libero/collect_probe.py), [`scripts/convert_probe_to_lerobot.py`](scripts/convert_probe_to_lerobot.py) |
| 1. Source preparation | Train `π_src` with the policy loss on source demos and an IDM loss on source probing data to get `π_prep` | [`scripts/train_source_prep.py`](scripts/train_source_prep.py) |
| 2. Sharing ratio | Measure, for each layer, the fraction of MLP neurons active in both manipulation (source demos) and IDM (source probing) | [`scripts/measure_sharing.py`](scripts/measure_sharing.py) |
| 3. Target adaptation | Adapt `π_prep` on target probing data only, with sharing-guided regularization and a frozen LLM | [`scripts/train_target_adapt.py`](scripts/train_target_adapt.py) |
| 4. Evaluation | Serve the adapted policy and evaluate on LIBERO under the shifted configuration | [`scripts/serve_policy.py`](scripts/serve_policy.py), [`envs/libero/eval_libero.py`](envs/libero/eval_libero.py) |

## 📢 Updates

- [x] Release the paper on arXiv.
- [x] Launch the project page.
- [x] Release code.
- [x] Upload probing datasets and checkpoints.

## 📦 Installation

Clone the repository together with its submodules, [openpi](https://github.com/Physical-Intelligence/openpi) and [LIBERO-view](https://github.com/Donghyun1228/LIBERO_view).

```bash
git clone --recurse-submodules https://github.com/snumprlab/ProBE.git
cd ProBE
```

If you already cloned the repository, initialize the submodules manually.

```bash
git submodule update --init --recursive
```

We use [`uv`](https://docs.astral.sh/uv/) to manage Python dependencies. Training and policy serving use Python 3.11.

```bash
GIT_LFS_SKIP_SMUDGE=1 uv sync
```

`GIT_LFS_SKIP_SMUDGE=1` is required because LeRobot is pulled as a dependency.

The LIBERO simulator (`collect_probe.py`, `eval_libero.py`) needs a separate Python 3.8 environment.

```bash
uv venv --python 3.8 .venv-libero
uv pip install --python .venv-libero/bin/python \
    -r third_party/openpi/examples/libero/requirements.txt \
    -r third_party/LIBERO_view/requirements.txt \
    -e third_party/openpi/packages/openpi-client \
    --extra-index-url https://download.pytorch.org/whl/cu113 \
    --index-strategy=unsafe-best-match
```


## 🎛️ Configuration Shifts

All shifts are defined in [`envs/libero/shifts.py`](envs/libero/shifts.py). The `--shift` argument of the collector and evaluator accepts the following values.

| Shift | Change from source | Stage 3 preset |
| --- | --- | --- |
| `source` | none (original `agentview` camera) | - |
| `view_small`, `view_medium`, `view_large` | third-person camera moved to the `agentview_{small,medium,large}` viewpoint | `view` |
| `afr_10`, `afr_20`, `afr_30` | robot action frame rotated by 10°, 20° or 30° about the z-axis | `afr` |


## 🔍 Stage 0. Collect Probing Data

### Base VLA Model

We use the `pi05_libero` checkpoint from [openpi](https://github.com/Physical-Intelligence/openpi) as the source policy `π_src`.

```text
gs://openpi-assets/checkpoints/pi05_libero
```

Source preparation also uses the LIBERO demonstrations in [`physical-intelligence/libero`](https://huggingface.co/datasets/physical-intelligence/libero).

### Collect and Convert

The collector moves the end effector through collision-free waypoints on a 4 cm grid, with no task goal. The default setting collects 1,250 steps for each of the 40 LIBERO tasks (50,000 frames at 20 Hz).

```bash
# 0a. Collect raw probing episodes (Python 3.8 environment)
PYTHONPATH=.:third_party/LIBERO_view .venv-libero/bin/python envs/libero/collect_probe.py \
    --shift source \
    --output-dir ./data/probe_source_raw

# 0b. Convert to a LeRobot dataset (Python 3.11 environment)
uv run scripts/convert_probe_to_lerobot.py \
    --input-dir ./data/probe_source_raw \
    --output-dir ./data/probe_source \
    --repo-id probe/libero_source_probe
```

Repeat both steps for each target shift, e.g. `--shift view_large` with `--repo-id probe/libero_view_large_probe`.


## 💾 Stage 1–3. Train ProBE

### Stage 1. Source Preparation (`π_src → π_prep`)

Run once in the source configuration. The resulting `π_prep` is reused for all six target shifts.

```bash
uv run scripts/train_source_prep.py \
    --probe-repo-id probe/libero_source_probe \
    --probe-root ./data/probe_source \
    --checkpoint-dir ./checkpoints/source_prep
```

### Stage 2. Measure Layer-Wise Sharing Ratios

```bash
uv run scripts/measure_sharing.py \
    --prep-checkpoint ./checkpoints/source_prep/10000 \
    --probe-repo-id probe/libero_source_probe \
    --probe-root ./data/probe_source \
    --output-path ./outputs/sharing_ratios.json
```

### Stage 3. Task-Preserving Target Adaptation (`π_prep → π_tgt`)

```bash
# Viewpoint shift (preset view, lambda = 5e-3)
uv run scripts/train_target_adapt.py \
    --preset view \
    --prep-checkpoint ./checkpoints/source_prep/10000 \
    --sharing-ratios-path ./outputs/sharing_ratios.json \
    --probe-repo-id probe/libero_view_large_probe \
    --probe-root ./data/probe_view_large \
    --checkpoint-dir ./checkpoints/target_view_large

# Action-frame rotation (preset afr, lambda = 5e-2)
uv run scripts/train_target_adapt.py \
    --preset afr \
    --prep-checkpoint ./checkpoints/source_prep/10000 \
    --sharing-ratios-path ./outputs/sharing_ratios.json \
    --probe-repo-id probe/libero_afr_30_probe \
    --probe-root ./data/probe_afr_30 \
    --checkpoint-dir ./checkpoints/target_afr_30
```

The default hyperparameters are defined in [`src/probe/config.py`](src/probe/config.py).

The following options reproduce the ablations.

| Option | Stage | Description |
| --- | --- | --- |
| `--reg-mode {sharing,uniform,inverted,none}` | 3 | Layer-wise regularization distribution (default `sharing`) |
| `--reg-lambda <float>` | 3 | Override the preset `λ` |
| `--no-freeze-llm` | 3 | Also update the LLM backbone |
| `--no-idm-horizon-mean` | 1, 3 | Use per-step IDM targets instead of the horizon average |
| `--idm-loss-weight <float>` | 1 | IDM loss weight |
| `--max-probe-frames <N>` | 1, 3 | Limit the probing data budget (e.g. 1000, 5000, 10000, 50000) |


## 🚀 Evaluation

Evaluation runs a policy server and a LIBERO-view client in two terminals. The wrist camera is encoded with the vision encoder of `π_prep`, passed through `--wrist-checkpoint`.

### Released checkpoints

The following models and probing datasets are available in our [ProBE collection](https://huggingface.co/collections/SNUMPR/probe-6b29fc14bf715b56162fa755).

| Policy | Checkpoint | Probing dataset |
| --- | --- | --- |
| Prepared source (`π_prep`) | [`ProBE-prepared`](https://huggingface.co/SNUMPR/ProBE-prepared) | — |
| View Large | [`ProBE-view-large`](https://huggingface.co/SNUMPR/ProBE-view-large) | [`ProBE-view-large-probe`](https://huggingface.co/datasets/SNUMPR/ProBE-view-large-probe) |
| AFR 30° | [`ProBE-afr30`](https://huggingface.co/SNUMPR/ProBE-afr30) | [`ProBE-afr30-probe`](https://huggingface.co/datasets/SNUMPR/ProBE-afr30-probe) |

After [installation](#-installation), use the `hf://` checkpoint URIs below to evaluate the released policies directly. The policy server automatically downloads the required model parameters and normalization assets on the first run and reuses the Hugging Face cache on subsequent runs. The released target checkpoints are stored under `9999/` (10,000 training updates).

#### View Large

```bash
# Terminal 1. Policy server (Python 3.11)
uv run scripts/serve_policy.py \
    --checkpoint hf://SNUMPR/ProBE-view-large/9999 \
    --wrist-checkpoint hf://SNUMPR/ProBE-prepared \
    --port 8000

# Terminal 2. LIBERO-view evaluation (Python 3.8)
PYTHONPATH=.:third_party/LIBERO_view .venv-libero/bin/python envs/libero/eval_libero.py \
    --shift view_large \
    --port 8000 \
    --seed 7 \
    --output-dir ./outputs/eval_view_large
```

#### AFR 30°

```bash
# Terminal 1. Policy server (Python 3.11)
uv run scripts/serve_policy.py \
    --checkpoint hf://SNUMPR/ProBE-afr30/9999 \
    --wrist-checkpoint hf://SNUMPR/ProBE-prepared \
    --port 8000

# Terminal 2. LIBERO-view evaluation (Python 3.8)
PYTHONPATH=.:third_party/LIBERO_view .venv-libero/bin/python envs/libero/eval_libero.py \
    --shift afr_30 \
    --port 8000 \
    --seed 7 \
    --output-dir ./outputs/eval_afr_30
```

For locally trained policies, pass the corresponding checkpoint directories instead, e.g. `--checkpoint ./checkpoints/target_view_large/10000` and `--wrist-checkpoint ./checkpoints/source_prep/10000`.

Running `serve_policy.py` without `--checkpoint` serves the original `pi05_libero` checkpoint, which gives the zero-shot baseline.

| Option | Default | Description |
| --- | --- | --- |
| `--shift` | `view_large` | Evaluation configuration (see [Configuration Shifts](#️-configuration-shifts)) |
| `--seed` | `7` | Evaluation seed. The main results average seeds `7`, `17` and `27` |
| `--num-trials-per-task` | `50` | Episodes per task (40 tasks across 4 suites, 2,000 episodes per seed) |


## 🙏 Acknowledgements

This codebase is built on top of [openpi](https://github.com/Physical-Intelligence/openpi), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and [LeRobot](https://github.com/huggingface/lerobot).
