# MicroVLA simulation training and evaluation

This repository accompanies the MicroVLA paper. A reinforcement learning teacher trained with proximal policy optimization (PPO) collects expert demonstrations in MicroENV. These demonstrations are used to train MicroVLA (π0.5 with flow matching) and the OpenVLA-L1 and OpenVLA-diffusion comparison models. Section 3 runs the released MicroVLA checkpoint. Section 4 takes you from training a PPO teacher to evaluating your own MicroVLA checkpoint.

The `Fig*/` directories contain figure source data, `video/` contains supplementary videos, `docs/` contains the project website, and `files/` contains supporting documents.

## 1. System requirements

Use a separate Python environment for each training module.

| Module | Software versions | Dependency files |
| --- | --- | --- |
| PPO | Python 3.9.23, PyTorch 2.8.0+cu128, Gymnasium 1.1.1, stable-baselines3 2.7.1 | `code/RL/requirements.txt` |
| OpenVLA | Python 3.10.20, PyTorch 2.2.0+cu121, Transformers 4.40.1, PEFT 0.11.1 | `code/VLA/OpenVLA/pyproject.toml` and `environment-record.txt` in the same directory |
| MicroVLA | Python 3.11.15, JAX 0.5.3, Flax 0.10.2 | `code/VLA/pi/pyproject.toml`, `uv.lock`, and `requirements-eval.txt` in the same directory |

The π0.5 LoRA training configuration uses eight NVIDIA RTX 3090 GPUs with 24 GB each, a batch size of 64, and eight FSDP devices. The host runs Ubuntu 20.04.6 LTS with approximately 503 GiB of RAM and NVIDIA driver 535.230.02. The short inference demo has been run on one RTX 3090.

## 2. Installation for training

Activate the appropriate environment and run its installation command from the directory shown. For the inference demo, follow section 3 directly.

| Module | Working directory | Command |
| --- | --- | --- |
| PPO | `code/RL/` | `python -m pip install -r requirements.txt` |
| OpenVLA | `code/VLA/OpenVLA/` | `python -m pip install -e .` |
| MicroVLA | `code/VLA/pi/` | `uv sync --locked` |

To prepare the base weights for fine-tuning, run the following commands from `code/` in the OpenVLA environment.

```bash
bash scripts/prepare_weights.sh all
source checkpoints/weights.env
```

The script downloads the OpenVLA and π0.5 base weights to `code/checkpoints/` and reuses cached files. Use `openvla` or `pi05` in place of `all` to download one model. The defaults are the active Python interpreter for OpenVLA and `VLA/pi/.venv/bin/python` for π0.5. Set `OPENVLA_PYTHON`, `PI05_PYTHON`, or `WEIGHTS_DIR` to override these paths. See [OpenVLA weights](https://huggingface.co/openvla/openvla-7b) and [OpenPI](https://github.com/Physical-Intelligence/openpi).

## 3. Demo with the released MicroVLA checkpoint

For a first-time demo setup on a Linux workstation with a sustained 10 MB/s connection, allow an estimated 2 hours to install the environment and download the model weights and tokenizer (the simulation layouts are included in the repository).

The demo takes inputs directly from the bundled simulator. Install `uv`, then run the following commands from `code/VLA/pi/` to install the evaluation environment, download the fine-tuned weights (about 5.9 GiB), and run one eight-step episode. The checkpoint is available on [Hugging Face](https://huggingface.co/microvla/microvla-weights).

```bash
bash scripts/setup_microenv_eval.sh
bash scripts/download_microvla.sh
GPU=0 MAX_LAYOUTS=1 NUM_TRIALS=1 MAX_STEPS=8 bash scripts/run_microenv_openpi_eval_layouts.sh
```

To run the full evaluation from the same directory, use:

```bash
GPU=0 bash scripts/run_microenv_openpi_eval_layouts.sh
```

The full evaluation runs 10 episodes in each of 15 layouts, with randomized start and goal positions and a limit of 500 steps per episode. The script loads weights from `code/checkpoints/microvla/`. Set `CHECKPOINT_DIR` to use a different checkpoint.

Results are written to a run directory under `code/VLA/pi/experiments/logs/microenv_openpi_multi/`. Set `OUTPUT_ROOT` to choose another location. Each run produces `eval_rollouts.csv`, `eval_summary.csv`, and `eval_report.md`. Each episode produces an MP4 video and a JSON trajectory containing positions, velocities, states, actions, and rewards. Video filenames identify the layout, episode, and outcome. For the full evaluation, success rate is the number of successful episodes divided by 10 per layout or by 150 overall.

## 4. Train and evaluate your own model

### Step 1. Train the PPO teacher

From `code/RL/`, run the trainer with your chosen layouts, training budget, and seed.

```bash
python train_ppo_torch_vessel_no_progress_reward.py \
  --mode mixed --total-timesteps 100000000 --seed 42 \
  --device cuda:0 --save-dir /path/to/ppo-run
```

### Step 2. Collect expert demonstrations

From `code/RL/`, pass the PPO checkpoint from step 1 to the collector. Record the checkpoint, collection settings, and number of successful episodes alongside the dataset.

```bash
python collect_ppo_dataset.py \
  --checkpoint /path/to/ppo-model.zip \
  --output-dir /path/to/ppo-demos \
  --successful-episodes-per-layout 100 --GPU 0
```

### Step 3. Fine-tune a VLA model

Fine-tuning MicroVLA to the released 3,000-step checkpoint took about 11.5 hours on eight NVIDIA RTX 3090 GPUs.

Choose the model and prepare the demonstrations collected in step 2. Set the dataset and base-weight paths, GPU selection, training budget, and output directory before launching. Data conversion and training commands are provided in the [training guide](code/README.md).

| Model | Data preparation | Training entry point and settings |
| --- | --- | --- |
| OpenVLA-L1 | Convert PPO demonstrations with the OpenVLA converter. | `code/VLA/OpenVLA/MicroEnv/scripts/train_openvla_microenv.sh` with `USE_L1_REGRESSION=True` and `USE_DIFFUSION=False` |
| OpenVLA-diffusion | Use the same converted demonstrations. | Same launcher with `USE_L1_REGRESSION=False` and `USE_DIFFUSION=True` |
| MicroVLA | Convert to LeRobot format and compute normalization statistics. | `code/VLA/pi/train_microenv.sh` with the `pi05_microenv_lora` configuration |

### Step 4. Evaluate your trained MicroVLA checkpoint

Select a checkpoint saved in step 3. Replace `RUN_NAME` with your training experiment name and `STEP` with a saved training step. From the package root, run:

```bash
CHECKPOINT_DIR="$PWD/code/VLA/pi/checkpoints/pi05_microenv_lora/RUN_NAME/STEP" \
GPU=0 bash code/VLA/pi/scripts/run_microenv_openpi_eval_layouts.sh
```

This evaluates your checkpoint across the same 15 layouts and writes the outputs described in section 3. The single-layout launcher is `code/VLA/pi/scripts/run_microenv_openpi_eval.sh`. Model inference and the simulation loop are implemented in `code/VLA/pi/examples/microenv/run_microenv_eval.py`.

## Software license

The original MicroVLA source code is available under the [MIT License](LICENSE), an [OSI-approved open source license](https://opensource.org/license/mit). You may use, modify, and distribute the code for research or commercial purposes, provided you retain the copyright and permission notices in copies or substantial portions of the software.

Third-party components retain their respective licenses. The MIT grant covers the original software only and excludes model weights, figure data, videos, and ethics documents.
