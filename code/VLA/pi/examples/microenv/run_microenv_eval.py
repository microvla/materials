"""Evaluate a MicroVLA checkpoint in the bundled MicroENV simulator."""

from __future__ import annotations

from collections import deque
import dataclasses
import datetime as dt
import json
import logging
import os
from pathlib import Path
import sys
from typing import Any

import imageio
import numpy as np
from PIL import Image
import torch
import tqdm
import tyro

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")

SOURCE_ROOT = Path(__file__).resolve().parents[4]
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from MicroEnv.MicroEnv.load_vessel_branches import get_branch_layout, list_branch_layouts
from MicroEnv.MicroEnv.torch_vessel_env import TorchVesselBatchEnv
from MicroEnv.MicroEnv.vessel_train_cfg import VesselTrainConfig
try:
    from MicroEnv.MicroEnv.vla_renderer import render_vla_env_frame
except Exception:  # pragma: no cover - compatibility for renderer refactors.
    render_vla_env_frame = None

# Work around an import-order segfault observed in this uv environment when
# training.config is imported before training.data_loader.
import openpi.training.data_loader as _openpi_data_loader  # noqa: F401
from openpi.policies import policy_config
from openpi.training import config as train_config


LOGGER = logging.getLogger(__name__)

DEFAULT_CHECKPOINT = SOURCE_ROOT / "checkpoints/microvla"
DEFAULT_TASK = "Move the blue agent to the yellow goal dot through the vessel."


@dataclasses.dataclass
class EvalConfig:
    config_name: str = "pi05_microenv_lora"
    checkpoint_dir: Path = DEFAULT_CHECKPOINT
    task_description: str = DEFAULT_TASK
    branch_layout: str | Path = "08_offset_y_clean"

    num_trials: int = 20
    max_steps: int | None = 500
    num_open_loop_steps: int = 8
    seed: int = 0

    env_img_res: int = 224
    render_img_res: int = 512
    render_background: str = VesselTrainConfig.Env.background
    randomize_start: bool = True
    randomize_goal: bool = True
    clot_event: bool = False

    sample_steps: int = 10
    local_log_dir: Path = Path("experiments/logs/microenv_openpi")
    rollout_dir: Path = Path("rollouts/microenv_openpi")
    save_video: bool = True
    save_trajectory_json: bool = True
    video_fps: int = 30


def instruction_for_layout(instruction: str, layout: str | Path) -> str:
    """Match collect_ppo_dataset_v2.py's per-layout prompt convention."""
    vessel_name = Path(str(layout)).stem
    instruction = instruction.strip()
    suffix = f"Vessel name: {vessel_name}."
    if vessel_name in instruction:
        return instruction
    return f"{instruction} {suffix}" if instruction else suffix


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler()],
        force=True,
    )


def _validate_config(cfg: EvalConfig) -> None:
    if not SOURCE_ROOT.exists():
        raise FileNotFoundError(f"Simulation source directory not found: {SOURCE_ROOT}")
    if not cfg.checkpoint_dir.exists():
        raise FileNotFoundError(f"OpenPI checkpoint not found: {cfg.checkpoint_dir}")
    if cfg.num_trials <= 0:
        raise ValueError("num_trials must be positive")
    if cfg.num_open_loop_steps <= 0:
        raise ValueError("num_open_loop_steps must be positive")
    try:
        get_branch_layout(cfg.branch_layout)
    except ValueError as exc:
        available = ", ".join(list_branch_layouts())
        raise ValueError(f"{exc}\nAvailable branch layouts: {available}") from exc


def _make_env(cfg: EvalConfig, seed: int) -> TorchVesselBatchEnv:
    env_defaults = VesselTrainConfig.Env
    episode_seconds = env_defaults.episode_seconds
    if cfg.max_steps is not None:
        episode_seconds = float(cfg.max_steps) * env_defaults.sim_dt * env_defaults.decimation

    return TorchVesselBatchEnv(
        num_envs=1,
        device="cpu",
        seed=seed,
        episode_seconds=episode_seconds,
        sim_dt=env_defaults.sim_dt,
        decimation=env_defaults.decimation,
        step_scale=env_defaults.step_scale,
        action_noise_std=env_defaults.action_noise_std,
        drift_gain=env_defaults.drift_gain,
        inertia_decay=env_defaults.inertia_decay,
        max_speed=env_defaults.max_speed,
        wall_margin=env_defaults.wall_margin,
        agent_radius=env_defaults.agent_radius,
        clot_event=cfg.clot_event,
        clot_probability=env_defaults.clot_probability,
        clot_randomize_on_reset=env_defaults.clot_randomize_on_reset,
        clot_region=env_defaults.clot_region,
        clot_length_range=env_defaults.clot_length_range,
        clot_branch_randomize=env_defaults.clot_branch_randomize,
        clot_radius_factor=env_defaults.clot_radius_factor,
        branches=get_branch_layout(cfg.branch_layout),
        start=env_defaults.start,
        goal=env_defaults.goal,
        randomize_start=cfg.randomize_start,
        randomize_goal=cfg.randomize_goal,
        min_clot_distance=env_defaults.min_clot_distance,
        goal_radius=env_defaults.goal_radius,
    )


def _as_rgb_uint8(frame: np.ndarray) -> np.ndarray:
    frame = np.asarray(frame)
    if frame.ndim == 2:
        frame = np.repeat(frame[..., None], 3, axis=-1)
    if frame.shape[-1] == 4:
        frame = frame[..., :3]
    if np.issubdtype(frame.dtype, np.floating):
        frame = np.clip(frame, 0.0, 1.0) * 255.0
    return np.ascontiguousarray(frame.astype(np.uint8), dtype=np.uint8)


def _render_frame(env: TorchVesselBatchEnv, image_size: int, background: str) -> np.ndarray:
    if render_vla_env_frame is not None:
        try:
            return _as_rgb_uint8(
                render_vla_env_frame(env, env_id=0, image_size=image_size, background=background)
            )
        except Exception as exc:
            LOGGER.warning("render_vla_env_frame failed; falling back to env renderer: %s", exc)

    if hasattr(env, "render_rgb"):
        return _as_rgb_uint8(env.render_rgb(env_id=0, image_size=(image_size, image_size), background=background))

    if hasattr(env, "render"):
        render = getattr(env, "render")
        for kwargs in (
            {"mode": "rgb_array", "image_size": image_size, "env_id": 0},
            {"mode": "rgb_array"},
            {},
        ):
            try:
                return _as_rgb_uint8(render(**kwargs))
            except TypeError:
                continue

    raise RuntimeError("No compatible MicroEnv RGB renderer is available.")


def _prepare_observation(cfg: EvalConfig, env: TorchVesselBatchEnv) -> tuple[dict[str, Any], np.ndarray, dict[str, Any]]:
    task_description = instruction_for_layout(cfg.task_description, cfg.branch_layout)
    policy_img = _render_frame(env, cfg.env_img_res, cfg.render_background)
    if policy_img.shape[:2] != (cfg.env_img_res, cfg.env_img_res):
        policy_img = np.asarray(
            Image.fromarray(policy_img).resize((cfg.env_img_res, cfg.env_img_res), resample=Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )
    replay_img = _render_frame(env, cfg.render_img_res, cfg.render_background)

    zero_goal_delta = torch.zeros_like(env.goal - env.pos)
    proprio = torch.cat([env.pos, env.velocity, zero_goal_delta], dim=1)
    state = proprio[0].detach().cpu().numpy().astype(np.float32)
    position = env.pos[0].detach().cpu().numpy().astype(np.float32)
    velocity = env.velocity[0].detach().cpu().numpy().astype(np.float32)
    observation = {
        "observation/image": policy_img,
        "observation/state": state,
        "prompt": task_description,
    }
    obs_info = {
        "position": position,
        "velocity": velocity,
        "state": state,
    }
    return observation, replay_img, obs_info


def _process_action(action: np.ndarray) -> np.ndarray:
    action = np.asarray(action, dtype=np.float32).reshape(-1)
    if action.shape[0] < 2:
        raise ValueError(f"Expected at least 2 action values, got shape {action.shape}")
    return np.clip(action[:2], -1.0, 1.0).astype(np.float32)


def _rollout_date_dir() -> str:
    return dt.datetime.now().strftime("%y%m%d")


def _safe_layout_name(layout: str | Path) -> str:
    name = Path(str(layout)).stem
    return "".join(char if char.isalnum() or char in "._-" else "_" for char in name)


def _rollout_status_name(success: bool) -> str:
    return "success" if success else "False"


def _save_video(cfg: EvalConfig, replay_images: list[np.ndarray], episode_idx: int, success: bool, run_id: str) -> str | None:
    if not cfg.save_video or not replay_images:
        return None
    date_dir = _rollout_date_dir()
    output_dir = cfg.rollout_dir / date_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    layout_name = _safe_layout_name(cfg.branch_layout)
    status_name = _rollout_status_name(success)
    path = output_dir / f"{run_id}--layout={layout_name}--episode={episode_idx:03d}--{status_name}.mp4"
    with imageio.get_writer(path, fps=cfg.video_fps) as writer:
        for image in replay_images:
            writer.append_data(image)
    return str(path)


def _save_trajectory(cfg: EvalConfig, trajectory: list[dict[str, Any]], episode_idx: int, success: bool, run_id: str) -> str | None:
    if not cfg.save_trajectory_json:
        return None
    date_dir = _rollout_date_dir()
    output_dir = cfg.rollout_dir / date_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    layout_name = _safe_layout_name(cfg.branch_layout)
    status_name = _rollout_status_name(success)
    path = output_dir / f"{run_id}--layout={layout_name}--episode={episode_idx:03d}--{status_name}.json"
    path.write_text(json.dumps(trajectory, indent=2), encoding="utf-8")
    return str(path)


def _run_episode(cfg: EvalConfig, env: TorchVesselBatchEnv, policy, log_file) -> tuple[bool, list[np.ndarray], list[dict[str, Any]], dict[str, Any]]:
    env.reset()
    if cfg.num_open_loop_steps > int(policy.metadata.get("action_horizon", cfg.num_open_loop_steps)):
        LOGGER.warning("Policy metadata does not expose action_horizon; using configured open-loop steps.")

    action_queue: deque[np.ndarray] = deque()
    replay_images: list[np.ndarray] = []
    trajectory: list[dict[str, Any]] = []
    last_info: dict[str, Any] = {}
    success = False

    for step in range(env.max_steps):
        observation, replay_img, obs_info = _prepare_observation(cfg, env)
        replay_images.append(replay_img)

        if not action_queue:
            output = policy.infer(observation)
            actions = np.asarray(output["actions"], dtype=np.float32)
            if actions.ndim == 1:
                actions = actions.reshape(1, -1)
            action_queue.extend(actions[: cfg.num_open_loop_steps])

        action = _process_action(action_queue.popleft())
        action_t = torch.as_tensor(action[None, :], device=env.device, dtype=torch.float32)
        _, reward, terminated, truncated, info = env.step(action_t)
        reward_value = float(reward[0].item())
        terminated_value = bool(terminated[0].item())
        truncated_value = bool(truncated[0].item())
        last_info = {
            "distance_to_goal": float(info["distance_to_goal"][0].item()),
            "clearance": float(info["clearance"][0].item()),
            "clot_on": bool(info["clot_on"][0].item()),
        }

        trajectory.append(
            {
                "step": step,
                "position": np.asarray(obs_info["position"]).tolist(),
                "velocity": np.asarray(obs_info["velocity"]).tolist(),
                "state": np.asarray(obs_info["state"]).tolist(),
                "action": action.tolist(),
                "reward": reward_value,
                "terminated": terminated_value,
                "truncated": truncated_value,
                "distance_to_goal": last_info["distance_to_goal"],
                "clearance": last_info["clearance"],
                "clot_on": last_info["clot_on"],
            }
        )

        if terminated_value or truncated_value:
            success = terminated_value
            _, replay_img, _ = _prepare_observation(cfg, env)
            replay_images.append(replay_img)
            break

    return success, replay_images, trajectory, last_info


def _log(message: str, log_file) -> None:
    LOGGER.info(message)
    log_file.write(message + "\n")
    log_file.flush()


def main(cfg: EvalConfig) -> float:
    _setup_logging()
    _validate_config(cfg)

    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    run_id = f"EVAL-openpi-microenv-{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    cfg.local_log_dir.mkdir(parents=True, exist_ok=True)
    log_path = cfg.local_log_dir / f"{run_id}.txt"

    LOGGER.info("Loading OpenPI policy from %s", cfg.checkpoint_dir)
    pi_cfg = train_config.get_config(cfg.config_name)
    task_description = instruction_for_layout(cfg.task_description, cfg.branch_layout)
    policy = policy_config.create_trained_policy(
        pi_cfg,
        cfg.checkpoint_dir,
        default_prompt=task_description,
        sample_kwargs={"num_steps": cfg.sample_steps},
    )

    total_successes = 0
    episode_results: list[dict[str, Any]] = []
    with log_path.open("w", encoding="utf-8") as log_file:
        _log(f"Checkpoint: {cfg.checkpoint_dir}", log_file)
        _log(f"Config: {cfg.config_name}", log_file)
        _log(f"Branch layout: {cfg.branch_layout}", log_file)
        _log(f"Task: {task_description}", log_file)
        _log(f"Trials: {cfg.num_trials}", log_file)
        _log(f"Open-loop steps: {cfg.num_open_loop_steps}", log_file)
        _log(f"Sample steps: {cfg.sample_steps}", log_file)

        for episode_idx in tqdm.tqdm(range(cfg.num_trials), desc="Evaluating"):
            episode_seed = cfg.seed + episode_idx
            env = _make_env(cfg, episode_seed)
            _log(f"\nStarting episode {episode_idx + 1}/{cfg.num_trials} seed={episode_seed}", log_file)

            try:
                success, replay_images, trajectory, last_info = _run_episode(cfg, env, policy, log_file)
            except Exception as exc:
                LOGGER.exception("Episode failed")
                _log(f"Episode error: {exc}", log_file)
                success, replay_images, trajectory, last_info = False, [], [], {}

            total_successes += int(success)
            success_rate = total_successes / float(episode_idx + 1)
            video_path = _save_video(cfg, replay_images, episode_idx + 1, success, run_id)
            traj_path = _save_trajectory(cfg, trajectory, episode_idx + 1, success, run_id)

            result = {
                "episode": episode_idx + 1,
                "seed": episode_seed,
                "success": success,
                "steps": len(trajectory),
                "final_distance_to_goal": float(last_info.get("distance_to_goal", np.nan)),
                "video_path": video_path,
                "trajectory_path": traj_path,
            }
            episode_results.append(result)

            _log(f"Success: {success}", log_file)
            _log(f"Steps: {len(trajectory)}", log_file)
            _log(f"Final distance_to_goal: {result['final_distance_to_goal']:.4f}", log_file)
            if video_path:
                _log(f"Saved rollout MP4: {video_path}", log_file)
            if traj_path:
                _log(f"Saved trajectory JSON: {traj_path}", log_file)
            _log(f"Running success rate: {success_rate:.4f} ({success_rate * 100:.1f}%)", log_file)

        final_success_rate = total_successes / float(cfg.num_trials)
        summary = {
            "run_id": run_id,
            "checkpoint": str(cfg.checkpoint_dir),
            "config_name": cfg.config_name,
            "branch_layout": str(cfg.branch_layout),
            "task_description": task_description,
            "base_task_description": cfg.task_description,
            "num_trials": cfg.num_trials,
            "num_open_loop_steps": cfg.num_open_loop_steps,
            "sample_steps": cfg.sample_steps,
            "total_successes": total_successes,
            "success_rate": final_success_rate,
            "episodes": episode_results,
        }
        summary_path = cfg.local_log_dir / f"{run_id}--summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        _log("\nFinal results:", log_file)
        _log(f"Total episodes: {cfg.num_trials}", log_file)
        _log(f"Total successes: {total_successes}", log_file)
        _log(f"Overall success rate: {final_success_rate:.4f} ({final_success_rate * 100:.1f}%)", log_file)
        _log(f"Saved summary JSON: {summary_path}", log_file)

    return final_success_rate


if __name__ == "__main__":
    tyro.cli(main)
