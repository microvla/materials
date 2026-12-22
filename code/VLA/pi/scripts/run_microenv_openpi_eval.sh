#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHON="${PYTHON:-${REPO_ROOT}/.venv/bin/python}"
export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}/packages/openpi-client/src:${REPO_ROOT}/../..${PYTHONPATH:+:$PYTHONPATH}"
if [[ ! -x "$PYTHON" ]]; then
  echo "Install the environment first: bash scripts/setup_microenv_eval.sh" >&2
  exit 2
fi

GPU="${GPU:-0}"
CONFIG_NAME="${CONFIG_NAME:-pi05_microenv_lora}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-${REPO_ROOT}/../../checkpoints/microvla}"
BRANCH_LAYOUT="${BRANCH_LAYOUT:-08_offset_y_clean}"
NUM_TRIALS="${NUM_TRIALS:-10}"
MAX_STEPS="${MAX_STEPS:-500}"
NUM_OPEN_LOOP_STEPS="${NUM_OPEN_LOOP_STEPS:-8}"
SAMPLE_STEPS="${SAMPLE_STEPS:-10}"
SEED="${SEED:-0}"
LOCAL_LOG_DIR="${LOCAL_LOG_DIR:-experiments/logs/microenv_openpi}"
ROLLOUT_DIR="${ROLLOUT_DIR:-rollouts/microenv_openpi}"
SAVE_VIDEO="${SAVE_VIDEO:-true}"
SAVE_TRAJECTORY_JSON="${SAVE_TRAJECTORY_JSON:-true}"
RANDOMIZE_START="${RANDOMIZE_START:-true}"
RANDOMIZE_GOAL="${RANDOMIZE_GOAL:-true}"

export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-${REPO_ROOT}/cache/lerobot}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-${REPO_ROOT}/cache}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"

flag_value() {
  local value
  value="$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')"
  [[ "${value}" == "false" || "${value}" == "0" || "${value}" == "no" ]]
}

video_flag="--cfg.save-video"
if flag_value "${SAVE_VIDEO}"; then
  video_flag="--cfg.no-save-video"
fi

trajectory_flag="--cfg.save-trajectory-json"
if flag_value "${SAVE_TRAJECTORY_JSON}"; then
  trajectory_flag="--cfg.no-save-trajectory-json"
fi

randomize_start_flag="--cfg.randomize-start"
if flag_value "${RANDOMIZE_START}"; then
  randomize_start_flag="--cfg.no-randomize-start"
fi

randomize_goal_flag="--cfg.randomize-goal"
if flag_value "${RANDOMIZE_GOAL}"; then
  randomize_goal_flag="--cfg.no-randomize-goal"
fi

run_eval() {
  local gpu="$1"
  local num_trials="$2"
  local seed="$3"
  local local_log_dir="$4"
  local rollout_dir="$5"

  CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON}" examples/microenv/run_microenv_eval.py \
    --cfg.config-name "${CONFIG_NAME}" \
    --cfg.checkpoint-dir "${CHECKPOINT_DIR}" \
    --cfg.branch-layout "${BRANCH_LAYOUT}" \
    --cfg.num-trials "${num_trials}" \
    --cfg.max-steps "${MAX_STEPS}" \
    --cfg.num-open-loop-steps "${NUM_OPEN_LOOP_STEPS}" \
    --cfg.sample-steps "${SAMPLE_STEPS}" \
    --cfg.seed "${seed}" \
    --cfg.local-log-dir "${local_log_dir}" \
    --cfg.rollout-dir "${rollout_dir}" \
    "${video_flag}" \
    "${trajectory_flag}" \
    "${randomize_start_flag}" \
    "${randomize_goal_flag}"
}

write_multi_gpu_csv() {
  local log_root="$1"
  local output_root="$2"

  "${PYTHON}" - "${log_root}" "${output_root}" <<'PY'
import csv
import json
from pathlib import Path
import sys

log_root = Path(sys.argv[1])
output_root = Path(sys.argv[2])
episode_csv = output_root / "episode_success.csv"
worker_csv = output_root / "worker_summary.csv"

summary_paths = sorted(log_root.glob("gpu_*/*--summary.json"))
if not summary_paths:
    print(f"[multi-gpu] No summary JSON files found under {log_root}; skip CSV export.")
    raise SystemExit(0)

episode_rows = []
worker_rows = []
for summary_path in summary_paths:
    gpu = summary_path.parent.name.removeprefix("gpu_")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    episodes = summary.get("episodes", [])
    total_successes = sum(int(bool(ep.get("success", False))) for ep in episodes)
    worker_rows.append(
        {
            "gpu": gpu,
            "run_id": summary.get("run_id", ""),
            "checkpoint": summary.get("checkpoint", ""),
            "branch_layout": summary.get("branch_layout", ""),
            "num_trials": summary.get("num_trials", len(episodes)),
            "total_successes": summary.get("total_successes", total_successes),
            "success_rate": summary.get(
                "success_rate", total_successes / len(episodes) if episodes else ""
            ),
            "summary_json": str(summary_path),
        }
    )
    for episode in episodes:
        episode_rows.append(
            {
                "global_episode": "",
                "gpu": gpu,
                "worker_episode": episode.get("episode", ""),
                "seed": episode.get("seed", ""),
                "success": int(bool(episode.get("success", False))),
                "success_bool": bool(episode.get("success", False)),
                "steps": episode.get("steps", ""),
                "final_distance_to_goal": episode.get("final_distance_to_goal", ""),
                "video_path": episode.get("video_path", ""),
                "trajectory_path": episode.get("trajectory_path", ""),
                "run_id": summary.get("run_id", ""),
                "summary_json": str(summary_path),
            }
        )

episode_rows.sort(
    key=lambda row: (
        int(row["seed"]) if str(row["seed"]).lstrip("-").isdigit() else 10**18,
        str(row["gpu"]),
        int(row["worker_episode"] or 0),
    )
)
for index, row in enumerate(episode_rows, start=1):
    row["global_episode"] = index

output_root.mkdir(parents=True, exist_ok=True)
episode_fields = [
    "global_episode",
    "gpu",
    "worker_episode",
    "seed",
    "success",
    "success_bool",
    "steps",
    "final_distance_to_goal",
    "video_path",
    "trajectory_path",
    "run_id",
    "summary_json",
]
with episode_csv.open("w", encoding="utf-8", newline="") as fp:
    writer = csv.DictWriter(fp, fieldnames=episode_fields)
    writer.writeheader()
    writer.writerows(episode_rows)

worker_fields = [
    "gpu",
    "run_id",
    "checkpoint",
    "branch_layout",
    "num_trials",
    "total_successes",
    "success_rate",
    "summary_json",
]
with worker_csv.open("w", encoding="utf-8", newline="") as fp:
    writer = csv.DictWriter(fp, fieldnames=worker_fields)
    writer.writeheader()
    writer.writerows(worker_rows)

total = len(episode_rows)
successes = sum(int(row["success"]) for row in episode_rows)
rate = successes / total if total else 0.0
print(f"[multi-gpu] Wrote episode CSV: {episode_csv}")
print(f"[multi-gpu] Wrote worker CSV: {worker_csv}")
print(f"[multi-gpu] Episodes={total} successes={successes} success_rate={rate:.4f}")
PY
}

IFS=',' read -r -a gpu_list <<< "${GPU}"
clean_gpus=()
for gpu in "${gpu_list[@]}"; do
  gpu="$(printf '%s' "${gpu}" | xargs)"
  if [[ -n "${gpu}" ]]; then
    clean_gpus+=("${gpu}")
  fi
done

if (( ${#clean_gpus[@]} == 0 )); then
  echo "[error] GPU is empty." >&2
  exit 1
fi

if (( ${#clean_gpus[@]} == 1 )); then
  export CUDA_VISIBLE_DEVICES="${clean_gpus[0]}"
  run_eval "${clean_gpus[0]}" "${NUM_TRIALS}" "${SEED}" "${LOCAL_LOG_DIR}" "${ROLLOUT_DIR}"
  exit $?
fi

if (( NUM_TRIALS < ${#clean_gpus[@]} )); then
  echo "[error] NUM_TRIALS=${NUM_TRIALS} is smaller than GPU count=${#clean_gpus[@]}." >&2
  exit 1
fi

MULTI_GPU_RUN_ID="${MULTI_GPU_RUN_ID:-$(date +%Y%m%d_%H%M%S)-layout_${BRANCH_LAYOUT}-trials_${NUM_TRIALS}}"
multi_log_root="${LOCAL_LOG_DIR}/${MULTI_GPU_RUN_ID}"
multi_rollout_root="${ROLLOUT_DIR}/${MULTI_GPU_RUN_ID}"
mkdir -p "${multi_log_root}" "${multi_rollout_root}"

base_trials=$((NUM_TRIALS / ${#clean_gpus[@]}))
extra_trials=$((NUM_TRIALS % ${#clean_gpus[@]}))
seed_offset=0
pids=()

echo "[multi-gpu] GPUs: ${clean_gpus[*]}"
echo "[multi-gpu] Total trials: ${NUM_TRIALS}"
echo "[multi-gpu] Logs: ${multi_log_root}"
echo "[multi-gpu] Rollouts: ${multi_rollout_root}"

for index in "${!clean_gpus[@]}"; do
  gpu="${clean_gpus[$index]}"
  trials="${base_trials}"
  if (( index < extra_trials )); then
    trials=$((trials + 1))
  fi
  worker_seed=$((SEED + seed_offset))
  worker_log_dir="${multi_log_root}/gpu_${gpu}"
  worker_rollout_dir="${multi_rollout_root}/gpu_${gpu}"
  mkdir -p "${worker_log_dir}" "${worker_rollout_dir}"

  echo "[multi-gpu] GPU ${gpu}: trials=${trials}, seed=${worker_seed}, trial_range=${seed_offset}..$((seed_offset + trials - 1))"
  run_eval "${gpu}" "${trials}" "${worker_seed}" "${worker_log_dir}" "${worker_rollout_dir}" >"${worker_log_dir}/stdout.log" 2>"${worker_log_dir}/stderr.log" &
  pids+=("$!")
  seed_offset=$((seed_offset + trials))
done

status=0
for index in "${!pids[@]}"; do
  gpu="${clean_gpus[$index]}"
  if wait "${pids[$index]}"; then
    echo "[multi-gpu] GPU ${gpu}: done"
  else
    worker_status=$?
    echo "[multi-gpu] GPU ${gpu}: failed with exit code ${worker_status}" >&2
    status=1
  fi
done

write_multi_gpu_csv "${multi_log_root}" "${multi_rollout_root}"

exit "${status}"
