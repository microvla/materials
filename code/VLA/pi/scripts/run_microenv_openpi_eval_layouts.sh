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

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

EVAL_SCRIPT="${EVAL_SCRIPT:-${SCRIPT_DIR}/run_microenv_openpi_eval.sh}"
LAYOUT_DIR="${LAYOUT_DIR:-${REPO_ROOT}/../../MicroEnv/MicroEnv/branch_layouts}"
LAYOUT_GLOB="${LAYOUT_GLOB:-*.json}"
BRANCH_LAYOUTS_RAW="${BRANCH_LAYOUTS:-${LAYOUTS:-${BRANCH_LAYOUT:-}}}"

GPU="${GPU:-0}"
CONFIG_NAME="${CONFIG_NAME:-pi05_microenv_lora}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-${REPO_ROOT}/../../checkpoints/microvla}"
NUM_TRIALS="${NUM_TRIALS:-10}"
MAX_STEPS="${MAX_STEPS:-500}"
NUM_OPEN_LOOP_STEPS="${NUM_OPEN_LOOP_STEPS:-8}"
SAMPLE_STEPS="${SAMPLE_STEPS:-10}"
SEED="${SEED:-0}"
SAVE_VIDEO="${SAVE_VIDEO:-true}"
SAVE_TRAJECTORY_JSON="${SAVE_TRAJECTORY_JSON:-true}"
RANDOMIZE_START="${RANDOMIZE_START:-true}"
RANDOMIZE_GOAL="${RANDOMIZE_GOAL:-true}"
FAIL_FAST="${FAIL_FAST:-true}"
MAX_LAYOUTS="${MAX_LAYOUTS:-15}"
PYTHON="${PYTHON:-python}"

RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
OUTPUT_ROOT="${OUTPUT_ROOT:-experiments/logs/microenv_openpi_multi/${RUN_ID}}"
EPISODE_CSV="${EPISODE_CSV:-${OUTPUT_ROOT}/eval_rollouts.csv}"
SUMMARY_CSV="${SUMMARY_CSV:-${OUTPUT_ROOT}/eval_summary.csv}"
REPORT_MD="${REPORT_MD:-${OUTPUT_ROOT}/eval_report.md}"
EVAL_START_TIME="${EVAL_START_TIME:-$(date '+%Y-%m-%d %H:%M:%S %z')}"
EVAL_START_EPOCH="$(date +%s)"

mkdir -p "${OUTPUT_ROOT}"

layout_list=()
if [[ -n "${BRANCH_LAYOUTS_RAW}" ]]; then
  normalized_layouts="${BRANCH_LAYOUTS_RAW//,/ }"
  read -r -a layout_list <<< "${normalized_layouts}"
else
  if [[ ! -d "${LAYOUT_DIR}" ]]; then
    echo "[error] layout dir does not exist: ${LAYOUT_DIR}" >&2
    exit 1
  fi
  while IFS= read -r layout_path; do
    layout_name="$(basename "${layout_path}" .json)"
    if [[ "${layout_name}" == _* || "${layout_name}" == .* ]]; then
      echo "[skip] non-layout JSON: ${layout_name}"
      continue
    fi
    layout_list+=("${layout_name}")
  done < <(find "${LAYOUT_DIR}" -maxdepth 1 -type f -name "${LAYOUT_GLOB}" | sort)
fi

if [[ "${MAX_LAYOUTS}" =~ ^[0-9]+$ ]] && (( MAX_LAYOUTS > 0 )) && (( ${#layout_list[@]} > MAX_LAYOUTS )); then
  layout_list=("${layout_list[@]:0:MAX_LAYOUTS}")
fi

if (( ${#layout_list[@]} == 0 )); then
  echo "[error] no branch layouts selected." >&2
  echo "[hint] set BRANCH_LAYOUTS=\"08_offset_y_clean 09_simple_angular_mesh\" or adjust LAYOUT_DIR/LAYOUT_GLOB." >&2
  exit 1
fi

echo "[run] OpenPI MicroEnv multi-layout eval"
echo "[run] checkpoint: ${CHECKPOINT_DIR}"
echo "[run] layouts (${#layout_list[@]}): ${layout_list[*]}"
echo "[run] trials per layout: ${NUM_TRIALS}"
echo "[run] output root: ${OUTPUT_ROOT}"
echo "[run] rollout csv: ${EPISODE_CSV}"
echo "[run] summary csv: ${SUMMARY_CSV}"
echo "[run] report: ${REPORT_MD}"

append_missing_summary() {
  local layout="$1"
  local exit_code="$2"

  "${PYTHON}" - "$SUMMARY_CSV" "$RUN_ID" "$CHECKPOINT_DIR" "$CONFIG_NAME" "$layout" "$NUM_TRIALS" "$exit_code" <<'PY'
import csv
import sys
from pathlib import Path

summary_csv = Path(sys.argv[1])
row = {
    "multi_eval_run_id": sys.argv[2],
    "checkpoint_dir": sys.argv[3],
    "config_name": sys.argv[4],
    "branch_layout": sys.argv[5],
    "num_trials": int(sys.argv[6]),
    "total_successes": "",
    "success_rate": "",
    "status": "failed",
    "exit_code": int(sys.argv[7]),
    "summary_json": "",
}
fieldnames = list(row.keys())
summary_csv.parent.mkdir(parents=True, exist_ok=True)
write_header = not summary_csv.exists() or summary_csv.stat().st_size == 0
with summary_csv.open("a", encoding="utf-8", newline="") as fp:
    writer = csv.DictWriter(fp, fieldnames=fieldnames)
    if write_header:
        writer.writeheader()
    writer.writerow(row)
PY
}

append_summary_json() {
  local summary_json="$1"
  local layout="$2"
  local exit_code="$3"

  "${PYTHON}" - "$summary_json" "$EPISODE_CSV" "$SUMMARY_CSV" "$RUN_ID" "$layout" "$exit_code" <<'PY'
import csv
import json
import sys
from pathlib import Path

summary_path = Path(sys.argv[1])
episode_csv = Path(sys.argv[2])
summary_csv = Path(sys.argv[3])
multi_eval_run_id = sys.argv[4]
requested_layout = sys.argv[5]
exit_code = int(sys.argv[6])

summary = json.loads(summary_path.read_text(encoding="utf-8"))
episodes = summary.get("episodes", [])
checkpoint = summary.get("checkpoint", "")
config_name = summary.get("config_name", "")
branch_layout = summary.get("branch_layout", requested_layout)
run_id = summary.get("run_id", "")

episode_fields = [
    "multi_eval_run_id",
    "eval_run_id",
    "checkpoint_dir",
    "config_name",
    "branch_layout",
    "episode",
    "seed",
    "success",
    "steps",
    "final_distance_to_goal",
    "video_path",
    "trajectory_path",
    "summary_json",
]
episode_csv.parent.mkdir(parents=True, exist_ok=True)
write_episode_header = not episode_csv.exists() or episode_csv.stat().st_size == 0
with episode_csv.open("a", encoding="utf-8", newline="") as fp:
    writer = csv.DictWriter(fp, fieldnames=episode_fields, extrasaction="ignore")
    if write_episode_header:
        writer.writeheader()
    for episode in episodes:
        writer.writerow(
            {
                "multi_eval_run_id": multi_eval_run_id,
                "eval_run_id": run_id,
                "checkpoint_dir": checkpoint,
                "config_name": config_name,
                "branch_layout": branch_layout,
                "episode": episode.get("episode", ""),
                "seed": episode.get("seed", ""),
                "success": int(bool(episode.get("success", False))),
                "steps": episode.get("steps", ""),
                "final_distance_to_goal": episode.get("final_distance_to_goal", ""),
                "video_path": episode.get("video_path", ""),
                "trajectory_path": episode.get("trajectory_path", ""),
                "summary_json": str(summary_path),
            }
        )

summary_fields = [
    "multi_eval_run_id",
    "checkpoint_dir",
    "config_name",
    "branch_layout",
    "num_trials",
    "total_successes",
    "success_rate",
    "status",
    "exit_code",
    "summary_json",
]
summary_row = {
    "multi_eval_run_id": multi_eval_run_id,
    "checkpoint_dir": checkpoint,
    "config_name": config_name,
    "branch_layout": branch_layout,
    "num_trials": summary.get("num_trials", len(episodes)),
    "total_successes": summary.get("total_successes", sum(int(bool(ep.get("success", False))) for ep in episodes)),
    "success_rate": summary.get("success_rate", ""),
    "status": "ok" if exit_code == 0 else "failed_with_summary",
    "exit_code": exit_code,
    "summary_json": str(summary_path),
}
write_summary_header = not summary_csv.exists() or summary_csv.stat().st_size == 0
with summary_csv.open("a", encoding="utf-8", newline="") as fp:
    writer = csv.DictWriter(fp, fieldnames=summary_fields)
    if write_summary_header:
        writer.writeheader()
    writer.writerow(summary_row)
PY
}

write_report() {
  local failures_count="$1"
  local eval_end_time
  local eval_end_epoch
  eval_end_time="$(date '+%Y-%m-%d %H:%M:%S %z')"
  eval_end_epoch="$(date +%s)"

  "${PYTHON}" - \
    "$SUMMARY_CSV" \
    "$EPISODE_CSV" \
    "$REPORT_MD" \
    "$RUN_ID" \
    "$CHECKPOINT_DIR" \
    "$CONFIG_NAME" \
    "$NUM_TRIALS" \
    "$EVAL_START_TIME" \
    "$eval_end_time" \
    "$EVAL_START_EPOCH" \
    "$eval_end_epoch" \
    "$failures_count" <<'PY'
import csv
import math
import sys
from pathlib import Path

summary_csv = Path(sys.argv[1])
episode_csv = Path(sys.argv[2])
report_md = Path(sys.argv[3])
run_id = sys.argv[4]
checkpoint_dir = sys.argv[5]
config_name = sys.argv[6]
num_trials = sys.argv[7]
start_time = sys.argv[8]
end_time = sys.argv[9]
start_epoch = int(sys.argv[10])
end_epoch = int(sys.argv[11])
failures = int(sys.argv[12])


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


def fmt_duration(seconds: int) -> str:
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes}m {secs}s"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def fmt_rate(value: str) -> str:
    try:
        rate = float(value)
    except (TypeError, ValueError):
        return ""
    if math.isnan(rate):
        return ""
    return f"{rate:.4f} ({rate * 100:.1f}%)"


def cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


summary_rows = read_rows(summary_csv)
episode_rows = read_rows(episode_csv)
failed_rows = [row for row in episode_rows if str(row.get("success", "")).strip().lower() in {"0", "false"}]

lines = [
    "# OpenPI MicroEnv Eval Report",
    "",
    "## Run",
    "",
    f"- Run ID: `{run_id}`",
    f"- Config: `{config_name}`",
    f"- Checkpoint: `{checkpoint_dir}`",
    f"- Trials per layout: `{num_trials}`",
    f"- Start time: `{start_time}`",
    f"- End time: `{end_time}`",
    f"- Duration: `{fmt_duration(end_epoch - start_epoch)}`",
    f"- Layout failures: `{failures}`",
    f"- Summary CSV: `{summary_csv}`",
    f"- Rollout CSV: `{episode_csv}`",
    "",
    "## Success Rate By Layout",
    "",
]

if summary_rows:
    lines.extend(
        [
            "| Layout | Status | Successes | Episodes | Success Rate | Summary JSON |",
            "| --- | --- | ---: | ---: | ---: | --- |",
        ]
    )
    for row in summary_rows:
        layout = row.get("branch_layout", "")
        status = row.get("status", "")
        successes = row.get("total_successes", "")
        episodes = row.get("num_trials", "")
        rate = fmt_rate(row.get("success_rate", ""))
        summary_json = row.get("summary_json", "")
        lines.append(
            f"| `{cell(layout)}` | `{cell(status)}` | {cell(successes)} | {cell(episodes)} | {cell(rate)} | `{cell(summary_json)}` |"
        )
else:
    lines.append("_No summary rows were written._")

lines.extend(["", "## Failed Rollouts", ""])

if failed_rows:
    lines.extend(
        [
            "| Layout | Episode | Seed | Steps | Final Distance | Trajectory | Video |",
            "| --- | ---: | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for row in failed_rows:
        layout = row.get("branch_layout", "")
        episode = row.get("episode", "")
        seed = row.get("seed", "")
        steps = row.get("steps", "")
        distance = row.get("final_distance_to_goal", "")
        trajectory = row.get("trajectory_path", "")
        video = row.get("video_path", "")
        lines.append(
            f"| `{cell(layout)}` | {cell(episode)} | {cell(seed)} | {cell(steps)} | {cell(distance)} | `{cell(trajectory)}` | `{cell(video)}` |"
        )
else:
    lines.append("_No failed rollouts recorded._")

report_md.parent.mkdir(parents=True, exist_ok=True)
report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"[saved] report={report_md}")
PY
}

failures=0
for idx in "${!layout_list[@]}"; do
  layout="${layout_list[$idx]}"
  layout_seed=$((SEED + idx * NUM_TRIALS))
  layout_log_dir="${OUTPUT_ROOT}/logs/${layout}"
  layout_rollout_dir="${OUTPUT_ROOT}/rollouts/${layout}"
  layout_stdout="${OUTPUT_ROOT}/${layout}.stdout.log"
  mkdir -p "${layout_log_dir}" "${layout_rollout_dir}"

  echo
  echo "[eval] $((idx + 1))/${#layout_list[@]} layout=${layout} seed=${layout_seed}"

  set +e
  env \
    GPU="${GPU}" \
    CONFIG_NAME="${CONFIG_NAME}" \
    CHECKPOINT_DIR="${CHECKPOINT_DIR}" \
    BRANCH_LAYOUT="${layout}" \
    NUM_TRIALS="${NUM_TRIALS}" \
    MAX_STEPS="${MAX_STEPS}" \
    NUM_OPEN_LOOP_STEPS="${NUM_OPEN_LOOP_STEPS}" \
    SAMPLE_STEPS="${SAMPLE_STEPS}" \
    SEED="${layout_seed}" \
    LOCAL_LOG_DIR="${layout_log_dir}" \
    ROLLOUT_DIR="${layout_rollout_dir}" \
    SAVE_VIDEO="${SAVE_VIDEO}" \
    SAVE_TRAJECTORY_JSON="${SAVE_TRAJECTORY_JSON}" \
    RANDOMIZE_START="${RANDOMIZE_START}" \
    RANDOMIZE_GOAL="${RANDOMIZE_GOAL}" \
    bash "${EVAL_SCRIPT}" 2>&1 | tee "${layout_stdout}"
  exit_code=${PIPESTATUS[0]}
  set -e

  summary_json="$(find "${layout_log_dir}" -maxdepth 1 -type f -name 'EVAL-openpi-microenv-*--summary.json' | sort | tail -n 1 || true)"
  if [[ -n "${summary_json}" && -f "${summary_json}" ]]; then
    append_summary_json "${summary_json}" "${layout}" "${exit_code}"
    echo "[saved] appended layout=${layout} summary=${summary_json}"
  else
    append_missing_summary "${layout}" "${exit_code}"
    echo "[warn] no summary JSON found for layout=${layout}; stdout=${layout_stdout}" >&2
  fi

  if (( exit_code != 0 )); then
    failures=$((failures + 1))
    echo "[error] eval failed for layout=${layout} exit_code=${exit_code}" >&2
    if [[ "${FAIL_FAST}" == "true" || "${FAIL_FAST}" == "1" ]]; then
      write_report "${failures}"
      exit "${exit_code}"
    fi
  fi
done

write_report "${failures}"

echo
echo "[done] evaluated ${#layout_list[@]} layout(s), failures=${failures}"
echo "[done] rollout csv: ${EPISODE_CSV}"
echo "[done] summary csv: ${SUMMARY_CSV}"
echo "[done] report: ${REPORT_MD}"

if (( failures > 0 )); then
  exit 1
fi
