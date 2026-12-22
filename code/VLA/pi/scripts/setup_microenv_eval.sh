#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
uv sync --locked
uv pip install --python "$ROOT/.venv/bin/python" -r requirements-eval.txt
"$ROOT/.venv/bin/python" -c 'import imageio_ffmpeg, matplotlib; print("Video encoder:", imageio_ffmpeg.get_ffmpeg_exe())'
