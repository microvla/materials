#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
"$PYTHON" - "${CHECKPOINT_DIR:-$ROOT/../../checkpoints/microvla}" <<'PYTHON'
import sys
from huggingface_hub import snapshot_download
snapshot_download("microvla/microvla-weights", local_dir=sys.argv[1], allow_patterns=["params/**", "assets/**", "README.md"])
print("MicroVLA ready:", sys.argv[1])
PYTHON
