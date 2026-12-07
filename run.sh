#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .cache
exec 9>.cache/rehearsal.lock
flock -n 9 || { echo "Another rehearsal is active" >&2; exit 1; }
export CUDA_VISIBLE_DEVICES=${GPU_ID:-0} HF_HOME="$PWD/.cache/hf" PIP_CACHE_DIR="$PWD/.cache/pip"
py=.cache/venv/bin/python
[[ -x $py ]] || "${PYTHON:-python3}" -m venv .cache/venv
"$py" -m pip install --disable-pip-version-check -r requirements.txt
"$py" binding/prepare.py
"$py" -m rig.run
