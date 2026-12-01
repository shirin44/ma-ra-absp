#!/usr/bin/env bash
# Run ON the GPU instance, from the repo root: installs dependencies and downloads the models.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=$(command -v python3.12 || command -v python3)
"$PY" -c 'import sys; sys.exit("Python 3.12+ is required (requirements.lock was made on 3.12)" if sys.version_info < (3,12) else 0)'
# Packages go in this folder and models in HF_HOME; aws_session.sh puts both on the same disk.
avail=$(df -Pk . | awk 'NR==2 {print int($4/1048576)}')
[ "$avail" -ge 40 ] || { echo "Only ${avail} GB free on the disk holding $PWD; at least 40 GB is needed"; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
[ -x .venv/bin/python ] || "$PY" -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements.lock
.venv/bin/pip install -q -e . --no-deps
.venv/bin/python -c 'import sys, torch; print("torch", torch.__version__, "cuda", torch.version.cuda); sys.exit(0 if torch.cuda.is_available() else "torch cannot use the GPU (check driver and torch build)")'
.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
from maraabsp.experiments.common import load_cfg
c = load_cfg()
for m in (c["decision"]["main_model"], c["compression"]["proxy_model"], c["extractor"]["encoder"]):
    print(m, snapshot_download(m, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"]))
PY
echo "SETUP OK"
