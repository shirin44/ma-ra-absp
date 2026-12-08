#!/usr/bin/env bash
# Run ON the GPU instance after setup_aws.sh: a separate environment for the official LongLLMLingua (study 5 only).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=$(command -v python3.12 || command -v python3)
[ -x .venv_lll/bin/python ] || "$PY" -m venv .venv_lll
.venv_lll/bin/pip install -q --upgrade pip
.venv_lll/bin/pip install -q -r requirements_lll.lock
.venv_lll/bin/python -c 'import llmlingua, transformers, torch; print("llmlingua env: transformers", transformers.__version__, "cuda", torch.cuda.is_available())'
