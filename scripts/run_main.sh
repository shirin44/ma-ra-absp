#!/usr/bin/env bash
# The single command for the 7B experiments. Picks the device automatically, but requires CUDA by default
# (set ALLOW_NO_CUDA=1 to override). Logs to results/logs/.
# For now it runs only the 7B H1 pilot: Phase 5 is on hold until H1 is testable and supported.
set -euo pipefail
cd "$(dirname "$0")/.."
TAG=${1:-qwen7b}
DATA=${2:-pilot}                    # pilot, or confirm (the pre-registered re-test)
case "$DATA" in pilot|confirm) ;; *) echo "DATA must be pilot or confirm"; exit 2 ;; esac
PY=.venv/bin/python
CUDA_FLAG=--require-cuda
[ "${ALLOW_NO_CUDA:-0}" = 1 ] && CUDA_FLAG=
mkdir -p results/logs
{
  echo "start $(date -u +%FT%TZ)  git $(git rev-parse HEAD)  tag $TAG  data $DATA"
  $PY -m maraabsp.benchmark.build
  $PY -m pytest -q -m "not model"
  $PY -m maraabsp.experiments.smoke --model main $CUDA_FLAG
  $PY -m maraabsp.experiments.pilot --model main --data "$DATA" --tag "$TAG"
  $PY -m maraabsp.experiments.pilot_report --tag "$TAG"
  echo "end $(date -u +%FT%TZ)"
} 2>&1 | tee "results/logs/$TAG.log"
