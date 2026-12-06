#!/usr/bin/env bash
# The single command for the 7B experiments. Picks the device automatically, but requires CUDA by default
# (set ALLOW_NO_CUDA=1 to override). Logs to results/logs/.
# Usage: run_main.sh TAG pilot|confirm|p5_rollouts|p5_test|p6_prep|p6_test|p6b_prep|p6b_test   (P5_LIMIT and P5_MODEL are for rehearsals only)
set -euo pipefail
cd "$(dirname "$0")/.."
TAG=${1:-qwen7b}
DATA=${2:-pilot}
case "$DATA" in
  pilot|confirm) OUT=results/pilot/$TAG; DONE_FILE=meta.json ;;
  p5_rollouts) OUT=results/phase5/$TAG; DONE_FILE=rollouts_meta.json ;;
  p5_test) OUT=results/phase5/$TAG; DONE_FILE=eval_test.jsonl ;;      # one run only, see PHASE5_PLAN.md
  p6_prep) OUT=results/phase6/$TAG; DONE_FILE=devcheck.json ;;         # temperatures and technical checks
  p6_test) OUT=results/phase6/$TAG; DONE_FILE=test.jsonl ;;            # one run only, see PHASE6_PLAN.md
  p6b_prep) OUT=results/phase6b/$TAG; DONE_FILE=devcheck.json ;;       # B6 note limit and technical checks
  p6b_test) OUT=results/phase6b/$TAG; DONE_FILE=test.jsonl ;;          # one run only, see PHASE6B_PLAN.md
  feas_cert) OUT=results/feasibility_cert; DONE_FILE=summary.json ;;  # go/no-go check, plans/FEASIBILITY_CERT.md
  feas_re) OUT=results/feasibility_read_execute; DONE_FILE=summary.json ;;  # plans/FEASIBILITY_READ_EXECUTE.md
  feas_fal) OUT=results/feasibility_falsifier; DONE_FILE=summary.json ;;  # plans/FEASIBILITY_FALSIFIER.md
  feas_34) OUT=results/feasibility_34; DONE_FILE=done ;;  # checks 3 and 4 in one session
  feas_veto) OUT=results/feasibility_veto; DONE_FILE=summary.json ;;  # plans/FEASIBILITY_VETO.md
  feas_45) OUT=results/feasibility_45; DONE_FILE=done ;;  # checks 4 and 5 in one session
  feas_auc) OUT=results/feasibility_auction2; DONE_FILE=summary.json ;;  # plans/FEASIBILITY_AUCTION2.md
  *) echo "DATA must be pilot, confirm, p5_rollouts, p5_test, p6_prep, p6_test, p6b_prep, p6b_test, feas_cert, feas_re, feas_fal, feas_34, feas_veto, feas_45 or feas_auc"; exit 2 ;;
esac
PY=.venv/bin/python
CUDA_FLAG=--require-cuda
[ "${ALLOW_NO_CUDA:-0}" = 1 ] && CUDA_FLAG=
mkdir -p results/logs
{
  echo "start $(date -u +%FT%TZ)  git $(git rev-parse HEAD)  tag $TAG  data $DATA"
  $PY -m maraabsp.benchmark.build
  $PY -m pytest -q -m "not model"
  $PY -m maraabsp.experiments.smoke --model "${P5_MODEL:-main}" $CUDA_FLAG
  case "$DATA" in
    pilot|confirm)
      $PY -m maraabsp.experiments.pilot --model main --data "$DATA" --tag "$TAG"
      $PY -m maraabsp.experiments.pilot_report --tag "$TAG" ;;
    p5_rollouts)
      $PY -m maraabsp.experiments.phase5 rollouts --model "${P5_MODEL:-main}" --tag "$TAG" ${P5_LIMIT:+--limit "$P5_LIMIT"} ;;
    p5_test)
      $PY -m maraabsp.experiments.phase5 eval --model main --split test --tag "$TAG"
      $PY -m maraabsp.experiments.phase5_report --split test --tag "$TAG" ;;
    p6_prep)
      $PY -m maraabsp.experiments.phase6 calibrate --model "${P5_MODEL:-main}" --tag "$TAG" ${P5_LIMIT:+--limit "$P5_LIMIT"}
      $PY -m maraabsp.experiments.phase6 fit --tag "$TAG" > /dev/null
      $PY -m maraabsp.experiments.phase6 devcheck --model "${P5_MODEL:-main}" --tag "$TAG" ${P5_LIMIT:+--limit "$P5_LIMIT"} ;;
    p6_test)      # the report is generated later, after the raw results have been committed
      $PY -m maraabsp.experiments.phase6 test --model main --tag "$TAG" ;;
    p6b_prep)
      $PY -m maraabsp.experiments.phase6b notecheck --model "${P5_MODEL:-main}" --tag "$TAG" ${P5_LIMIT:+--limit "$P5_LIMIT"}
      $PY -m maraabsp.experiments.phase6b devcheck --model "${P5_MODEL:-main}" --tag "$TAG" ${P5_LIMIT:+--limit "$P5_LIMIT"} ;;
    feas_cert)
      $PY -m maraabsp.experiments.feasibility_cert all ;;
    feas_re)
      $PY -m maraabsp.experiments.feasibility_read_execute all ;;
    feas_fal)
      $PY -m maraabsp.experiments.feasibility_falsifier all ;;
    feas_34)      # each check runs even if the other fails; both result folders are copied into one
      $PY -m maraabsp.experiments.feasibility_falsifier all || echo "CHECK 3 FAILED"
      $PY -m maraabsp.experiments.feasibility_quality all || echo "CHECK 4 FAILED"
      mkdir -p results/feasibility_34
      for d in feasibility_falsifier feasibility_quality; do [ -d "results/$d" ] && cp -r "results/$d" results/feasibility_34/; done
      date -u > results/feasibility_34/done ;;
    feas_veto)
      $PY -m maraabsp.experiments.feasibility_veto all ;;
    feas_45)      # each check runs even if the other fails
      $PY -m maraabsp.experiments.feasibility_veto all || echo "CHECK 5 FAILED"
      $PY -m maraabsp.experiments.feasibility_quality all || echo "CHECK 4 FAILED"
      mkdir -p results/feasibility_45
      for d in feasibility_veto feasibility_quality; do [ -d "results/$d" ] && cp -r "results/$d" results/feasibility_45/; done
      date -u > results/feasibility_45/done ;;
    feas_auc)
      $PY -m maraabsp.experiments.feasibility_auction2 all ;;
    p6b_test)     # the report is generated later, after the raw results have been committed
      $PY -m maraabsp.experiments.phase6b test --model main --tag "$TAG" ;;
  esac
  [ -s "$OUT/$DONE_FILE" ]
  echo "end $(date -u +%FT%TZ)"
} 2>&1 | tee "results/logs/$TAG.log"
