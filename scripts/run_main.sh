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
  feas_q) OUT=results/feasibility_quality; DONE_FILE=summary.json ;;  # check 4, plans/FEASIBILITY_QUALITY.md
  feas_auc) OUT=results/feasibility_auction2; DONE_FILE=summary.json ;;  # plans/FEASIBILITY_AUCTION2.md
  mabsp) OUT=results/mabsp_study; DONE_FILE=done ;;  # final study, plans/MA_ABSP_STUDY.md (resumes after a restart)
  mabsp2) OUT=results/mabsp_study2; DONE_FILE=done ;;  # study 2, plans/MA_ABSP_STUDY2.md (resumes after a restart)
  mabsp3) OUT=results/mabsp_study3; DONE_FILE=done ;;  # study 3, plans/MA_ABSP_STUDY3.md (resumes after a restart)
  mabsp4) OUT=results/mabsp_study4; DONE_FILE=done ;;  # study 4, plans/MA_ABSP_STUDY4.md (resumes after a restart)
  mabsp4dbg) OUT=results/mabsp_study4_debug; DONE_FILE=done ;;  # study 4 technical check (QuALITY train, not analysed)
  mabsp5a) OUT=results/mabsp_study5; DONE_FILE=done_a ;;  # study 5 part A, plans/MA_ABSP_STUDY5.md (resumes after a restart)
  mabsp5b) OUT=results/mabsp_study5; DONE_FILE=done_b ;;  # study 5 part B
  mabsp5c) OUT=results/mabsp_study5; DONE_FILE=done_c ;;  # study 5 part C (needs part A's rows)
  mabsp5dbg) OUT=results/mabsp_study5_debug; DONE_FILE=done_c ;;  # study 5 technical check (QuALITY train, not analysed)
  explore_rr) OUT=results/explore_rr; DONE_FILE=done ;;  # exploratory: market with reranker relevance (explore_rr.py)
  explore_oracle) OUT=results/explore_oracle; DONE_FILE=done ;;  # exploratory: gold-evidence oracle (explore_rr.py)
  explore_extra) OUT=results/explore_extra; DONE_FILE=done ;;  # exploratory: 0.5B agents and hybrid (explore_extra.py)
  confirm_hybrid) OUT=results/confirm_hybrid; DONE_FILE=done ;;  # registered H18 (confirm_hybrid.py)
  baseline_absp) OUT=results/baseline_absp; DONE_FILE=done ;;  # post-hoc: original ABSP on the novels (baseline_absp.py)
  h19_mistral) OUT=results/h19_mistral; DONE_FILE=done ;;  # registered H19 (confirm_mistral_inf.py)
  h20_absp_mistral) OUT=results/h20_absp_mistral; DONE_FILE=done ;;  # registered H20/H21 (confirm_absp_mistral.py)
  *) echo "DATA must be pilot, confirm, p5_rollouts, p5_test, p6_prep, p6_test, p6b_prep, p6b_test, feas_q, feas_auc, mabsp, mabsp2, mabsp3, mabsp4, mabsp4dbg, mabsp5a, mabsp5b, mabsp5c, mabsp5dbg, explore_rr, explore_oracle, explore_extra, confirm_hybrid, baseline_absp, h19_mistral or h20_absp_mistral"; exit 2 ;;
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
    feas_q)
      $PY -m maraabsp.experiments.feasibility_quality all ;;
    feas_auc)
      $PY -m maraabsp.experiments.feasibility_auction2 all ;;
    mabsp)
      $PY -m maraabsp.experiments.mabsp_study run ;;
    mabsp3)
      $PY -m maraabsp.experiments.mabsp_study3 run ${P5_LIMIT:+--limit "$P5_LIMIT"} ;;
    mabsp4)
      $PY -m maraabsp.experiments.mabsp_study4 run ;;
    mabsp4dbg)
      $PY -m maraabsp.experiments.mabsp_study4 run --limit "${P5_LIMIT:-2}" ;;
    mabsp5a)
      bash scripts/setup_lll.sh
      $PY -m maraabsp.experiments.mabsp_study5 run --part a ;;
    mabsp5b)
      $PY -m maraabsp.experiments.mabsp_study5 run --part b ;;
    mabsp5c)
      $PY -m maraabsp.experiments.mabsp_study5 run --part c ;;
    explore_rr)
      $PY -m maraabsp.experiments.explore_rr run ;;
    explore_oracle)
      $PY -m maraabsp.experiments.explore_rr oracle ;;
    explore_extra)
      $PY -m maraabsp.experiments.explore_extra run ;;
    confirm_hybrid)
      $PY -m maraabsp.experiments.confirm_hybrid run ;;
    baseline_absp)
      $PY -m maraabsp.experiments.baseline_absp run ;;
    h19_mistral)
      $PY -m maraabsp.experiments.confirm_mistral_inf run ;;
    h20_absp_mistral)
      $PY -m maraabsp.experiments.confirm_absp_mistral run ;;
    mabsp5dbg)
      bash scripts/setup_lll.sh
      for p in a b c; do $PY -m maraabsp.experiments.mabsp_study5 run --part $p --debug; done ;;
    mabsp2)
      $PY -m maraabsp.experiments.mabsp_study2 run ${P5_LIMIT:+--limit "$P5_LIMIT"} ;;
    p6b_test)     # the report is generated later, after the raw results have been committed
      $PY -m maraabsp.experiments.phase6b test --model main --tag "$TAG" ;;
  esac
  [ -s "$OUT/$DONE_FILE" ]
  echo "end $(date -u +%FT%TZ)"
} 2>&1 | tee "results/logs/$TAG.log"
