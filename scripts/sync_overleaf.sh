#!/usr/bin/env bash
# Rebuild the overleaf folder's figures/ and tables/ from the repo (../overleaf, or $OVERLEAF_DIR): both folders are emptied
# first, so nothing stale survives; the summary .md files next to them are not touched. Run from the repo root after any new
# result: bash scripts/sync_overleaf.sh   (add --regen to first regenerate every generated asset from the committed results;
# the DetectiveQA example is made separately: python -m maraabsp.experiments.paper_study5 --example, which downloads the data)
# The paper itself is written by the author in Overleaf; this repo only supplies the generated assets.
set -euo pipefail
DEST="${OVERLEAF_DIR:-../overleaf}"
if [ "${1:-}" = --regen ]; then
  PY=.venv/bin/python
  export PYTHONPATH=src
  $PY -m maraabsp.experiments.paper_assets >/dev/null
  $PY -m maraabsp.experiments.posthoc_compression >/dev/null
  $PY -m maraabsp.experiments.mabsp5_report >/dev/null
  if [ -s results/explore_rr/main.jsonl ]; then $PY -m maraabsp.experiments.explore_rr report >/dev/null; fi
  if [ -s results/explore_oracle/main.jsonl ]; then $PY -m maraabsp.experiments.explore_rr oracle_report >/dev/null; fi
  $PY -m maraabsp.experiments.paper_study5 >/dev/null
fi
mkdir -p "$DEST/figures" "$DEST/tables"
find "$DEST/figures" "$DEST/tables" -type f -delete
FIGS=(
  assets/figures/fig_running_example          # introduction: the running example (illustrative)
  assets/figures/fig_market                   # method: the sentence market
  assets/figures/fig_h1_retest                # results: H1 re-test
  results/mabsp_study/report/fig_mabsp_budgets      # study 1: accuracy by budget
  results/mabsp_study2/report/fig_mabsp2_budgets    # study 2: accuracy by budget
  results/paper5/fig_s5_budgets               # study 5: accuracy by budget
  results/paper5/fig_s5_evidence              # study 5: gold clues kept (with exploratory rows)
  results/paper5/fig_s5_cost                  # study 5: accuracy against compute (descriptive)
  results/paper5/fig_s5_oracle                # exploratory gold-evidence oracle (when run)
  results/posthoc/fig_gain_vs_compression     # post-hoc, descriptive
  results/posthoc/fig_s4_accuracy_compute     # post-hoc, descriptive
)
for f in "${FIGS[@]}"; do
  for ext in pdf png; do if [ -f "$f.$ext" ]; then cp "$f.$ext" "$DEST/figures/"; fi; done
done
for t in numbers.tex tab_overview.tex tab_mabsp_tests.tex tab_h1.tex tab_example.tex tab_mabsp_s1.tex tab_mabsp_s2.tex tab_mabsp_s3.tex \
         tab_mabsp_s4.tex tab_mabsp_s5.tex tab_mabsp_s5c.tex; do
  cp "assets/generated/$t" "$DEST/tables/"
done
for f in results/paper5/*.tex results/paper5/example_s5.md; do if [ -f "$f" ]; then cp "$f" "$DEST/tables/"; fi; done
cp results/mabsp_study5/report/REPORT.md "$DEST/tables/study5_report.md"
if [ -f results/explore_rr/REPORT.md ]; then cp results/explore_rr/REPORT.md "$DEST/tables/explore_rr_report.md"; fi
if [ -f results/explore_oracle/REPORT.md ]; then cp results/explore_oracle/REPORT.md "$DEST/tables/explore_oracle_report.md"; fi
cp assets/references.bib "$DEST/references.bib"
echo "synced to $DEST: $(ls "$DEST/figures" | wc -l | tr -d ' ') figure files, $(ls "$DEST/tables" | wc -l | tr -d ' ') tables"
