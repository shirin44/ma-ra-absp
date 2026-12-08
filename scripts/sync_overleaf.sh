#!/usr/bin/env bash
# Copy every figure, generated table and the verified bibliography the report needs into the overleaf folder next to this repo
# (../overleaf/{figures,tables}). Run from the repo root after any new result: bash scripts/sync_overleaf.sh
# The paper itself is written by the author in Overleaf; this repo only supplies the generated assets.
set -euo pipefail
DEST="${OVERLEAF_DIR:-../overleaf}"
mkdir -p "$DEST/figures" "$DEST/tables"
FIGS=(
  assets/figures/fig_running_example          # introduction: the running example (illustrative)
  assets/figures/fig_market                   # method: the sentence market
  assets/figures/fig_h1_retest                # results: H1 re-test
  results/mabsp_study/report/fig_mabsp_budgets      # study 1: accuracy by budget
  results/mabsp_study2/report/fig_mabsp2_budgets    # study 2: accuracy by budget
  results/posthoc/fig_gain_vs_compression     # post-hoc, descriptive
  results/posthoc/fig_s4_accuracy_compute     # post-hoc, descriptive
)
for f in "${FIGS[@]}"; do
  for ext in pdf png; do [ -f "$f.$ext" ] && cp "$f.$ext" "$DEST/figures/"; done
done
for f in results/mabsp_study5/report/fig_*.{pdf,png}; do [ -f "$f" ] && cp "$f" "$DEST/figures/"; done
for t in numbers.tex tab_mabsp_tests.tex tab_h1.tex tab_example.tex tab_mabsp_s1.tex tab_mabsp_s2.tex tab_mabsp_s3.tex tab_mabsp_s4.tex; do
  cp "assets/generated/$t" "$DEST/tables/"
done
for f in results/mabsp_study5/report/*.tex; do [ -f "$f" ] && cp "$f" "$DEST/tables/"; done
cp assets/references.bib "$DEST/references.bib"
echo "synced to $DEST: $(ls "$DEST/figures" | wc -l | tr -d ' ') figure files, $(ls "$DEST/tables" | wc -l | tr -d ' ') tables"
