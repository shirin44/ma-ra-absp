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
FIGS=(                                        # only the figures the report needs, as PDF; the list is ../overleaf/FIGURES.md
  assets/figures/fig_market                   # method: the sentence market
  assets/figures/fig_h1_retest                # results, RQ1: compression errors and repair (H1 re-test)
  results/paper5/fig_s5_budgets               # results: study 5 accuracy by budget
  results/paper5/fig_s5_evidence              # results: gold clues kept per method
  results/paper5/fig_s5_oracle                # discussion: gold-evidence oracle (exploratory; when run)
  results/paper5/fig_s5_cost                  # discussion: accuracy against compute (descriptive)
)
for f in "${FIGS[@]}"; do
  if [ -f "$f.pdf" ]; then cp "$f.pdf" "$DEST/figures/"; fi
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
echo "synced to $DEST: $(ls "$DEST/figures" | wc -l | tr -d ' ') figures (PDF), $(ls "$DEST/tables" | wc -l | tr -d ' ') tables"
