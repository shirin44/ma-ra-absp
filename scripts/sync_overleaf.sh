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
FIGS=(                                        # only the figures the report needs, as PDF; the list is ../overleaf/FIGURES_AND_TABLES.md
  assets/figures/fig_market                   # method: the sentence market
  assets/figures/fig_h1_retest                # results, RQ1: compression errors and repair (H1 re-test)
  results/paper5/fig_s5_budgets               # results: study 5 accuracy by budget
  results/paper5/fig_s5_evidence              # results: gold clues kept per method
  results/paper5/fig_s5_oracle                # discussion: gold-evidence oracle (exploratory; when run)
  results/paper5/fig_s5_cost                  # discussion: accuracy against compute (descriptive)
  results/paper5/fig_absp_comparison          # results: MA-ABSP minus original ABSP (post-hoc), BM25, dense + reranker
)
for f in "${FIGS[@]}"; do
  if [ -f "$f.pdf" ]; then cp "$f.pdf" "$DEST/figures/"; fi
done
if [ -f results/paper5/fig_absp_comparison.png ]; then cp results/paper5/fig_absp_comparison.png "$DEST/figures/"; fi   # PNG also requested
TABS=(                                        # only the tables the report needs; the list is ../overleaf/FIGURES_AND_TABLES.md
  assets/generated/numbers.tex                # one macro per result number
  assets/generated/tab_results.tex            # every registered test, all studies
  assets/generated/tab_h1.tex                 # RQ1: H1 re-test
  assets/generated/tab_mabsp_s4.tex           # study 4 accuracy by budget
  assets/generated/tab_mabsp_s5.tex           # study 5 accuracy by budget and clue recall
  assets/generated/tab_mabsp_s5c.tex          # study 5 Part C: Chain of Agents 14B, full read
  assets/generated/tab_absp_novels.tex        # post-hoc: original ABSP on the novels
  results/paper5/tab_exploratory.tex          # exploratory: reranker market and gold-evidence oracle
  results/paper5/tab_example_s5.tex           # a real DetectiveQA example
)
for f in "${TABS[@]}"; do if [ -f "$f" ]; then cp "$f" "$DEST/tables/"; fi; done
mkdir -p "$DEST/reports"                      # full generated text reports, for reading (not for LaTeX)
find "$DEST/reports" -type f -delete
cp results/mabsp_study5/report/REPORT.md "$DEST/reports/study5_report.md"
if [ -f results/explore_rr/REPORT.md ]; then cp results/explore_rr/REPORT.md "$DEST/reports/explore_rr_report.md"; fi
if [ -f results/explore_oracle/REPORT.md ]; then cp results/explore_oracle/REPORT.md "$DEST/reports/explore_oracle_report.md"; fi
if [ -f results/explore_extra/REPORT.md ]; then cp results/explore_extra/REPORT.md "$DEST/reports/explore_extra_report.md"; fi
if [ -f results/confirm_hybrid/REPORT.md ]; then cp results/confirm_hybrid/REPORT.md "$DEST/reports/confirm_hybrid_report.md"; fi
if [ -f results/h20_absp_mistral/REPORT.md ]; then cp results/h20_absp_mistral/REPORT.md "$DEST/reports/h20_h21_report.md"; fi
if [ -f results/h19_mistral/REPORT.md ]; then cp results/h19_mistral/REPORT.md "$DEST/reports/h19_report.md"; fi
if [ -f results/clue_strata/REPORT.md ]; then cp results/clue_strata/REPORT.md "$DEST/reports/clue_strata_report.md"; fi
if [ -f results/baseline_absp/REPORT.md ]; then cp results/baseline_absp/REPORT.md "$DEST/reports/baseline_absp_report.md"; fi
if [ -f results/market_diagnostics/REPORT.md ]; then cp results/market_diagnostics/REPORT.md "$DEST/reports/market_diagnostics_report.md"; fi
if [ -f results/paper5/example_s5.md ]; then cp results/paper5/example_s5.md "$DEST/reports/example_s5.md"; fi
if [ -f assets/references_named.bib ]; then
  cp assets/references_named.bib "$DEST/references.bib"
else
  cp assets/references.bib "$DEST/references.bib"
fi
echo "synced to $DEST: $(ls "$DEST/figures" | wc -l | tr -d ' ') figures (PDF), $(ls "$DEST/tables" | wc -l | tr -d ' ') tables"
