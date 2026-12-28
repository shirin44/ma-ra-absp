# Reproduction guide

Run all commands from the repository root. Start with the [marker quick start](../README.md). Model reruns are optional and should use new tags; do not overwrite registered outputs.

## Install

Requires Python 3.11+ (developed on 3.12, Apple M1 Pro, MPS).

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.lock   # exact versions used
.venv/bin/pip install -e . --no-deps
```

Models are open-weight and download from Hugging Face on first use. No API keys are needed.
They are distilgpt2, all-MiniLM-L6-v2 and Qwen2.5-1.5B-Instruct (about 3.1 GB) for the local steps. The GPU studies also use
Qwen2.5-0.5B/3B/7B/14B-Instruct, Qwen2.5-7B-Instruct-1M, a dense retriever with bge-reranker-v2-m3, and (study 5 only) the official
LongLLMLingua package in a separate environment (`scripts/setup_lll.sh`, `requirements_lll.lock`). Exact model revisions are pinned
in each study's code.

## Reproduce

Run everything from the repo root. Seeds and settings are in `configs/default.yaml`.

| Step | Command | Output |
|---|---|---|
| Tests | `.venv/bin/python -m pytest -q` (add `-m "not model"` to skip the test that needs distilgpt2) | |
| Benchmark | `.venv/bin/python -m maraabsp.benchmark.build` | `data/{pilot,main,extractor_dev,extractor_test}.jsonl` (not in git) |
| Extractor on dev2 (**also re-selects and overwrites the frozen rho_min**) | `.venv/bin/python -m maraabsp.experiments.eval_extractor --data extractor_dev --tag dev2 --select` | `results/extractor/dev2.{md,json}`, `frozen.json` |
| Extractor on held-out test2 (don't tune on it) | `.venv/bin/python -m maraabsp.experiments.eval_extractor --data extractor_test --tag test2` | `results/extractor/test2.{md,json}` |
| Pilot (H1), 1.5B | `.venv/bin/python -m maraabsp.experiments.pilot --model dev --tag NAME` (use a new name; finished runs are never overwritten) | `results/pilot/NAME/{raw,calibration}.jsonl`, `meta.json` |
| Pilot tables | `.venv/bin/python -m maraabsp.experiments.pilot_report --tag qwen1.5b` | `results/pilot/qwen1.5b/{tables.md,summary.json}` |
| H1 figure (re-test data only) | `.venv/bin/python -m maraabsp.experiments.h1_figure_data --tag qwen7b_confirm --out assets/figures/h1_retest.csv`, then `.venv/bin/python assets/figures/make_h1_figure.py assets/figures/h1_retest.csv assets/figures/fig_h1_retest` | `assets/figures/h1_retest*.csv`, `fig_h1_retest.{pdf,png}` |
| Phase 5 training rollouts (7B, GPU) | `bash scripts/run_main.sh qwen7b_p5 p5_rollouts` | `results/phase5/qwen7b_p5/` |
| Phase 5 fit, then **commit `frozen/`** | `.venv/bin/python -m maraabsp.experiments.phase5 fit --tag qwen7b_p5` | `results/phase5/qwen7b_p5/frozen/` |
| Phase 5 test (7B, GPU; **runs once** and refuses unless the models are committed) | `bash scripts/run_main.sh qwen7b_p5 p5_test` | `eval_test.jsonl`, `report_test/` with tables and frontier plots |
| Paper numbers, tables, Phase 5 figures and report | `.venv/bin/python -m maraabsp.experiments.paper_assets` (add `--check` to compare the text files without writing) | `assets/generated/`, `assets/figures/fig_{frontier,risk_coverage}.*`, `results/phase5/qwen7b_p5/REPORT.md` |
| 7B pilot (needs a GPU) | `bash scripts/run_main.sh qwen7b` | `results/pilot/qwen7b/`, `results/logs/qwen7b.log` |

Oracle results in the pilot tables use gold labels: they are a diagnostic upper bound, not a method. The two placebos restore
length-matched spans: `placebo` picks non-gold spans, and `placebo_constraint` picks constraint clauses that are not critical.

`results/pilot_report.md` covers the first 1.5B run only (see PROGRESS.md for v2 and v3). It is the hand-written interpretation followed by a copy of `results/pilot/qwen1.5b/tables.md`.

Build the benchmark before running the experiments. Model outputs are cached in `results/cache/`
(not in git), keyed by model, device, label tokens and prompt. Delete that folder to run every model call again.
A cached row keeps the latency measured when it was first computed.

## MA-ABSP studies

Each study has a registered plan; its runner writes raw rows only (and resumes after a restart); its report reads only the raw
rows. The GPU runners are started on AWS through the stages in `scripts/run_main.sh` (next section).

| Study | Plan | Data | Stage (AWS) | Runner | Report | Output |
|---|---|---|---|---|---|---|
| 1: word market vs ABSP | `plans/MA_ABSP_STUDY.md` | policy benchmark, QuALITY | `mabsp` | `mabsp_study` | `mabsp_report` | `results/mabsp_study/` |
| 2: whole-sentence market | `plans/MA_ABSP_STUDY2.md` | policy benchmark, QuALITY | `mabsp2` | `mabsp_study2` | `mabsp2_report` | `results/mabsp_study2/` |
| 3: adaptive second round | `plans/MA_ABSP_STUDY3.md` | tune / test splits | `mabsp3` | `mabsp_study3` | `mabsp3_report` | `results/mabsp_study3/` |
| 4: documents longer than the decider's context | `plans/MA_ABSP_STUDY4.md` | InfiniteBench En.MC (SHA-256 checked) | `mabsp4` | `mabsp_study4` | `mabsp4_report` | `results/mabsp_study4/` |
| 5: stronger baselines, gold evidence; Part B: second model family (Mistral-Nemo + Phi-3.5, H17) | `plans/MA_ABSP_STUDY5.md` (amendment 1 in section 11) | DetectiveQA, 594 questions (`data/detectiveqa_manifest.json`) | `mabsp5a`, `mabsp5b`, `mabsp5c` | `mabsp_study5 run --part a\|b\|c` | `mabsp5_report` | `results/mabsp_study5/` |

| H18: hybrid selector on fresh data | `plans/HYBRID_CONFIRM.md` (tag `hybrid-registered`) | InfiniteBench En.MC (study 4's 229 questions and stored bids) | `confirm_hybrid` | `confirm_hybrid run` | `confirm_hybrid report` | `results/confirm_hybrid/` |

Runners and reports are modules: `.venv/bin/python -m maraabsp.experiments.<name>`. Each report writes `report/REPORT.md` and
`report/summary.json` (studies 1 and 2 also figures). Debug and technical-check runs write to `*_debug/` and are not analysed.

Registered follow-ups (in addition to H18):

| Test | Command | Output |
|---|---|---|
| Registered H19: market vs BM25 on InfiniteBench with a Mistral-Nemo decider | `... confirm_mistral_inf run` (AWS stage `h19_mistral`, about 40 min), then `... confirm_mistral_inf report` (CPU) | `results/h19_mistral/`: +6.7 [+2.6, +11.0], p = 0.0003, supported |
| Registered H20/H21: market vs original ABSP on both novel benchmarks with a Mistral-Nemo decider | `... confirm_absp_mistral run` (AWS stage `h20_absp_mistral`, about 1 h 40 min), then `... confirm_absp_mistral report` (CPU) | `results/h20_absp_mistral/`: H20 +18.4 [+15.1, +21.8], H21 +32.0 [+26.5, +37.4], both supported |

Other analyses (post-hoc and descriptive, not pre-registered):

| Analysis | Command | Output |
|---|---|---|
| Market vs the optimum of its LP relaxation | `.venv/bin/python -m maraabsp.experiments.market_gap` | `results/market_gap/summary.json` |
| Gain over BM25 vs compression factor; study 4 accuracy vs compute | `.venv/bin/python -m maraabsp.experiments.posthoc_compression` | `results/posthoc/` |
| Exploratory, DetectiveQA: market with reranker relevance; reranker over all passages | stage `explore_rr`; `explore_rr run`, `explore_rr report` | `results/explore_rr/` |
| Exploratory, DetectiveQA: gold-evidence oracle (clues, clues + reranker fill, clues + answer) | stage `explore_oracle`; `explore_rr oracle`, `explore_rr oracle_report` | `results/explore_oracle/` |
| Post-hoc baseline: the original ABSP on InfiniteBench and DetectiveQA (same questions, 14B decider, budgets; DistilGPT2 scoring unchanged) | `.venv/bin/python -m maraabsp.experiments.baseline_absp run` (AWS stage `baseline_absp`, about 1 h on g6e.xlarge, about $2.39), then `... baseline_absp report` (CPU) | `results/baseline_absp/`: market − ABSP +27.1 [+21.4, +33.0] (InfiniteBench), +18.4 [+14.9, +22.0] (DetectiveQA) |
| Forest plot: MA-ABSP − original ABSP (post-hoc), BM25, dense + reranker on the novels (CPU, from committed summaries and rows) | `.venv/bin/python -m maraabsp.experiments.fig_absp_comparison` | `results/paper5/fig_absp_comparison.{pdf,png,json}` (copied to `../overleaf/figures/` by `sync_overleaf.sh`) |
| Post-hoc, descriptive: market vs dense + reranker by number of gold clues (DetectiveQA, saved rows, CPU) | `.venv/bin/python -m maraabsp.experiments.clue_strata` | `results/clue_strata/` |
| Post-hoc diagnostics: unselectable sentences and the LP optimality gap on InfiniteBench and DetectiveQA (CPU, no model) | `.venv/bin/python -m maraabsp.experiments.market_diagnostics --inf PATH/longbook_choice_eng.jsonl --dqa-cache DIR` (InfiniteBench file: 186 MB, SHA-256 checked; DetectiveQA files are downloaded into DIR); about 5 min | `results/market_diagnostics/` |
| Exploratory, DetectiveQA: 0.5B agents; hybrid (market at half the budget + reranker fill) | stage `explore_extra`; `explore_extra run`, `explore_extra report` | `results/explore_extra/` |
| Study 5 paper figures, cost chart, exploratory table, real example | `.venv/bin/python -m maraabsp.experiments.paper_study5` | `results/paper5/` |
| Feasibility checks before study 1 | stages `feas_q`, `feas_auc` | `results/feasibility_*/` |

Then refresh the paper assets and copy them to Overleaf:
```bash
.venv/bin/python -m maraabsp.experiments.paper_assets   # numbers.json/.tex and tables for studies 1 to 5 and H18–H21
bash scripts/sync_overleaf.sh [--regen]                 # stage generated assets without deleting live report files
```

## Paper, presentation and demo

| Task | Command |
|---|---|
| Fill or check the numbers in the slide outline and overview | `.venv/bin/python scripts/build_presentation.py [--check]` |
| Recompute the structural diagnostics (no decision model) | `.venv/bin/python -m maraabsp.experiments.phase5_diagnostics` |
| Final MA-ABSP demo (see `docs/presentation/demo_guide.md`) | `.venv/bin/python scripts/demo_market.py [--budget 2000\|4000\|8000]` |
| Anonymous submission copy (no git history; AWS details and working notes removed; fails if an identifying string remains) | `bash scripts/make_submission.sh` |

Result numbers come from `assets/generated/` (numbers.json, numbers.tex, tab_*.tex); never type them by hand. The live report is maintained separately in Overleaf. The 20-slide Canva deck is maintained outside this repo; `docs/presentation/` mirrors its final content. `assets/references_named.bib` matches the non-anonymous Overleaf course report; `assets/references.bib` is the complete anonymized-reference variant for anonymous exports.


## GPU reruns

The GPU stages in the tables above use `scripts/run_main.sh`. For remote infrastructure, configure your own authorized instance, AWS profile and region; see the script headers in `scripts/aws_session.sh`, `scripts/aws_collect.sh` and `scripts/remote_job.sh`. These can start billable compute and are not required for marking. Do not use the historical infrastructure identifiers from the execution log. The registered protocols remain authoritative.

## How the benchmark works

- **Labels.** Each check is True, False or unknown. Any False gives D; otherwise any unknown gives I; otherwise A.
- **`gold_minimal`**: the smallest set that fixes the label whatever the omitted clauses say (called `gold_certifying` in the first pilot's files).
- **`gold_minimal_literal`**: Section 3.3 as first written, f*(C|E) = f*(C). It is just the rule when y = A and empty when y = I.
- **`gold_critical`**: spans whose removal, on its own, changes the label when omitted clauses are simply missing.
  This can be empty, for example when two clauses each independently justify a denial.
- **Splits** are by policy family: train (3), dev (1), calibration (1) and test (3). The pilot uses only
  train and dev families.
- **Phrasing.** `dev` is used by the train, dev and calibration families, and is where the lexical cues came from. `test` was
  the first test set; it has been seen and is kept unedited. `dev2` was used to develop the semantic extractor. `test2` is the
  current test set, written after the extractors were frozen. `dev` and `test` share distractor sentences; `dev2` and
  `test2` have their own. The same author wrote everything, so this reduces circularity but doesn't remove it.
- **Categories.** The base rule clause is labelled `rule`, in addition to the taxonomy in the brief.
