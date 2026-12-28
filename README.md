# Cut to the Clause: Question-Aware Multi-Agent Evidence Selection for Long-Document Decisions

**COSC3009 — Intelligent Decision Making, Assignment 3 (RMIT University)**

We study how evidence selection affects AI decisions when a long document must fit within a limited context. Original ABSP selects words without knowing the question. Our proposed method, MA-ABSP, uses agents to bid on document chunks and a shared allocator to select whole source sentences for a specific question within a word budget.

## Main findings

| Question | Result |
|---|---|
| Does compression change decisions? | On 300 synthetic policy cases, original ABSP changed correct decisions into errors in 27.7–43.3% of cases. Restoring critical clauses repaired roughly two thirds of matched errors. |
| Can question-aware evidence selection improve on ABSP? | With Qwen, the market gained 27.1 pp on InfiniteBench and 18.4 pp on DetectiveQA (post-hoc). Registered Mistral-Nemo replications found gains of 32.0 pp and 18.4 pp respectively. |
| How does the market compare with other selectors? | It beat BM25 on QuALITY, InfiniteBench and DetectiveQA, but did not reliably beat dense retrieval with reranking. |
| Do gains over BM25 hold with another decider? | Yes on both novel benchmarks: +7.0 pp on DetectiveQA (H17, Mistral + Phi) and +6.7 pp on InfiniteBench (H19, Mistral + stored Qwen bids). |

**14 of 19 primary hypotheses were supported.** Including the three earlier tests H2, H3 and H3b, the full registered count is 14 of 22. No reliable extra accuracy gain was found from repeat bidding or market clearing beyond simpler agent-based selection. Shorter decision-model input does not establish lower total compute.

The report and Canva presentation are separate assignment deliverables. This repository contains their experimental evidence, implementation, reproduction commands and a versioned presentation outline.

## Quick start (CPU, no API key or GPU)

From the repository root, using Python 3.12:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.lock
.venv/bin/pip install -e . --no-deps
.venv/bin/python -m pytest -q -m "not model"
.venv/bin/python -m maraabsp.benchmark.build
.venv/bin/python -m maraabsp.experiments.paper_assets --check
.venv/bin/python scripts/build_presentation.py --check
```

Expected CPU test result: 128 passed, 1 deselected. The paper-assets check compares 24 generated files containing 649 numbers against saved results. It does not launch a model.

### Demonstration

```bash
.venv/bin/python scripts/demo_market.py
```

Replays DetectiveQA case `142-h3`. The allocator is recomputed using saved agent bids; final answers are saved model decisions, not a fresh model run. The first replay downloads a small set of pinned public dataset files; offline it displays saved results. See the [demo guide](docs/presentation/demo_guide.md).

## Evidence and reproducibility

| Evidence | Source |
|---|---|
| H1 and earlier policy work | [Preregistration](PREREGISTRATION.md), [H1 results](results/pilot/qwen7b_confirm/summary.json) |
| Studies 1–5 | [Plans](plans/), [results](results/) and [reproduction guide](docs/reproduction.md) |
| H18 hybrid | [Plan](plans/HYBRID_CONFIRM.md), [report](results/confirm_hybrid/REPORT.md) |
| H19 BM25 confirmation | [Plan](plans/H19_MISTRAL_INFBENCH.md), [report](results/h19_mistral/REPORT.md) |
| H20–H21 ABSP confirmation | [Plan](plans/H20_ABSP_MISTRAL.md), [report](results/h20_absp_mistral/REPORT.md) |
| Qwen original-ABSP comparison (post-hoc) | [Report](results/baseline_absp/REPORT.md) |
| Allocation diagnostics | [Theory](docs/theory_sentence_market.md), [diagnostics](results/market_diagnostics/REPORT.md) |
| Paper numbers and tables | [Generated assets](assets/generated/) |
| Presentation | [20-slide outline](docs/presentation/outline.md), [one-page overview](docs/presentation/one_page_overview.md) |

Registered hypotheses, amendments, raw predictions and generated summaries are retained, including unsupported tests. The historical execution log records deviations; see [PROGRESS.md](PROGRESS.md). The reports are generated from saved result rows. For model reruns, dataset pins, and detailed commands see the [reproduction guide](docs/reproduction.md).

## Repository structure

- `src/maraabsp/` — benchmark, compression, decision models, market allocation and experiment runners.
- `tests/` — CPU tests and optional model test.
- `configs/`, `data/` — experiment configuration, dataset manifests and benchmark builder inputs.
- `plans/` — registered study plans and amendments; early phase plans are in the root.
- `results/` — raw predictions, generated reports and diagnostic results.
- `assets/` — generated numbers, tables, figures and bibliographies.
- `docs/` — theory, reproduction and presentation material.
- `scripts/` — demo, reproducibility utilities and optional GPU execution helpers.

No GPU runs are required to review the saved evidence. The published QA datasets and model weights remain available through their original sources and are not bundled as full datasets.
