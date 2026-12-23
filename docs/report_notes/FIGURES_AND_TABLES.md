# Figures and tables for the report

Every figure is in `figures/`, as PDF only: `\includegraphics[width=\linewidth]{figures/<name>.pdf}`.
These are the only figures the report needs. Each one is regenerated from the committed results; never edit a figure by hand.

| # | File | Where in the report | What it shows | Status |
|---|---|---|---|---|
| 1 | `fig_market.pdf` | Methodology (proposed method) | **How MA-ABSP works.** Agents each read one chunk and bid; sentences are bought by bid × relevance under one price, with each chunk capped at half its words. The decision model reads only the bought sentences. | Method diagram (illustrative values) |
| 2 | `fig_h1_retest.pdf` | Results, RQ1 | **Compression changes decisions.** (a) Share of cases where ABSP compression turns a correct decision wrong, at r = 0.2 / 0.4 / 0.6, against random compression. (b) Share of those errors fixed by restoring the gold critical clauses (oracle), against two placebos, on the **matched** subset. | Final (pre-registered H1 re-test) |
| 3 | `fig_s5_budgets.pdf` | Results, study 5 | **Main real-data result.** DetectiveQA accuracy at 2,000 / 4,000 / 8,000 words: the market against dense retrieval + reranker, chunk bids alone, BM25, LongLLMLingua and truncation, with the question-only line. The market beats BM25, LongLLMLingua and truncation, and is level with dense + reranker. | Final (pre-registered study 5 Part A) |
| 4 | `fig_s5_evidence.pdf` | Results or Discussion | **Does each method keep the decisive evidence?** Share of the gold clue paragraphs each method keeps. The agents' bids keep the most; BM25 and truncation lose most clues. Links the real-data results back to RQ1. | Final, plus two exploratory rows (marked *) |
| 5 | `fig_s5_oracle.pdf` | Discussion | **Is the evidence or the decision model the limit?** Accuracy when the decision model is given the gold clue paragraphs. Clues alone 53.0% (below every retriever: the model needs context); clues + reranker fill 67.3%, only +1.5 over dense + reranker: the decision model, not evidence finding, is the main limit. | Exploratory |
| 6 | `fig_s5_cost.pdf` | Discussion (cost, limitations) | **What it costs.** Accuracy against compute per question (billions of parameters × thousand tokens). Dense + reranker matches the market's accuracy at about a third of its compute; the 0.5B-agent market with reranker relevance (point 6) needs about half the 3B market's compute; Chain of Agents and the full read cost more. | Descriptive; several costs are estimates (figure footnote) |

**Removed** (still in the repo if you want them back): the running-example drawing (your draft uses a text box), study 1 and 2 accuracy-by-budget plots (their tables cover them), study 4 accuracy against compute (replaced by figure 6), and gain against compression (post-hoc and weak).

## Tables

Every table is in `tables/`: `\input{tables/<name>.tex}` inside a `table` environment. Needs `\usepackage{booktabs,amsmath}`, and
`\input{tables/numbers.tex}` once in the preamble. All of them compile.

| # | File | Where in the report | What it shows |
|---|---|---|---|
| — | `numbers.tex` | preamble | One macro per result number (for example `\SfiveHfourteen`, `\HoneAllOracleTwo`), so no number is typed by hand |
| 1 | `tab_results.tex` | Results (main table) | **Every registered test of studies 1–5** in one table, grouped by study: comparison, estimate with 95% CI, verdict (H4–H18, M1–M3; H18 = registered hybrid check on InfiniteBench) |
| 2 | `tab_h1.tex` | Results, RQ1 | H1 re-test: compression errors (ABSP vs random) and fixes by the oracle and two placebos, with CIs (matched subset) |
| 3 | `tab_mabsp_s4.tex` | Results, study 4 | Novels longer than the decider's context: accuracy by budget per method |
| 4 | `tab_mabsp_s5.tex` | Results, study 5 | DetectiveQA: accuracy by budget and share of gold clues kept, per method; plus a Part B block (second model family) |
| 5 | `tab_mabsp_s5c.tex` | Results or Discussion | Chain of Agents with 14B throughout (two subsets) and a long-context model reading everything, each against the market |
| 6 | `tab_exploratory.tex` | Discussion | Exploratory: market with reranker relevance, reranker over all passages, the hybrid (market + reranker fill), 0.5B agents, and the gold-evidence oracle rows |
| 7 | `tab_example_s5.tex` | Results or Discussion (optional) | A real DetectiveQA question (142-h3 since 22 Dec) where the market keeps a clue and is right while BM25 and LongLLMLingua are wrong (fixed rule, including rounding safety; the same question as `scripts/demo_market.py`) |

Studies 1–3 have no separate table: their tests are in table 1 and their other numbers are macros in `numbers.tex`.

## Reports (`reports/`, for reading; not for LaTeX)

`study5_report.md`, `explore_rr_report.md` , `explore_oracle_report.md`, `explore_extra_report.md`, `confirm_hybrid_report.md`: the full generated reports.
`example_s5.md`: the real example in full, with its selection rule.


**Added 22 Dec (evening):** `tables/tab_absp_novels.tex`: post-hoc baseline, the original ABSP vs the market and retrievers on InfiniteBench and DetectiveQA (same questions, decider, budgets). Recommended for the evaluation section as the original-vs-modified comparison on long documents. Report: `reports/baseline_absp_report.md`.

**Added 23 Dec:** `figures/fig_absp_comparison.pdf` (and `.png`): forest plot, MA-ABSP − original ABSP (post-hoc), BM25 and dense + reranker, InfiniteBench and DetectiveQA; text-width (6.8 in). Generated by `python -m maraabsp.experiments.fig_absp_comparison`; values and sources in `results/paper5/fig_absp_comparison.json`.
