# Registered check H20/H21: MA-ABSP vs the original ABSP with a second-family decider, on both novel benchmarks

Registered 28 Dec 2026 (UTC+7), **before any row of this check exists**. Tag: `h20-registered`. Code: `confirm_absp_mistral.py`
(stage `h20_absp_mistral`).

## Motivation
The research gap is ABSP's question-independent compression (H1). The core claim of the modification is that question-aware
agent bidding keeps decision evidence better than ABSP **with the same decider and budget**. On QuALITY this was registered (H4).
On the two novel benchmarks it was measured only after the fact (`baseline_absp.py`, 22 Dec, not registered): with the Qwen2.5-14B
decider, market − ABSP was +27.1 [21.4, 33.0] on InfiniteBench and +18.4 [14.9, 22.0] on DetectiveQA. H20 and H21 test this
comparison as registered hypotheses with a decider from a second model family.

## What is already known (stated in advance)
- The Qwen-decider results above are known, so a positive outcome is expected; these are **replications with a new decider**, not
  tests of an unknown effect.
- **H21 (InfiniteBench):** the market arm is H19's `market_r` rows (`results/h19_mistral/main.jsonl`, Mistral-Nemo decider), which
  have already been read (pooled 68.9%). Only the ABSP arm is new. **H20 (DetectiveQA):** both arms are new.

## Design
- **Decider:** `mistralai/Mistral-Nemo-Instruct-2407` at the revision pinned in `mabsp_study5.NEMO_REV`, loaded exactly as in H19
  (`FoldedModel`, bf16, 16,000 input tokens); prompt and answer scoring `Study5.decide`.
- **ABSP:** exactly as `baseline_absp.py`: the published scoring (`GpuABSP.plain`, DistilGPT2 proxy, 480-token windows), top-B words
  in source order (`absp_select`). Scores do not depend on the question; each novel is scored once.
- **Market:** re-run from the **stored Qwen2.5-3B bids** (`sentence_market`, BM25 relevance, cap 0.5), as `market_r` in H19.
  DetectiveQA bids: study 5 Part A (`results/mabsp_study5/main_a.jsonl`, rounded to 6 decimals). No agent is run.
- **Questions:** DetectiveQA: study 5 Part A's 594 questions (`build_items(fetch_dqa())`, filtered to Part A's ids).
  InfiniteBench: study 4's 229 questions (`to_items(fetch_infbench())`, filtered to study 4's ids).
- **Budgets:** 2,000, 4,000 and 8,000 words.
- **Limitation, stated in advance:** the bids are Qwen 3B, so this is a second-family decider, not a fully second-family pipeline.

## Hypotheses and test
- **H20 (primary):** DetectiveQA, pooled accuracy (each question's mean over the three budgets) of market − ABSP > 0.
- **H21 (primary):** InfiniteBench, the same comparison.
- One-sided paired cluster bootstrap by novel, 10,000 resamples, seed 20261228 (`confirm_hybrid.boot`). Holm correction over the
  two tests at α = 0.05. No other test is confirmatory.
- **Descriptive only:** per-budget differences; accuracy of each arm; ABSP's DetectiveQA clue recall; agreement of each arm's
  decisions with the Qwen decisions.

## Reporting
- Rows are committed unread before the report is generated. Both outcomes are reported whatever they are and added to the
  registered scorecard (out of 19).
- **Cost and stopping:** the user approved running the extra experiments on AWS on 28 Dec 2026. Cost cap USD 40, enforced by the
  instance's own shutdown timer (230 minutes at most). If the timer stops the run early, the rows already written are kept, the
  run may be resumed once, and this is documented here before the report. A technical failure may be fixed and the run resumed;
  rows already written are kept unchanged, and any fix is documented here, with a timestamp, before the report.
