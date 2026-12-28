# Registered check H19: MA-ABSP vs BM25 on InfiniteBench with a second-family decider

Registered 23 Dec 2026 (UTC+7), **before any row of this check exists**. Tag: `h19-registered`. Code: `confirm_mistral_inf.py`
(stage `h19_mistral`).

## Motivation
H12 (study 4) found that the sentence market beat BM25 on InfiniteBench with the Qwen2.5-14B decider: +6.6 [2.6, 10.7]. H17
(study 5 Part B) found the same on DetectiveQA with a second model family: Mistral-Nemo decider and Phi-3.5 agents, +7.0 [4.8, 9.3].
H19 asks whether the InfiniteBench gain over lexical retrieval also holds when the decision model is from another family.

## Design
- **Questions:** study 4's 229 InfiniteBench En.MC questions (58 novels), exactly as loaded by study 4 (`fetch_infbench`, SHA-256
  checked; `to_items`; sentences split as in study 4).
- **Decider:** `mistralai/Mistral-Nemo-Instruct-2407` at the revision pinned in `mabsp_study5.NEMO_REV`, loaded as in study 5 Part B
  (`FoldedModel`, bf16, 16,000 input tokens). Prompt and answer scoring: `Study5.decide`, as in study 5 and the hybrid check.
- **Agents:** none are run. The market uses **study 4's stored Qwen2.5-3B bids** (`results/mabsp_study4/main.jsonl`, rounded to 4
  decimals) and is re-run from them (`sentence_market`, BM25 relevance, cap 0.5), as `market_r` in the hybrid check. There, the re-run
  market agreed with study 4's decisions on 96.4%. **Limitation, stated in advance:** this is a second-family decider, not a fully
  second-family pipeline (the bids are Qwen 3B).
- **Comparator:** BM25 sentence selection exactly as in study 4 (`top_sentences` over `bm25_scores`).
- **Budgets:** 2,000, 4,000 and 8,000 words.

## Hypothesis and test
- **H19 (primary, single test):** pooled accuracy (each question's mean over the three budgets) of the market − BM25 > 0. One-sided
  paired cluster bootstrap by novel, 10,000 resamples, seed 20261223 (`confirm_hybrid.boot`). Supported if p < 0.05. No other test is
  confirmatory.
- **Descriptive only:** per-budget differences; accuracy of each method; agreement between the Mistral and Qwen decisions.
- **Power (stated in advance):** with Qwen on the same questions, the interval for H12 was about ±4 points. An effect near H12's or
  H17's size (6.6–7.0) would very likely be detected. An effect below about 4 points might not be.

## Reporting
- Rows are committed unread before the report is generated.
- The outcome is reported whatever it is, and it is added to the registered scorecard: 12 of 17 if supported, 11 of 17 if not.
- **Stopping rules:** the run stops if the cost cap (USD 5) would be exceeded. A technical failure (for example an out-of-memory
  error) may be fixed and the run resumed. Rows already written are kept unchanged, and any fix is documented here, with a timestamp,
  before the report.

## Note added after the run (28 Dec 2026; not part of the registration)
The USD 5 stopping rule above was not met. On 23 Dec, before the run that produced the rows, the user lifted the cost limit ("idc
about cost") when no g6e.xlarge capacity was available, and the run used g6e.16xlarge. This was not recorded here before the run.
The run cost about USD 6.09, plus about USD 0.9 for an aborted start with no job (`results/logs/aws_sessions.log`). The deviation
concerned cost only: all 229 planned questions were evaluated, the hypothesis, data and analysis are as registered, and the rows
were committed before analysis (b4a4a0d).
