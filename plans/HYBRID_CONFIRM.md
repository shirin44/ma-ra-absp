# Confirmatory test of the hybrid selector on InfiniteBench (H18)

Written and committed (tag `hybrid-registered`) **before** any row of this run exists. The hybrid was designed on DetectiveQA
(`explore_extra`, 13–14 Dec); it and the reranker baselines have **never been run on InfiniteBench**. Nothing below changes after the
first row is produced; any deviation is logged in PROGRESS.md as a deviation.

## Data
All 229 InfiniteBench En.MC questions used in study 4 (`mabsp_study4.to_items`, same SHA-256-checked file), 4 options, clustered by novel.
No question is added or removed. Agent bids: study 4's stored 3B bids (`results/mabsp_study4/main.jsonl`, rounded to 4 decimals);
no agent is re-run.

## Methods (each at 2,000 / 4,000 / 8,000 words, same 14B decider, prompt and budgets as study 4)
- `hybrid` (fixed as in `explore_extra.hybrid_sel`): the sentence market (stored 3B bids, BM25 relevance, cap 0.5) selects at **half** the
  budget; then whole 100-word passages in decreasing bge-reranker-v2-m3 score (over **all** passages of the novel) fill to the budget.
- `dense_rerank` (as study 5): bge-base dense retrieval, top 200 passages re-scored by bge-reranker-v2-m3, filled to the budget.
- `rerank_all`: the reranker over all passages, filled to the budget.
- `market_r`: the market re-run from the stored bids (reference; equals study 4's market up to bid rounding).

## Primary test
**H18: hybrid − dense_rerank > 0**, accuracy pooled over the three budgets (per question: mean correctness over budgets).
One-sided; 10,000-sample paired cluster bootstrap by novel (seed 20261214); p = share of bootstrap means ≤ 0.
**Supported if p < 0.05.** One primary test, so no multiplicity correction. Report the estimate with its 95% two-sided CI either way.

## Secondary (descriptive, no claims)
hybrid − market_r; hybrid − rerank_all; rerank_all − dense_rerank; each per budget; and against study 4's stored `dense` and `bm25`.

## Power (stated before running)
On DetectiveQA the hybrid − dense_rerank difference was +1.7 points. With 229 questions the 95% CI half-width is expected to be about
3 points, so an effect of that size would probably **not** be detected; the test can only support H18 if the effect on InfiniteBench is
larger (study 4's market − dense was +3.8). An unsupported result is reported as "no reliable advantage", not as evidence of no effect.

## Cost
AWS g6e (cheapest available type), hard cap **$8** (author's approval, 14 Dec).
