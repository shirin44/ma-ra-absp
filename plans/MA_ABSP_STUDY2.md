# MA-ABSP study 2: the market trades whole sentences (pre-registered)

Written on 7 December 2026, after the final study (`plans/MA_ABSP_STUDY.md`, report in `results/mabsp_study/report/`) and before any
study 2 run. Nothing below has been run on the data named here.

## 1. Why
The final study supported H4, H5 and the credit rule: the word-level market beat ABSP and beat the same scorer without agents.
But BM25 sentence retrieval matched or beat it: QuALITY −2.3 [−5.2, +0.7]; long policies −27.7 [−33.6, −21.9] in accuracy,
with BM25 keeping 95% of critical clauses. Every word-level method hands the decider broken text. The second round hurt
(QuALITY −1.8, policies −5.1), so study 2 uses one round.

**Question:** do the chunk agents' bids add value over the strongest single-agent selector when the market trades whole sentences?

One exploratory check was made on the final study's policies (already used data, no decider). Sentence market with bid × BM25
kept 92.9% of critical clauses, against 94.7% for BM25. It decided nothing below.

## 2. Method (MA-ABSP-S)
Chunk agents (Qwen2.5-3B, about 400 words each, the same BID prompt as the final study) bid b_c = P(YES).
Sentence s in chunk c has value per word d_s = b_c · r_s, where r_s is a relevance score.

The auctioneer sets one price λ per word. Each agent offers every sentence with d_s ≥ λ, up to half its chunk's words. λ falls until
the budget B is filled. Implementation: buy sentences in decreasing d_s, and skip one that does not fit the remaining budget or
its chunk's cap (greedy knapsack, `sentence_market` in `src/maraabsp/experiments/mabsp_study2.py`).

| Name | Selection |
|---|---|
| `market_sent_bm25` | r_s = BM25 score of s against question + options (raw) |
| `market_sent_qabsp` | r_s = mean question-aware ABSP score of s's words, normalised to mean 1 within the chunk |
| `bm25` | top BM25 sentences that fit B (single agent; the final study's baseline) |
| `question_absp_sent` | top sentences by mean question-aware ABSP score (single agent) |
| `market_word` | the final study's one-round word market (reference) |
| `absp` | published ABSP, words (reference) |
| `full` | the whole document |

Budgets 10%, 20% and 30% of words, as in the final study. Decider Qwen2.5-7B, argmax, the same prompts.

## 3. Data (not used before)
| Domain | Items |
|---|---|
| **QuALITY** | dev v1.0.1 (htmlstripped; same SHA-256), **file rows 85 to 230, minus the rows of the 2 articles that also appear in rows 1 to 84: 72 articles**, all their questions |
| **Long policies** | `data/mab_policy2.jsonl`: the final study's generator and settings with seed + 91; 269 cases, 144 clusters; SHA-256 `6b6523a1769991d5ac4f3d3af08023cec753d89650b85831bb9ba3c56244e487`. No context and no (context, query) pair is shared with `mab_policy` (checked) |

## 4. Tests (paired cluster bootstrap by article / cluster, 10,000 resamples, seed 20261207; accuracy pooled over the three budgets)
**Primary family (QuALITY), Holm at α = 0.05, one-sided bootstrap p = share of resamples with difference ≤ 0:**
- **H7:** `market_sent_bm25` − `bm25` > 0. The agents add value over the strongest baseline, with the same relevance score.
- **H8:** `market_sent_qabsp` − `question_absp_sent` > 0. The agents add value over question-aware ABSP at sentence level.

**Secondary (reported, no claims):**
- the same two differences on policies (accuracy and critical clauses kept)
- `market_sent_*` − `market_word` (the effect of the unit)
- `market_sent_*` − `absp`
- per-budget tables, and costs

**How the paper uses this:**
- **If H7 holds:** the sentence market becomes the paper's method. It is presented as the revision that study 1's results led to, and both studies are reported.
- **If H7 fails:** the paper keeps study 1's method and says plainly that BM25 sentences match it.
- **In either case:** both studies' numbers are reported.

## 5. Run rules
- One AWS session, stage `mabsp2`: rows are written per item, and a restart skips finished items.
- A `--limit` debug run uses QuALITY **train** questions and the final study's (already used) policies, and writes to
  `results/mabsp_study2_debug`. It is a technical check only.
- The raw rows are committed before the report (`python -m maraabsp.experiments.mabsp2_report`) is run.
