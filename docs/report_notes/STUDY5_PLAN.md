# Study 5: the new plan, in plain language

*8 December 2026 (times UTC+7). The full technical plan is `ma-ra-absp/plans/MA_ABSP_STUDY5.md`. It is still a **draft**: it becomes the
pre-registration once the technical check (running since 3:47 pm) has passed. You chose parts A and C (see the end).

## Why a fifth study
Studies 1 to 4 show the market beats ABSP, BM25, truncation and dense retrieval. A conference reviewer would still raise four objections:

| # | Objection | Why it's fair |
|---|---|---|
| 1 | "It's just LLM reranking, not a market." | On the novels (study 4), sorting chunks by the agents' bids alone did slightly better than the full market (80.6 vs 78.2, not significant). |
| 2 | "Your baselines are weak." | Dense retrieval had no reranker. LongLLMLingua, the closest competitor, was cited but never run. Chain of Agents used small 3B workers and barely beat the decider with no text at all (36.7 vs 35.8). |
| 3 | "Does it generalise?" | Every model is Qwen; there are only two real benchmarks. |
| 4 | "Do you actually keep the right evidence?" | Our only evidence measure is on synthetic policies. |

Study 5 is designed to answer all four.

## The new data: DetectiveQA
- **What it is:** 600 multiple-choice questions on 62 detective novels (about 67,000 words each). Apache-2.0, free to download, never used in this project. Paper: arXiv 2409.02465 (verified).
- **Why it's ideal:** every question is annotated with the **paragraphs that hold its clues**. So for each method we can measure whether it kept the deciding evidence, in real novels.
- **Cleaning rules, fixed in advance:**
  - 5 questions are dropped: one file repeats another novel's questions under different names.
  - 4 exact repeats are dropped.
  - That leaves about **591 questions**.
- **Risk:** most novels are Agatha Christie, so the model may know them. We measure this (the "no text" baseline) and report every result again on the questions the model can't answer from memory.

## What we test

### Part A: main tests (Qwen2.5-14B decider, Qwen2.5-3B agents; budgets of 2,000, 4,000 and 8,000 words)
**Does the market beat strong baselines?** One-sided, with Holm correction:
- **H14:** market vs BM25 (replicates our earlier wins on a third benchmark)
- **H15:** market vs **retrieve-then-rerank** (bge retrieval plus the bge-reranker-v2-m3 cross-encoder: the standard modern RAG pipeline)
- **H16:** market vs **LongLLMLingua** (the official package, in its own environment because it needs an older library version)

**What does the market itself add?** Two-sided, with the reading of each outcome written down in advance:
- **M1:** market vs **the same 3B model ranking every 100-word passage** (an LLM reranker with no price).
  - If the market wins: the price and the bid × relevance combination add value.
  - If it's a tie: the market matches a reranker for about half the reading cost.
  - If the reranker wins: the agents' judgement is what matters, not the market.
- **M2:** market vs **bids only**: the study 4 surprise, now as a real test.
- **M3:** market vs **the market without its 50% per-chunk cap**.

**Evidence (reported, no claims):** clue recall for every method, whether the answer paragraph was kept, and accuracy when none, some or all clues were kept.

### Part B: another model family
- **H17:** the market vs BM25 with **Mistral-Nemo-12B deciding and Phi-3.5-mini bidding**. Both are free and ungated; Llama and Gemma would need a token.

### Part C: fixing baselines and showing cost (no claims)
- **Chain of Agents done properly:** 14B models throughout, as in its paper, on study 4's 30 questions and one question per DetectiveQA novel.
- **"Why not just read the whole thing?":** Qwen2.5-7B-Instruct-1M reads each whole novel, compared with the same model reading only the market's evidence. This gives an accuracy-vs-compute chart.
- **Study 4 cap check:** the market without its cap, on study 4's stored bids (exploratory; study 4's results are already known).

## Order, time and cost (g6e.xlarge, about $1.86 an hour)
| Step | What | Time | Cost |
|---|---|---|---|
| 1 | Technical check (old QuALITY articles; nothing analysed) | ~45 min | ~$1.50 |
| 2 | Part A, then commit the raw rows unread and run the report | ~12 h | ~$22 |
| 3 | Part B | ~4 h | ~$8 |
| 4 | Part C | ~6 h | ~$11 |
| | **Total** | **~22 h** | **~$43** (~$50 if only g6e.2xlarge is available) |

Each part is committed and reported before the next starts, so we can stop after any part.

## What's already done (8 Dec)
- **Code:** `mabsp_study5.py` (data, all methods, parts A–C), the analysis script `mabsp5_report.py`, the LongLLMLingua script and its environment, and the AWS stages (`mabsp5dbg`, `mabsp5a`, `mabsp5b`, `mabsp5c`).
- **Tests:** all 105 pass.
- **Checked locally:**
  - Official LongLLMLingua runs, but only with transformers 4.46.3 (newer versions crash).
  - The whole-novel reader gives exactly the same answer probabilities as a direct read, while reusing one cached copy of the novel.
  - Mistral-Nemo needs a tokenizer fix flag, which is now set.
  - All models score the answer letters as single tokens.

## Your decision (made 8 Dec): technical check + Part A + Part C (about $35). Part B is not run unless you approve it later.
Which parts do you want registered and run?
- **A only:** about $24 with the check. Answers objections 1, 2 (partly) and 4.
- **A + C:** about $35. Adds the fair Chain of Agents and the compute chart.
- **Everything:** about $45. Adds the second model family.
