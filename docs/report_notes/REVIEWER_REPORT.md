# Mock reviewer report: "MA-ABSP: A Multi-Agent Evidence Market for Decisions on Documents Too Long to Read"

*Written 8 December 2026 (UTC+7) against `docs/paper/main.pdf` as of commit `281ee6e` (13 pages). It is a critique only: nothing in the
paper was changed. Each point says whether study 5 (now running) answers it, or what would.*

**Overall, as a reviewer would put it:** a careful, unusually honest empirical paper. The pre-registration across four studies,
committing raw outputs before analysis, unseen data for each study, and reporting negative results are real strengths, and few
submissions have them. The weaknesses are in the **framing** (is this a market?), the **baselines**, and **generality**. Likely score
as it stands: weak accept to borderline at a good venue. Study 5 targets the main objections.

---

## Major concerns

### M1. The "market" may not be doing the work, and the paper partly says so itself
- On novels, ranking whole chunks by bid alone scored **80.6 vs the market's 78.2**. The Discussion's own explanation is that "the
  agents' judgement of which chunks matter carries most of the value".
- Yet the Discussion section "Why the market, and not a ranking" claims that **"the cap per agent is what makes it a market:
  without it, a few confident agents would take the whole budget"**. No experiment removes the cap, and bids-only has no cap and did
  better. A reviewer will read this as an untested claim that the paper's own data contradicts.
- **Study 5 answers this directly:** M2 (bids only), M3 (no cap) and M1 (the same LLM as a passage reranker), with the reading of each
  outcome fixed in advance. Until then, soften the cap claim.

### M2. The theory is correct but thin, and its objective isn't accuracy
- Proposition 1 is Edmonds' greedy algorithm over a polymatroid; Proposition 2 is the knapsack greedy bound with caps. Reviewers will
  call this a restatement of known results.
- The objective Σ dᵢwᵢ (bid × BM25 × length) is a heuristic proxy. "99.3% of the optimum" is the optimum *of that proxy*, so it says
  nothing about accuracy. The paper does say "these guarantees concern the values the agents report, not accuracy". **Move that
  sentence next to the 99.3% claim in the abstract,** or drop the 99.3% from the abstract.
- **Suggested framing:** the propositions show the clearing rule is a principled, near-optimal allocator *given* the agents'
  valuations, which separates allocation error from valuation error. That framing is defensible; "the market is optimal" is not.

### M3. Agents are cooperative and truthful by construction, but the language is mechanism design
- "Private information", "market", "price", "rent" and Contract Net / Wellman invite the question: **what about incentives?**
  The agents are copies of one model with no utility, so they cannot misreport.
- **Fix (one paragraph):** say explicitly that the price is a *coordination* device (a decomposition of a global allocation),
  not an incentive mechanism. Truthfulness holds trivially because the agents are cooperative. Strategic bidding is out of scope.

### M4. Baselines
| Baseline | Concern | Status |
|---|---|---|
| Chain of Agents | 3B workers with a 14B manager scored 36.7, barely above **question-only 35.8**. Reviewers will say the implementation is broken or handicapped. | **Study 5 Part C:** 14B throughout, the same 30 questions. |
| LongLLMLingua | Cited as "the closest", never run. | **Study 5 Part A (H16)**, with the official package. |
| Retrieve-then-rerank | bge-base with no reranker is not the 2024 state of the art. | **Study 5 Part A (H15)**, bge-reranker-v2-m3. |
| LLM reranker | Needed to answer M1 above. | **Study 5 Part A (M1).** |
| Long-context reading | Qwen2.5 has 1M-token variants. "Too long to read" is a cost argument, not a hard limit. | **Study 5 Part C:** 7B-1M reading whole novels against the same 7B reading the market's evidence. |

### M5. Generality
- One model family (Qwen2.5). *Study 5 Part B would answer it, but you did not approve B; it stays a stated limitation unless approved.*
- Multiple choice only, and the agents see the options. *Not addressed by study 5 (DetectiveQA is also multiple choice). This stays a
  limitation; an open-ended benchmark would be the next study.*
- The decision-critical-evidence story (H1, critical clauses) rests on synthetic policies written with an AI assistant. **Study 5
  measures clue recall on real novels (DetectiveQA's gold clue paragraphs).** That is the first real-data evidence measure.

### M6. The abstract mixes the two versions of the method
- "+6.5 over ABSP" and "+9.4 critical clauses" are the **word market** (study 1); "+2.8 over BM25" is the **sentence market** (study 2).
  A reader will assume all three describe the final method.
- The final method's gain over ABSP is larger (**+11.9 in study 2**) and isn't in the abstract. Either use the final method's
  numbers throughout, or label the word-market numbers as the first version.

---

## Minor concerns
1. **The hypothesis numbering jumps from H1 to H4.** A reviewer will ask where H2 and H3 are, which surfaces exactly what you chose to
   drop. Renumber the paper's hypotheses (H1, then H2…) and give a mapping to the registered names in the appendix, or say once that the
   registered numbering is kept.
2. **Table 1, H9 and H10 show "+0.0 [+0.0, +0.0]".** That looks like a bug until the reader finds that τ = 0 makes the methods identical.
   Put "identical by construction (τ = 0)" in the table.
3. **Memorisation.** Question-only accuracy on novels is 35.8% (chance is 25%). The report has the analysis on the 147 questions the decider
   gets wrong without text (market − BM25 +7.0 there), but the paper doesn't mention it. One sentence would pre-empt the objection.
4. **Flat market accuracy across budgets on novels** (77.7 / 78.6 / 78.2), while bids-only rises to 84.3 at 8,000 words. A reviewer will
   ask why more budget doesn't help the market. A plausible, testable answer is fragmentation: the market buys scattered sentences,
   bids-only buys contiguous chunks. *This can be measured post hoc from stored bids, at no GPU cost (see "Next" below).*
5. **The cost claims are about compute, not time.** "The agents run in parallel, unlike Chain of Agents" is asserted without latency
   numbers. Either report wall-clock time or say "parallelisable".
6. **No results figure.** Seven tables and one H1 figure. `results/posthoc/fig_s4_accuracy_compute` and a budget-sweep figure exist now.
7. **Section heading:** the rubric asks for "Evaluation & Discussion"; the paper says "Discussion".
8. **H1 section length.** The pilot and criteria history (1.5B model, temperature 3.92) is a lot of main-text space for a preliminary
   result. It could move to the appendix.
9. **Reference [1] is anonymised.** Reviewers can't check the base algorithm. That's fine for anonymity, but the method section must
   describe ABSP fully enough to stand alone (it mostly does).

---

## What the new post-hoc figures add (`results/posthoc/`, committed `bada9d4`)
- **Accuracy against compute (study 4):** the **0.5B market (76.6, at about 6% of reading the whole novel with 14B)** beats dense retrieval
  (74.4) and BM25 (71.6). The 3B market and bids-only cost the same. This turns "the agents read everything" from a weakness into
  a trade-off a reviewer can see.
- **Gain over BM25 against the compression factor:** the gain is larger on the novels (budgets 10 to 100 times smaller than the document)
  than on QuALITY. But **no within-study slope is reliable** (study 4: +2.5 points per doubling, [−1.1, +6.7]), and the pooled slope
  (+1.2 [+0.1, +2.4]) confounds data with decider. Safe wording: "the gain is larger on far longer documents", not "the gain grows
  with compression".

## Next (no GPU needed)
- **Fragmentation analysis for minor point 4:** recompute the market's and bids-only's selections from study 4's stored bids, then count
  contiguous segments and words per segment, and relate them to accuracy. Descriptive and cheap. It would explain the flat budget curve,
  and it ties in with the M2/M3 mechanism tests in study 5.
