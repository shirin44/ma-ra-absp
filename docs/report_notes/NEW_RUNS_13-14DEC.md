# New runs, 13–14 December: what they are and what they found

Generated from the result files (`results/*/summary.json`) by script; no number typed by hand. All on DetectiveQA, the same 594 questions on 62 novels as study 5, budgets 2,000 / 4,000 / 8,000 words, accuracies pooled over the three budgets. Brackets: 95% CI from a paired cluster bootstrap by novel. Reference points from study 5: **market 63.9%**, **dense retrieval + reranker 65.8%**, BM25 57.7%.

Runs 1 and 5 were registered in advance; runs 2–4 are **exploratory** (designed after seeing study 5's results on the same questions, so gains are optimistic). Total AWS cost of the five: about $34.

## 1. Study 5 Part B: a second model family [registered]
**What:** the whole study 5 setup with no Qwen model: Mistral-Nemo 12B decides, Phi-3.5-mini agents bid. Tests whether the market's advantage depends on the model family.
**Result:** market 55.3%, dense + reranker 56.3%, BM25 48.3%, question only 24.6%.
- **H17 supported:** market − BM25 = +7.0 [+4.8, +9.3] points (Qwen, H14: about the same size).
- Market − dense + reranker = -1.1 [-3.6, +1.4]: a tie, as with Qwen.
- This model gets *worse* with more text (market 59.1% at 2,000 words, 52.0% at 8,000), so tight budgets help it.
**Takeaway:** the market's gain over lexical retrieval generalises across model families.

## 2. Market with reranker relevance [exploratory]
**What:** the market's sentence score is bid × relevance, where relevance came from BM25. Here relevance comes from the same cross-encoder reranker the strongest baseline uses. Control: the reranker applied to all passages (no agents).
**Result:** market with reranker relevance 65.3% vs dense + reranker 65.8%: -0.4 [-2.7, +1.7]; vs the original market +1.4 [-1.3, +4.0].
**Takeaway:** swapping in a better relevance signal brings the market level with the best retriever but not past it.

## 3. Gold-evidence oracle [exploratory, diagnostic]
**What:** give the decision model the annotated gold clue paragraphs, to ask whether finding evidence or reasoning over it is the limit. Three conditions: clues only; clues topped up to the budget with the reranker's best passages; clues + the answer paragraph (reported separately because it may state the answer).
**Result:** clues only 53.0% (question only: 35.0%); clues + reranker fill 67.3%; clues + answer paragraph 72.9%.
- Clues + fill − dense + reranker = +1.5 [+0.3, +2.8]: perfect clue finding adds only about 1.5 points over the best selector.
- Clues alone − dense + reranker = -12.7 [-17.4, -8.1]: the clue sentences alone are not enough; the model needs the surrounding story.
**Takeaway:** on real novels with good selectors, the **decision model's reasoning is the main limit**, not evidence finding. Contrast with RQ1 (synthetic policies), where missing clauses caused most errors.

## 4. Hybrid and small agents [exploratory]
**What:** (a) hybrid: the 3B market selects half the budget, the reranker fills the rest; (b) the market with 0.5B agents instead of 3B (6× smaller), with BM25 or reranker relevance. Asks whether bids and retrieval are complementary and whether cheap agents suffice.
**Result:**
- **Hybrid 67.5%, the best selector tested:** − market +3.5 [+1.5, +5.6]; − dense + reranker +1.7 [-0.2, +3.6] (at 2,000 words +3.7 [+0.8, +6.7]). It equals the oracle's clues + fill (67.3%).
- **0.5B agents with reranker relevance 65.1%:** − 3B version -0.2 [-2.6, +2.2]; − dense + reranker -0.7 [-2.4, +1.0]. No loss from much smaller agents.
- 0.5B agents with BM25 relevance 60.1%: − 3B market -3.8 [-6.1, -1.6].
**Takeaway:** the agents' bids carry information the reranker does not: combined, they reach the oracle level; and with a reranker for relevance, the agents can be 6× smaller, which narrows the compute gap to dense + reranker.

## 5. Registered check of the hybrid on fresh data (H18) [registered, 14 Dec]
**What:** the hybrid, fixed exactly as above, against dense + reranker on study 4's 229 InfiniteBench questions (never used for either), with the test written and tagged before running.
**Result:** hybrid 78.9%, dense + reranker 78.2%, study 4's market 78.2%. **H18 not supported:** +0.7 [-2.5, +3.8], one-sided p = 0.33. The hybrid still beats plain dense retrieval (+4.5 [+1.6, +7.4]) and BM25 (+7.3 [+3.4, +11.5]).
**Takeaway:** the hybrid's DetectiveQA edge did not replicate; on InfiniteBench too the market, the hybrid and dense + reranker are level.

## In one paragraph
The market beats lexical retrieval and LongLLMLingua on two model families (registered), and ties dense retrieval with a reranker. It does not beat that baseline on its own, even with reranker relevance. Combining its bids with the reranker gave the best DetectiveQA selection (67.5%, level with a gold-clue oracle), but a registered check on fresh InfiniteBench questions did not confirm an advantage over dense + reranker (H18 not supported). With reranker relevance the agents can shrink to 0.5B without loss. Beyond the strongest selectors, the decision model, not the evidence, limits accuracy.
