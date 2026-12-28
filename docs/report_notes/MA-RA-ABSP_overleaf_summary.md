# MA-ABSP: everything needed to write the report in Overleaf

*Updated 13 December 2026, 2:00 pm (UTC+7). This file is kept up to date after every step. You write the paper; this folder
holds the facts, numbers, figures, tables and references it needs.*

**This folder:**
| Item | What it is |
|---|---|
| `MA-RA-ABSP_overleaf_summary.md` | this file: the story, method, every result, figure list, reviewer points, status |
| `figures/` | the six figures the report needs, PDF only; list in `FIGURES_AND_TABLES.md` |
| `tables/` | the eight tables the report needs (LaTeX); list in `FIGURES_AND_TABLES.md` |
| `reports/` | full generated text reports, for reading |
| `FIGURES_AND_TABLES.md` | every figure and table: where it goes and what it shows |
| `references.bib` | the 19 verified references (all checked; cite only these) |
| `REVIEWER_REPORT.md` | full mock reviewer report on the 8 Dec draft (summary in section 10) |
| `NEW_RUNS_13-14DEC.md` | short summary of the four runs of 13–14 Dec: what each is and what it found |
| `DRAFT_CHECK_13DEC.md` | check of the 13 Dec Overleaf draft against the results: what to change (study 5, inconsistencies, references) |
| `STUDY5_PLAN.md` | plain-language plan of study 5 (status in section 11) |

Refresh figures and tables from the repo with `bash scripts/sync_overleaf.sh` (run in `ma-ra-absp/`).

**Status:**
- **Studies 1 to 4 and H1 are final.**
- **Study 5 is final** (section 11): Part A H14 and H16 supported, H15 not, no mechanism effect; Part C descriptive (CoA with 14B still well below the market; a 1M-context model reading everything is slightly better but reads every token; the cap does not help). Study 5 total cost under the $35 cap: see PROGRESS session 32.
- **Still to do:** the paper (yours), the presentation with slide numbers and rubric headings, the demo, and the anonymous submission copy.
- **Deadline:** 17 Jan 2027, for the report, the presentation and the demo.

**Rules for writing:**
- **Status tags:** **[final]** = pre-registered, can go in the paper; **[preliminary]** = early screen, motivation only or leave out; **[pending]** = not finished, write no numbers.
- **Numbers:** use the macros in `tables/numbers.tex` (or copy from the generated tables), not hand-typed numbers.
- **Be honest about negative results** (BM25 matching study 1, the second round not helping).
- **Leave out the exploratory dead ends** (old H2, H3, H3b, decomposition and veto designs).
- **Rubric sections, in order:** Research Statement, Introduction, Related Work, Methodology, Results, Evaluation & Discussion, Conclusion, References.

---

## 1. The story in one paragraph
Language models increasingly make decisions from long documents: policies, reports, contracts, novels.
To save cost, or because the document doesn't fit, it is **compressed** before the decider reads it.
ABSP, our base algorithm, keeps the words that a small proxy model attends to most.
But a decision can depend on a few words that ABSP throws away, because ABSP never looks at the question being decided.
We first show that this is a real problem: on a controlled policy benchmark, **43% of correct decisions go wrong after compression [final]**.
Putting back the dropped critical clause fixes about two thirds of those errors.

We then turn compression into a **multi-agent market (MA-ABSP)**:
- Agents each read one 400-word chunk and **bid** their estimated probability that the chunk helps answer the question.
- Each sentence's value per word is its chunk's bid × its BM25 relevance.
- One **price** clears the shared word budget: whole sentences are bought best value first, with each chunk capped at half its words.
- **Theory:** the clearing rule solves the relaxed selection problem exactly (Proposition 1, polymatroid greedy). With whole sentences it loses at most a (1 − s/κ) factor (Proposition 2). On real data it reaches 99.3% of the optimum.

Four pre-registered studies, each on unseen data [all final]:
1. **Study 1 (word market):** beats ABSP by **6.5 points** on QuALITY and beats the same scoring without agents by **3.6**, so the agents add value. Two honest limits:
   - plain BM25 sentences match it, because word-level selection breaks sentences;
   - a fixed second round hurt.
2. **Study 2 (whole sentences, the final method):** beats BM25 by **2.8 [+1.4, +4.1]** and ABSP by **11.9**. Here BM25 and the market share the same relevance score, so the gain is the agents' bids.
3. **Study 3 (adaptive second round):** **did not help**; tuning chose "never", so the method stays one round. The study **replicated the gain over BM25** on 100 further articles (+1.3 [+0.2, +2.5], secondary).
4. **Study 4 (novels too long for the decider, 55,000 to 560,000 words, Qwen2.5-14B decider):** the market beats middle truncation by **+26.9**, BM25 by **+6.6** and dense retrieval by **+3.8** (all supported). On a 30-question subset it beats Chain of Agents by **+44.4**, using a fraction of the compute.

```
   Long document ──► compress to a word budget ──► LLM decides
                         │
     ABSP:      keeps words the proxy attends to (ignores the question)
     MA-ABSP:   chunk agents bid; one price buys whole sentences by bid × relevance
```

---

## 2. Research statement (rubric: "Research problem and goal", 7 pts)
- **Problem:** decision-making by LLMs under a context budget. Compression must decide which evidence the decision-maker gets to see,
  and query-blind compression loses the evidence a decision depends on.
- **Why it matters:**
  - LLM compression of financial documents can change downstream decisions while the output stays fluent (`lee2026summaries`).
  - In a controlled study, an agent deleted emails without approval in 30 of 100 sessions after its context was compacted, and in none before.
    In 28 of the 30, compaction had dropped the constraint (`wang2026compaction`).
- **Goal:** modify ABSP into a **multi-agent compression mechanism** that allocates a fixed word budget to the evidence the decision needs,
  and show that it decides more accurately than ABSP at the same budget.
- **Research questions:**
  - **RQ1:** Does compression change decisions, and is it because decision-critical text is dropped? (answered: yes, H1)
  - **RQ2:** Does allocating the budget through a multi-agent auction beat ABSP and simple retrieval at the same budget?
    (answered: yes. Against ABSP: studies 1–2. Against BM25: studies 2–4. Against dense retrieval and Chain of Agents: study 4.)
  - **RQ3:** Does **interaction** between agents (a second round with the decider's feedback and shared evidence) add value beyond one round of bidding?
    (answered: no; studies 1 and 3. The final method is one round.)
- *In the paper, the Research Statement states the research question and points to H1 and studies 1–4; the RQ1–RQ3 split above is a planning aid.*

---

## 3. Introduction (content)
- **The running example:** a \$750 emergency medical expense. Claims over \$500 need a manager's authorization, but emergency medical
  expenses are exempt. If compression keeps the rule and drops the exemption, the decision flips to a wrong rejection.
  Figure: `figures/fig_running_example` (illustrative, not a result).
- **Why it matters:** the two cited incidents above.

- **Then:** "from one scorer to many agents", the research question (H1 and studies 1–4), and four contributions (see also section 12):
  1. Evidence that compression changes decisions because it drops critical text (H1, pre-registered).
  2. **MA-ABSP:** ABSP reformulated as a sentence market, with Propositions 1–2.
  3. Four pre-registered evaluations on unseen data (QuALITY, long policies, InfiniteBench novels), against ABSP, question-aware ABSP, BM25, dense retrieval, truncation, LLMLingua-2 and Chain of Agents.
  4. An honest analysis of what matters: the unit of evidence (words vs sentences), interaction between rounds (in two designs it does not help), and cost.

---

## 4. Related work (content)
All 19 entries in `references.bib` (this folder) are verified:

| Topic | Citations |
|---|---|
| Context compression | ABSP (`absp2026`, the base algorithm), LLMLingua (`jiang2023llmlingua`), LLMLingua-2 (`pan2024llmlingua2`), LongLLMLingua (`jiang2024longllmlingua`), AttentionRAG (`fang2025attentionrag`) |
| Why it matters | `lee2026summaries`, `wang2026compaction` |
| Long-context reliability | Lost in the middle (`liu2024lost`) |
| Retrieval | RAG (`lewis2020rag`), BM25 (`robertson2009bm25`), BGE / C-Pack (`xiao2024cpack`) |
| Multi-agent long inputs and benchmarks | Chain of Agents (`zhang2024chain`), QuALITY (`pang2022quality`), InfiniteBench (`zhang2024infinitebench`) |
| Markets and allocation | Contract Net (`smith1980contract`), market-oriented programming (`wellman1993market`), knapsack (`kellerer2004knapsack`), Edmonds' polymatroid greedy (`edmonds1970submodular`) |
| Models | Qwen2.5 (`qwen2024technical`) |

Study 5 adds LongLLMLingua (already in the bib), bge-reranker-v2-m3 and DetectiveQA; their citations must be verified before use.

---

## 5. Methodology, part 1: the base algorithm and the problem (ready)

### 5.1 ABSP, the base algorithm
- A small proxy model (DistilGPT2) reads the text in 480-token windows.
- Each word j gets an attention score: the average attention it receives from later tokens, normalised by how many tokens can attend to it:

  &nbsp;&nbsp;&nbsp;&nbsp;γ_j = (1 / (T − j + 1)) · Σ_{i ≥ j} Ā[i, j]

- ABSP keeps the top ⌊rn⌋ words (r = kept ratio, n = number of words), in their original order.

**Weaknesses that motivate the modification:**
1. **It ignores the question.** The same words are kept whatever decision has to be made.
2. **Its budget is spread blindly.** Every window competes on the same attention scale, whether or not it contains relevant evidence.
3. **Measured consequence (H1):** it drops the clause that decides the case.

### 5.2 Decision setting
- A document D, a question q with options (A, B, C, D; for policies: permitted / forbidden / missing information), and a word budget B = ⌊r · |D|⌋ with r ∈ {0.1, 0.2, 0.3}.
- A decider (Qwen2.5-7B-Instruct in H1 and studies 1–3; Qwen2.5-14B-Instruct in study 4, with word budgets of 2,000 / 4,000 / 8,000) reads the kept text and picks the option with the highest next-token probability.
- **Measures:** accuracy; agreement with the full-document answer; tokens read by the decider and by the agents.

### 5.3 The controlled policy benchmark (used for H1)
- Synthetic policies with an executable ground-truth rule, counterfactual pairs that flip one fact, and gold critical clauses.
- **Limitation to state:** synthetic, written by one author. This is why the main method is evaluated on a real dataset (QuALITY).

---

## 6. Methodology, part 2: the proposed method, MA-ABSP

### 6.1 The agents (final method: one round, whole sentences)
| Agent | Sees | Does |
|---|---|---|
| **Chunk agents** (one per 400 words; Qwen2.5-3B, or 0.5B as a variant) | only their own chunk, the question and the options | bid P(YES: "this chunk helps"); offer whole sentences whose value per word is at least the price |
| **Auctioneer** | only the bids and offers (numbers) | owns the budget; lowers the price until the budget is filled; caps each chunk at 50% of its words |
| **Decider** (Qwen2.5-7B, or 14B in study 4) | only the sentences bought, in document order | makes the decision |

For the paper: Algorithm 1 (greedy clearing), figure `fig_market`, Propositions 1–2, the design variants that were tested (word market, second rounds) and cost.
Subsections 6.2–6.5 below are the history of how the method got there.

### 6.2 The protocol as registered in study 1 (two rounds; see 6.4 and 6.5 for the revisions)
```
Round 1                                         Round 2
───────                                         ───────
chunk agents ──bids b_c──►  auctioneer          decider ──"it's B or D"──► all agents
             ◄──price λ1──  (half the budget)   auctioneer ──evidence won so far──► all agents
chunk agents ──words with value ≥ λ1──►         chunk agents ──new bids b'_c──► auctioneer
                    │                                       (only for NEW evidence that separates B and D)
                    ▼                           auctioneer ──price λ2──► agents  (rest of the budget)
             decider reads round-1 evidence     chunk agents ──words with value ≥ λ2──►
                                                                    │
                                                                    ▼
                                                decider reads all evidence ──► final answer
```

### 6.3 Formal model (the "theoretical foundation" the brief asks for)
> **Final:** the formal model of the final method (the sentence market) has two propositions. Full proofs are in the repo at `docs/theory_sentence_market.md`;
> both are checked numerically (LP solver and brute force) in `tests/test_market_theory.py`.
> - **Proposition 1:** with divisible sentences, the market's clearing rule solves the selection problem **exactly** (polymatroid greedy, Edmonds).
>   The dual gives one price per word plus a scarcity rent per chunk.
> - **Proposition 2:** with whole sentences, value ≥ (1 − s/κ) × optimum, where s is the longest sentence and κ = min(budget, chunk cap).
> - **Measured on real data** [final, post-hoc, descriptive]: on study 3's 1,667 QuALITY questions, the market reaches on average 99.3% of the LP optimum (5th percentile 97.7%, worst 80.9%). Macros `\GapMean`, `\GapFive`, `\GapMin`.
> - The word-level model below is study 1's first version; keep it only as background.

**Word values.** Each word w in chunk c gets a value

&nbsp;&nbsp;&nbsp;&nbsp;v_w = b_c · s_w

- b_c ∈ [0, 1] is chunk agent c's bid: its estimated probability that its chunk helps answer the question.
- s_w is the word's **question-aware ABSP score**: the attention w receives from the question and options, placed after its window,
  normalised to mean 1 within the chunk. *(This is the single-agent modification of ABSP's γ_j.)*

**The allocation problem.** Choose x_w ∈ {0, 1} to

&nbsp;&nbsp;&nbsp;&nbsp;maximise Σ_w v_w x_w&nbsp;&nbsp; subject to&nbsp;&nbsp; Σ_w x_w ≤ B&nbsp;&nbsp; and&nbsp;&nbsp; Σ_{w ∈ c} x_w ≤ κ |c| for every chunk c (κ = 0.5).

**Decentralised solution through a price.** The Lagrangian of the budget constraint is

&nbsp;&nbsp;&nbsp;&nbsp;ℒ(x, λ) = Σ_w v_w x_w − λ (Σ_w x_w − B).

For a given price λ, each agent solves its own part independently: supply word w if and only if v_w ≥ λ, up to its cap.
The auctioneer lowers λ until supply fits the budget. Every word costs one unit of budget, so this clearing price gives the
**optimal** allocation. Agents only send numbers (bids and offers), not text, until their words are bought.
*(Points for the report: the price is the multiplier on the budget constraint; complementary slackness says a chunk either supplies to its cap,
supplies exactly the words worth at least λ, or supplies nothing.)*

**Round 2.** The decider announces its two leading options (X, Y). Each agent rebids:

&nbsp;&nbsp;&nbsp;&nbsp;b'_c = P(chunk c has information, not already in the evidence won, that separates X from Y)

The market then clears again for the remaining half of the budget, with already-bought words excluded.
This makes each agent's value depend on the decider's state and on the other agents' supply, which is what makes it **interaction**, not parallel scoring.

**Cost model.** Cost per question = decider tokens × (cost per 7B token) + agent tokens × (cost per 3B token) + proxy tokens × (cost per DistilGPT2 token).
Report it honestly: the agents read the whole document, so MA-ABSP is **not cheaper than reading everything with the 7B yet**.
Smaller bidding agents are the planned fix.

### 6.4 Revision 1: trading whole sentences (MA-ABSP-S; study 2) [final: this is now the main method]
Study 1 found that word-level selection gives the decider broken text, while BM25 keeps whole sentences. The fix changes only the unit of evidence:
- Sentence s in chunk c has a value per word d_s = b_c · r_s, where r_s is a relevance score:
  - (a) BM25 of s against the question and options, or
  - (b) the mean question-aware ABSP score of s's words.
- At price λ, agent c offers every sentence with d_s ≥ λ, up to half its chunk's words. λ falls until the budget is filled.
  - This is a knapsack with sentence lengths as weights, solved greedily by value per word.
- **Fair test:** with (a), the only difference from BM25 is the agents' bids. If it wins, the agents get the credit.

```
 chunk agent 1: bid 0.92 ─┐   sentence values = bid × relevance
 chunk agent 2: bid 0.05 ─┼─► auctioneer: price λ per word ─► buy whole sentences, best value per word first
 chunk agent 3: bid 0.71 ─┘   (each chunk at most 50% of its words; stop at the budget B)
```

### 6.5 Revision 2: an adaptive second round (study 3) [final: tested, not adopted]
Study 1's second round hurt. The likely reasons:
- it saw only half the budget
- it ran even when the decider was confident
- it replaced the round-1 bids instead of adding to them

The tested fix:
1. Round 1 spends about 70% of the budget.
2. If the decider's top two answers are far apart (it is confident), the rest of the budget goes to the same market. This is identical to one round, so it can't do worse.
3. Only when the decider is torn do the agents rebid for sentences that separate its top two answers. This is a value-of-information rule: ask only when the answer could change.
4. The threshold is tuned on separate QuALITY train questions.
5. An ablation runs the same targeted round with BM25 alone and no agents.

Result (see 7.6): the tuning rule picked "never use the second round" for QuALITY, so the final method is the one-round sentence market of 6.4.

### 6.6 Why this counts as a multi-agent decision method (rubric mapping)
| Rubric need | Where it is met |
|---|---|
| Choose a published decision algorithm and modify it | ABSP; its question-blind, per-window budget is replaced by a market |
| Multi-agent coordination | private local information, a scarce shared resource, an auctioneer, price-based clearing, public announcements between rounds |
| Formal / mathematical model | the budgeted selection problem, the clearing price as its dual, Propositions 1–2, and the measured 99.3% of the LP optimum |
| Measurable improvement | accuracy at a fixed budget vs ABSP, BM25, dense retrieval and Chain of Agents, with cluster-bootstrap confidence intervals and Holm correction |
| Originality vs state of the art | Chain of Agents passes free-text summaries along a chain; question-aware compressors are single-agent; MA-ABSP allocates verbatim evidence through a price, with agents that never see each other's text |

---

## 7. Results

### 7.1 RQ1 / H1: compression changes decisions (pre-registered; supported) [final]
Qwen2.5-7B-Instruct, 300 new policy cases, argmax decisions.

Copied from the generated table `tables/tab_h1.tex` (use that table, or its macros, in the paper):

| Kept (r) | ABSP errors (%) | Random compression errors (%) | Matched errors | Fixed by oracle (critical clause) | Fixed by constraint placebo | Fixed by non-gold placebo |
|---|---|---|---|---|---|---|
| 0.2 | **43.3** [37.7, 48.8] | 55.0 | 129 | 64.3 [57.4, 71.3] | 28.7 [21.0, 36.6] | 16.3 [10.3, 22.6] |
| 0.4 | 32.3 [27.0, 37.7] | 41.7 | 95 | 66.3 [57.7, 74.7] | 27.4 [18.3, 37.1] | 14.7 [8.1, 22.1] |
| 0.6 | 27.7 [22.7, 32.7] | 30.0 | 78 | 64.1 [54.1, 73.6] | 25.6 [16.0, 35.9] | 9.0 [3.2, 15.7] |

*The oracle uses the correct answers to choose clauses: **a diagnostic upper bound, not a method**. Figure: `figures/fig_h1_retest`.
(An older table, `results/pilot/qwen7b_confirm/tables.md`, uses a different matching and gives slightly different numbers; use the generated one.)*

Exploratory paired differences (95% intervals): oracle minus a same-size placebo of other rule clauses was +35.7 [26.1, 45.2] points
at r = 0.2.

### 7.2 RQ2: MA-ABSP vs ABSP on real long documents [preliminary, feasibility screen]
QuALITY dev: 169 questions from 12 articles of about 4,500 words; 20% budget; Qwen2.5-7B decider.

| Method | Accuracy |
|---|---|
| Full article (reference, no compression) | 70.4% |
| **MA-ABSP, one round** | **60.9%** |
| Question-aware ABSP (single agent) | 55.6% |
| BM25 retrieval | 55.6% |
| ABSP (published) | 50.3% |

Article-level bootstrap (95%): MA-ABSP − ABSP = **+10.7 [+5.6, +15.8]**; MA-ABSP − question-aware ABSP = +5.3 [+1.0, +9.0];
MA-ABSP − BM25 = +5.3 [0.0, +11.1]. (`results/explore/quality_ci.txt`)

```
Accuracy at a 20% budget (preliminary)
Full article        |███████████████████████████████████  70.4
MA-ABSP (1 round)   |██████████████████████████████       60.9
Question-aware ABSP |███████████████████████████          55.6
BM25                |███████████████████████████          55.6
ABSP                |█████████████████████████            50.3
```

### 7.3 Second screen on 12 new articles: RQ2 and RQ3 [preliminary]
169 new questions from 12 articles not used before; same budget and models.

| Method | Accuracy |
|---|---|
| Full article | 75.1% |
| MA-ABSP, two rounds | 70.4% |
| MA-ABSP, two rounds without shared evidence | 70.4% |
| MA-ABSP, one round | 68.0% |
| ABSP (published) | 65.7% |
| BM25 retrieval | 65.1% |

Article-level bootstrap (95%): two rounds − one round = +2.4 [−3.2, +7.3]; two rounds − ABSP = +4.7 [−0.7, +10.3];
one round − ABSP = +2.4 [−4.0, +8.2]; two rounds − BM25 = +5.3 [+1.7, +9.0]; sharing evidence between agents added nothing (+0.0).

**What this means (be honest in the report):**
- On these articles ABSP was much stronger (65.7% vs 50.3% in the first screen), and the market's gain was smaller.
- The second round helped a little, but the interval includes zero; sharing evidence did not help. It also costs about 3× the agent tokens.
- Both screens point the same way (MA-ABSP ≥ ABSP), but the size of the gain is uncertain. The final pre-registered study needs many more articles.

### 7.4 Final pre-registered study (study 1) [final]
Plan: `plans/MA_ABSP_STUDY.md`. Report: `results/mabsp_study/report/REPORT.md`. Figure: `figures/fig_mabsp_budgets`. Table: `tables/tab_mabsp_s1.tex`.

**Data and setup:**
- 531 QuALITY questions from 31 articles not used before, and 266 long policies (144 clusters).
- Budgets of 10%, 20% and 30% of words. The decider is Qwen2.5-7B and the bidders are Qwen2.5-3B.
- Intervals are 95% paired cluster bootstrap, with each article (QuALITY) or case cluster (policies) as one cluster.

| Pre-registered test | Result (points) | Verdict |
|---|---|---|
| H4: MA-ABSP vs ABSP, QuALITY accuracy | +6.5 [+3.1, +10.0] | supported |
| H5: MA-ABSP vs ABSP, critical policy clauses kept | +9.4 [+4.4, +14.4] | supported |
| H6: gain at 10% larger than at 30% | +4.9 [−0.2, +10.5] | not supported |
| Credit: MA-ABSP vs the same scorer without agents (question-aware ABSP) | +3.6 [+1.3, +6.2] | supported |

**QuALITY accuracy (%)**

| Method | 10% | 20% | 30% | mean |
|---|---|---|---|---|
| Full article | 70.2 | | | |
| BM25 sentences | 61.8 | 63.7 | 63.8 | 63.1 |
| MA-ABSP, one round | 60.8 | 62.7 | 64.2 | 62.6 |
| MA-ABSP, two rounds | 59.1 | 60.5 | 62.9 | 60.8 |
| MA-ABSP, two rounds, 0.5B bidders | 55.0 | 59.7 | 59.3 | 58.0 |
| Question-aware ABSP | 53.3 | 57.8 | 60.5 | 57.2 |
| ABSP | 49.3 | 55.6 | 58.0 | 54.3 |
| LLMLingua-2 | 46.5 | 51.4 | 53.5 | 50.5 |

- **Chain of Agents** (no budget, first 150 questions): 54.7%. On the same questions, MA-ABSP at 20% scored 60.0%.
- **Long policies, mean accuracy:**
  - full 51.9
  - BM25 60.3
  - MA-ABSP one round 37.7
  - two rounds 32.6
  - question-aware ABSP 34.5
  - ABSP 27.3
  - LLMLingua-2 21.7
  - Chain of Agents 51.5
- **Critical clauses kept:**
  - BM25 94.7%
  - MA-ABSP one round 30.5%
  - two rounds 24.2%
  - ABSP 14.8%

**How to write it honestly:**
- The multi-agent market beats ABSP and the same scorer without agents. It also beats LLMLingua-2 by 10.4 points and Chain of Agents.
- **BM25 sentence retrieval matches it on QuALITY (−2.3 [−5.2, +0.7]) and is far better on policies.**
  - Word-level methods hand the decider broken sentences; BM25 keeps whole sentences.
- **The second round hurt.** One round beat it by 1.8 points on QuALITY and 5.1 on policies. Report this as a negative result: feedback from the decider did not help.
- These findings motivated study 2 (7.5).

### 7.5 Study 2: the market trades whole sentences (MA-ABSP-S) [final]
Plan: `plans/MA_ABSP_STUDY2.md`. Report: `results/mabsp_study2/report/REPORT.md`. Figure: `figures/fig_mabsp2_budgets`. Table: `tables/tab_mabsp_s2.tex`.

**Data:** 1,318 QuALITY questions from 72 unseen articles, and 269 new policies (144 clusters). The budgets are 10%, 20% and 30%.

| Pre-registered test (QuALITY; Holm) | Result (points) | Verdict |
|---|---|---|
| H7: sentence market (bid × BM25) vs BM25 sentences | **+2.8 [+1.4, +4.1]** | **supported** |
| H8: sentence market (bid × question-aware ABSP) vs the same scorer without agents | **+4.7 [+3.0, +6.4]** | **supported** |

**QuALITY accuracy (%)**

| Method | 10% | 20% | 30% | mean |
|---|---|---|---|---|
| Full article | 77.2 | | | |
| **MA-ABSP-S, bid × BM25 (method)** | **65.6** | **68.7** | **71.7** | **68.7** |
| MA-ABSP-S, bid × question-aware ABSP | 59.9 | 68.3 | 70.0 | 66.1 |
| BM25 sentences | 61.9 | 66.5 | 69.3 | 65.9 |
| MA-ABSP, words (study 1 method, one round) | 60.2 | 64.6 | 68.4 | 64.4 |
| Question-aware ABSP, sentences | 53.6 | 62.7 | 67.9 | 61.4 |
| ABSP (published) | 53.0 | 56.9 | 60.5 | 56.8 |

**Long policies:**
- **Accuracy (mean):** BM25 60.6, sentence market 59.4 (a tie, −1.2 [−3.3, +0.8]), full policy 52.0, ABSP 28.4.
- **Critical clauses kept:** BM25 93.9%, sentence market 92.6%, ABSP 13.1%.

**How to write it:**
- Changing the unit from words to sentences fixed study 1's main weakness. The market now **beats the strongest baseline (BM25) on real documents**.
- The gain comes from the agents' bids, because BM25 and the market use exactly the same relevance score.
- **Against ABSP:** +11.9 [+9.5, +14.2] on QuALITY and +31.0 on policies.
- **The biggest gain is at the tightest budget:** at 10%, 65.6 vs 61.9.
- **On the synthetic policies it ties with BM25.** There the request's wording repeats the deciding clause, so plain word matching is already near the ceiling.
- **Cost:** the bidders (3B) read the whole document, about 6,100 bid tokens per question. The 7B decider reads about 1,100 tokens instead of about 5,200.
- **The full article is still best** on QuALITY (77.2); compression trades accuracy for cost.

### 7.6 Study 3: adaptive second round [final]
Plan: `plans/MA_ABSP_STUDY3.md`. Report: `results/mabsp_study3/report/REPORT.md`. Table: `tables/tab_mabsp_s3.tex`.
- **Base:** the bid × BM25 sentence market, fixed by study 2's result.
- **Data:** QuALITY train, split into 50 tuning articles (856 questions) and 100 test articles (1,667 questions). Policies: tuning on study 1's set (266), testing on a new set (269).
- **How τ was chosen:** on the tuning rows only, per domain. QuALITY: τ = 0 (never a second round). Policies: τ = 1.0 (always).
- **The QuALITY tuning curve is flat:** across all thresholds, accuracy varies by only 0.7 points (69.1 at τ = 0, 68.3 at "always").

**Pre-registered tests (QuALITY test, Holm):**

| Test | Result (points, 95% CI) | Verdict |
|---|---|---|
| H9: adaptive − one round | +0.0 [+0.0, +0.0] (τ = 0, so identical to one round) | not supported |
| H10: adaptive − adaptive without rebids | +0.0 [+0.0, +0.0] | not supported |

The plan said in advance: "If τ chosen on tuning is 0, H9 is reported as not supported: the method reduces to one round."

**Test accuracy (%, mean over the 10/20/30% budgets):**

| Method | QuALITY (1,667 q, 100 articles) | Policies (269) |
|---|---|---|
| Full document | 73.2 | 52.8 |
| BM25 sentences | 66.3 | 62.2 |
| Sentence market, one round (MA-ABSP-S) | 67.6 | 60.7 |
| Always two rounds | 67.9 | 61.5 |
| Always two rounds, no rebids | 68.0 | 60.6 |

**Secondary differences (no claims):**
- **Market − BM25, QuALITY: +1.3 [+0.2, +2.5].** This independently replicates study 2's H7 on 100 more unseen articles (smaller effect: +1.3 vs +2.8).
- Market − BM25, policies: −0.7 [−3.0, +1.5] (no difference, as in study 2).
- Always two rounds − one round: QuALITY +0.3 [−0.5, +1.0]; policies +0.7 [−1.5, +2.9]. The study 1 harm (−1.8 and −5.1) is gone with the redesign, but there is no reliable gain either.
- Policies with τ = 1.0 (always two rounds): adaptive − one round +0.7 [−1.5, +2.9]; rebids vs none +0.9 [−0.6, +2.4]. Neither is significant.
- **Cost:** the second round adds about 14,500 agent tokens per QuALITY question (at 20%), on top of about 6,600 bid tokens, for no reliable gain.

**How to write it up:** an honest negative result. Decider-feedback interaction does not add value beyond a single sentence market. Once evidence is in whole sentences, the decider's uncertainty is not a useful trigger. Keep the final method as one round. The replication strengthens the main claim (H7).

### 7.7 Study 4: documents too long for the decider [final]
Plan: `plans/MA_ABSP_STUDY4.md` (with amendments 1 and 2, section 8–9). Report: `results/mabsp_study4/report/REPORT.md`. Table: `tables/tab_mabsp_s4.tex`. Post-hoc figure: `figures/fig_s4_accuracy_compute`.
- **Data:** InfiniteBench En.MC, all 229 questions on 58 novels (55,000 to 560,000 words), none excluded. Decider Qwen2.5-14B; 3B bidders (0.5B variant); budgets 2,000 / 4,000 / 8,000 words.
- **All three pre-registered tests supported (Holm):**
  - H11 market − middle truncation: **+26.9** [+21.0, +32.8]
  - H12 market − BM25 sentences: **+6.6** [+2.6, +10.7]
  - H13 market − dense retrieval (BGE): **+3.8** [+0.9, +6.9]
- **Accuracy (pooled):** market 78.2, dense 74.4, BM25 71.6, truncation 51.2, question only 35.8.
- **Secondary (no claims):**
  - chunk bids only 80.6, i.e. +2.5 [−0.4, +5.4] over the full market: on novels the agents' chunk judgements carry most of the value.
  - 0.5B bidders: −1.6 [−4.6, +1.4] vs 3B, still +4.9 over BM25.
  - the advantage over dense retrieval is at 2,000 and 4,000 words (+5.2 each); at 8,000 words it is +0.9 [−2.2, +3.9].
  - longest third of novels: market 75.9, dense 71.1, BM25 65.8.
  - Chain of Agents (the first question of each of 30 novels, all planned questions): 36.7 vs market 81.1 on the same questions, a gap of +44.4 [+27.8, +61.1]; Chain of Agents workers read about 197,551 tokens per question. Macros `\SfourCoa...`.
  - compute (params × tokens): the market uses 24.3% of what the 14B model would need to read each novel whole (6.4% with 0.5B bidders).
- **Two incidents, both handled by amendments written before the affected rows were read:** (1) one novel contains a 12,913-word unpunctuated "sentence", which crashed the run at question 166; over-long sentences are now split into 400-word pieces (that novel only; the 165 finished rows were checked to be unchanged). (2) one Chain of Agents prompt was 73 tokens over a safety limit; the limit was raised (no output changes) and the last 10 questions then ran. Both amendments are now rows in the appendix's amendment-history table.

## 8. Discussion points (content for Evaluation & Discussion)
- **Study 4 points** (in the paper):
  - On documents too long for the decider, the market beats every retrieval baseline. It also beats Chain of Agents by a wide margin, and Chain of Agents reads far more tokens.
  - Chunk bids alone did slightly better than the full market (+2.5 [−0.4, +5.4], not significant). On novels the agents' chunk judgements carry most of the value. The paper lists a "bids-only market" as future work to test on its own plan.
  - The 0.5B bidders lose little (−1.6, not significant) at about a quarter of the compute.
- **Why ABSP fails:** attention from a small model measures how "central" a word is to the text, not how relevant it is to the decision.
  - H1: 43% of decisions flip at a 20% budget.
  - Study 1: ABSP is the second-worst method, ahead only of LLMLingua-2.
- **Why a market helps:** relevance is local knowledge. Each agent judges its own section, and one price lets them compete for the budget without any agent reading everything.
  - The credit test (+3.6 over the same scorer without agents) is the evidence.
- **The unit of evidence matters more than the scorer** [final, study 1]:
  - Every word-level method loses to BM25 sentences on policies (60.3 vs at most 37.7).
  - BM25 even beats the full policy (51.9), because less text distracts the decider less.
  - This motivates study 2.
- **Interaction is not free** [final, study 1]:
  - A fixed second round cost accuracy (−1.8 QuALITY, −5.1 policies) and about 3× the agent tokens.
  - Study 3 [final]: even when used only when the decider is unsure, a redesigned second round adds nothing reliable (+0.3 always, +0.0 adaptive on QuALITY), at about 2× the agent tokens. One round is enough.
- **Smaller bidders:** 0.5B bidders lost 2.8 points on QuALITY against 3B. On policies there was no clear difference (−1.5 [−4.5, +1.6]).
- **Cost:** the bidders read the whole document (about 7,000 bid tokens per QuALITY question at 3B).
  - What's saved is the expensive decider's input: about 1,350 vs 5,900 tokens.
- **Limitations to state:**
  - synthetic policies, developed with the help of an AI assistant
  - one model family (Qwen2.5, deciders 7B and 14B)
  - multiple-choice reading only (QuALITY, InfiniteBench)
  - baselines: one dense retriever and one passage size; Chain of Agents only on a 30-question subset (wide intervals)
  - changes during the studies, all recorded in the appendix (study 4's sentence split affected one novel)
  - secondary findings suggest hypotheses rather than establish them
  - also true, though not in the limitations list: LongLLMLingua was not run (related work); on QuALITY the full document is still best

## 9. Figures and tables (all in this folder; rebuilt from scratch on 13 Dec)

`figures/` and `tables/` are emptied and regenerated by `bash scripts/sync_overleaf.sh --regen` (run in `ma-ra-absp/`); every
number comes from committed results. All tables were test-compiled with LaTeX.

**Figures and tables:** six figures (PDF only) and eight tables. The list, where each goes and what it shows: **`FIGURES_AND_TABLES.md`**. Full text reports are in `reports/`.

## 10. What a reviewer would say (full version: `REVIEWER_REPORT.md`)
Likely verdict on the 8 Dec draft: weak accept to borderline. Strengths: pre-registration in every study, raw results committed before analysis, unseen data per study, honest negative results.
1. **Is it really a market?** On novels, chunk bids alone (80.6) did slightly better than the full market (78.2). Don't claim "the cap is what makes it a market" until study 5 tests it (M2, M3). **Study 5 answer: confirmed as a weakness.** M2 and M3 show no reliable difference (section 11), so the paper should frame the contribution as agent-scored sentence selection with a budget, not as "the auction helps".
2. **The theory proves optimality for the bids, not for accuracy.** Keep the caveat next to "99.3% of the optimum"; the propositions apply known results (Edmonds; knapsack greedy).
3. **"Market" language invites incentive questions.** Say once that the price coordinates cooperative agents; it is not an incentive mechanism.
4. **Chain of Agents looks handicapped** (36.7, near question-only 35.8). Study 5 Part C reran it with 14B throughout: still well below the market (section 11). Answered.
5. **The abstract mixes method versions:** +6.5 over ABSP is the word market (study 1); the final sentence market's gain over ABSP is +11.9 (study 2).
6. **Minor:** H1 then H4 numbering; "+0.0 [+0.0, +0.0]" rows for H9/H10 (say "identical by construction, τ = 0"); mention the 147 questions the decider gets wrong without text (market − BM25 +7.0 there) against memorisation; flat market accuracy across budgets on novels; "parallel" is a compute claim, not timed; name the section "Evaluation & Discussion"; give each table caption its decider and budgets.

## 11. Study 5 [final: Part A and Part C]
Plan: `STUDY5_PLAN.md` and `plans/MA_ABSP_STUDY5.md` (registered, tag `study5-registered`; amendment 1, tag `study5-amendment1`, written before any row was read). Part B (second model family) done 13 Dec: H17 supported (section 11d). Full generated report: `reports/study5_report.md` (copied verbatim from `results/mabsp_study5/report/REPORT.md`; every number below is pasted from it by script).

**Part A [final]:** DetectiveQA, 594 questions on 62 novels (the plan's 591 double-counted 3; see amendment 1), Qwen2.5-14B decider, 3B agents, budgets 2000/4000/8000 words.

Primary tests (Holm, one-sided):
- **H14: market minus bm25:** +6.2 [+3.5, +9.1], p = 0.0000 -> **SUPPORTED**
- **H15: market minus dense_rerank:** -1.9 [-4.3, +0.7], p = 0.9280 -> **not supported**
- **H16: market minus longllmlingua:** +9.3 [+5.9, +12.8], p = 0.0000 -> **SUPPORTED**

Mechanism tests (Holm, two-sided):
- **M1: market minus llm_rerank:** -0.8 [-3.3, +1.8], p = 0.5418 -> **no reliable difference**
- **M2: market minus bids_only:** -1.9 [-4.3, +0.6], p = 0.1334 -> **no reliable difference**
- **M3: market minus market_nocap:** -1.1 [-2.6, +0.4], p = 0.1598 -> **no reliable difference**

Accuracy (%):

| Method | 2000 words | 4000 words | 8000 words | Pooled |
|---|---|---|---|---|
| market | 63.5 | 64.1 | 64.1 | 63.9 [60.0, 67.8] |
| bids_only | 63.1 | 66.7 | 67.5 | 65.8 [62.1, 69.5] |
| market_nocap | 62.5 | 65.8 | 66.8 | 65.0 [61.0, 69.1] |
| llm_rerank | 64.6 | 63.8 | 65.7 | 64.7 [60.9, 68.5] |
| bm25 | 55.2 | 57.2 | 60.8 | 57.7 [53.8, 61.5] |
| dense | 62.0 | 65.8 | 68.9 | 65.5 [61.9, 69.1] |
| dense_rerank | 62.6 | 66.2 | 68.5 | 65.8 [61.9, 69.6] |
| trunc_middle | 46.3 | 52.9 | 56.4 | 51.9 [47.5, 56.3] |
| longllmlingua | 52.0 | 54.2 | 57.6 | 54.6 [51.0, 58.2] |
| none (question only) | | | | 35.0 |

Evidence kept (secondary):
- bids_only: clue recall 36.3%, answer paragraph kept 57.4%
- bm25: clue recall 15.4%, answer paragraph kept 25.2%
- dense: clue recall 31.0%, answer paragraph kept 52.1%
- dense_rerank: clue recall 32.8%, answer paragraph kept 55.3%
- llm_rerank: clue recall 33.1%, answer paragraph kept 56.6%
- market: clue recall 29.1%, answer paragraph kept 45.3%
- market_nocap: clue recall 34.4%, answer paragraph kept 54.6%
- trunc_middle: clue recall 6.3%, answer paragraph kept 23.9%
- market - bm25 (clue recall): +13.6 [+11.5, +15.8]
- market - dense_rerank (clue recall): -3.7 [-5.6, -1.8]
- market accuracy when none of the clues are kept: 61.6% (n = 466)
- market accuracy when part of the clues are kept: 65.1% (n = 1275)
- market accuracy when all of the clues are kept: 53.7% (n = 41)

Other secondary (selected; the rest is in the report):
- annotator-written (149 q): market - bm25 +3.4 [-1.1, +8.1]; market - dense_rerank -1.1 [-5.9, +4.7]; market - longllmlingua +8.7 [+2.8, +14.9]
- AI-assisted (445 q): market - bm25 +7.1 [+4.1, +10.5]; market - dense_rerank -2.1 [-4.7, +0.6]; market - longllmlingua +9.5 [+5.8, +13.3]
- on the 386 questions the decider gets wrong without text: market - bm25 +7.4 [+4.2, +11.0]; market - dense_rerank -1.2 [-4.6, +2.3]; market - longllmlingua +10.4 [+6.6, +14.5]; market - llm_rerank -1.6 [-4.7, +1.7]; market - bids_only -2.8 [-5.5, +0.1]; market - market_nocap -0.4 [-2.4, +1.6]
- cost: bid tokens 103314, llm_rerank tokens 150760 (1.46x), proxy market 395554, proxy llm_rerank 540027
- amendment 1: LongLLMLingua recompressed 49 questions on the restart; 147 of 147 (question, budget) texts are identical to the first session's

**How to read it (my interpretation, for you to judge):**
- On real long documents the market clearly beats lexical retrieval (BM25) and the strongest published prompt compressor (LongLLMLingua), at every budget.
- It does **not** beat a strong dense retriever with a cross-encoder reranker (H15 not supported; point estimate slightly negative, and at 8000 words it is significantly worse). This is an honest negative and should be stated as such.
- No mechanism test shows a difference: the market is no better than the same 3B model used as a plain reranker, than bids alone, or than the market without the cap. On novels the auction step adds nothing measurable over the agents' scores themselves (consistent with study 4's "bids alone did as well").
- The market keeps fewer gold clue paragraphs than dense+rerank (−3.7 points), which matches the accuracy gap.
- Cost: the market uses fewer model tokens than the LLM reranker (see the cost line).
- Amendment 1 check: LongLLMLingua's compressions on the restart were byte-identical to the first session's, so the restart did not change the baseline.

**Part C [final, descriptive: the plan makes no claims from Part C]** (ran 12 Dec 5:44 pm to 13 Dec 1:20 am UTC+7, g6e.2xlarge). Lines pasted from the report by script:

- coa14_s4: questions 30; coa14 +50.0 [+33.3, +66.7]; coa3b +36.7 [+20.0, +53.3]; market +81.1 [+68.9, +91.1]; market - coa14 +31.1 [+14.4, +48.9]; worker_tokens 202526.333
- coa14_dqa: questions 62; coa14 +56.5 [+43.5, +69.4]; market +77.4 [+67.2, +86.6]; market - coa14 +21.0 [+8.1, +33.9]; worker_tokens 96765.839
- nocap_s4 (exploratory): questions 229; market_r agrees with study 4 market 0.964; market_nocap - market_r +2.3 [+0.1, +4.7]
- long_7b1m: questions 594; full +62.8 [+58.8, +66.9]; full_tokens 88706.136; market +58.0 [+54.0, +61.9]; bm25 +54.0 [+50.1, +58.0]; market@2000 +57.1 [+52.7, +61.3]; market@4000 +58.1 [+53.5, +62.4]; market@8000 +58.9 [+54.7, +63.1]; bm25@2000 +52.2 [+47.9, +56.2]; bm25@4000 +52.9 [+48.9, +56.8]; bm25@8000 +57.1 [+52.1, +62.0]; market - full -4.8 [-8.1, -1.6]

Key: `coa14` = Chain of Agents with the 14B model as worker and manager; `coa3b` = study 4's version (3B workers); `long_7b1m` = Qwen2.5-7B-Instruct-1M reading the whole novel (`full`) vs the market's or BM25's selected evidence, same model; `full_tokens` = mean input tokens per question when reading everything; `nocap_s4` = study 4's questions re-run with and without the cap.

**How to read it (my interpretation):**
- Reviewer point "Chain of Agents was handicapped" is answered: with the 14B model throughout, CoA improves (about 37 to 50 on study 4's 30 questions) but the market is still far ahead there and on DetectiveQA. Small samples (30 and 62 questions): wide intervals.
- A long-context model reading the whole novel does a little better than the same model reading the market's evidence (market − full is negative, interval excludes 0), at the cost of reading every token (see `full_tokens` vs a 2000 to 8000 word budget). Honest framing: the market is a cheap approximation to reading everything, not a better one; it beats BM25 in this setting too.
- The cap does not help (exploratory, study 4 questions): removing it is slightly better, consistent with M3 in Part A. Drop any claim that the cap is essential.

## 11b. Exploratory follow-up: market with reranker relevance [exploratory, 13 Dec]
Not pre-registered: designed after study 5's results, on the same 594 DetectiveQA questions, so any gain would be optimistic. Run 13 Dec (g6e.xlarge, about $3.85). Code `explore_rr.py`; full report `reports/explore_rr_report.md`, pasted below by script.
`market_rr` = the market with density = chunk bid x reranker score of the sentence's passage (instead of x BM25); `rerank_all` = the reranker over all passages (control); other rows are study 5's.

Generated by `explore_rr.py` from the raw rows. **Exploratory and designed after study 5's results on the same questions: gains are optimistic; not a pre-registered test.** Baselines are study 5 Part A's rows. 95% paired cluster bootstrap by novel (seed 20261213). 594 questions on 62 novels.

| Method | 2000 words | 4000 words | 8000 words | Pooled | Clue recall |
|---|---|---|---|---|---|
| rerank_all | 62.5 | 66.2 | 68.7 | 65.8 | 32.2% |
| bids_only | 63.1 | 66.7 | 67.5 | 65.8 | 36.3% |
| dense_rerank | 62.6 | 66.2 | 68.5 | 65.8 | 32.8% |
| dense | 62.0 | 65.8 | 68.9 | 65.5 | 31.0% |
| market_rr | 64.1 | 65.3 | 66.5 | 65.3 | 30.7% |
| market_nocap | 62.5 | 65.8 | 66.8 | 65.0 | 34.4% |
| llm_rerank | 64.6 | 63.8 | 65.7 | 64.7 | 33.1% |
| market | 63.5 | 64.1 | 64.1 | 63.9 | 29.1% |
| bm25 | 55.2 | 57.2 | 60.8 | 57.7 | 15.4% |

Differences in accuracy (points; pooled, then per budget) and in clue recall:

- **market_rr - dense_rerank:** pooled -0.4 [-2.7, +1.7]; @2000 +1.5 [-1.4, +4.4]; @4000 -0.8 [-4.4, +2.9]; @8000 -2.0 [-4.6, +0.7]; clue recall -2.1 [-3.7, -0.5]
- **market_rr - market:** pooled +1.4 [-1.3, +4.0]; @2000 +0.7 [-2.4, +3.8]; @4000 +1.2 [-2.4, +4.7]; @8000 +2.4 [-0.9, +5.6]; clue recall +1.7 [-0.1, +3.3]
- **market_rr - rerank_all:** pooled -0.4 [-2.7, +1.7]; @2000 +1.7 [-1.2, +4.6]; @4000 -0.8 [-4.1, +2.5]; @8000 -2.2 [-4.8, +0.5]; clue recall -1.5 [-3.1, +0.1]
- **rerank_all - dense_rerank:** pooled -0.0 [-1.2, +1.2]; @2000 -0.2 [-1.9, +1.6]; @4000 +0.0 [-2.4, +2.4]; @8000 +0.2 [-1.7, +2.1]; clue recall -0.6 [-1.4, +0.2]
- **market_rr - bids_only:** pooled -0.4 [-3.2, +2.5]; @2000 +1.0 [-2.8, +5.0]; @4000 -1.3 [-4.9, +2.6]; @8000 -1.0 [-4.3, +2.1]; clue recall -5.6 [-7.9, -3.4]
- **bids_only - dense_rerank:** pooled +0.0 [-2.7, +2.6]; @2000 +0.5 [-3.5, +4.5]; @4000 +0.5 [-3.2, +4.1]; @8000 -1.0 [-3.9, +1.9]; clue recall +3.6 [+1.2, +5.9]
- **market - market_nocap:** pooled -1.1 [-2.7, +0.4]; @2000 +1.0 [-1.4, +3.6]; @4000 -1.7 [-4.0, +0.7]; @8000 -2.7 [-5.3, -0.2]; clue recall -5.3 [-6.6, -4.0]

**How to read it (my interpretation):**
- Using the reranker inside the market closes most of the gap to dense retrieval + reranking (−1.9 in study 5 to −0.4 here) but does **not** beat it. Treat it as parity.
- Reranking all passages instead of the dense top-200 changes nothing (rerank_all − dense_rerank about 0): the strong baselines and the agent-based methods all land at about 65 to 66%. On these questions, which good evidence selector you use matters little; the decision model is the limit.
- **The agents find the clues best:** the agents' chunk bids alone keep more gold clue paragraphs than dense retrieval + reranking (bids_only − dense_rerank, clue recall, interval above 0), at equal accuracy. A sentence-level score (BM25 or reranker) applied inside the chunks loses part of that.
- **The cap costs accuracy at large budgets:** market − market_nocap is negative at 8000 words (interval below 0) and the market's accuracy stops rising after 4000 words. With study 5's M3 and study 4's no-cap check, the paper should present the cap as a guarantee-friendly design choice that costs a little accuracy, not as a benefit.
- Market variants do relatively best at the tightest budget (2000 words), consistent with the post-hoc gain-vs-compression figure; intervals include 0.

## 11c. Exploratory: gold-evidence oracle [exploratory, 13 Dec]
Designed after study 5 (the idea from your note): the same decision model is given the annotated gold clue paragraphs. Run 13 Dec (g6e.xlarge, about $1.78). Figure `fig_s5_oracle`; rows in `tables/tab_exploratory.tex`; full report `reports/explore_oracle_report.md`, pasted below by script.

Generated by `explore_rr.py` from the raw rows. **Exploratory (designed after study 5's results); uses the gold annotations, so the oracle conditions are diagnostic upper bounds, not methods.** Same decider, prompts and budgets as study 5 Part A; other rows from study 5 (and `explore_rr`). 95% paired cluster bootstrap by novel (seed 20261213). 594 questions on 62 novels.

- `gold_clues`: the annotated clue paragraphs only (natural length, at most the budget); `gold_fill`: the clue paragraphs, then the reranker's best passages up to the budget (matched length); `gold_answer`: clues plus the answer paragraph (may state the answer: reported separately).
- Median length of all clue paragraphs: 269 words; answer paragraph is itself a clue in 3 questions; all clues fit the budget in 99.5% / 99.5% / 99.5% of questions (2000 / 4000 / 8000 words). Question only: 35.0%.

| Condition | 2000 words | 4000 words | 8000 words | Pooled |
|---|---|---|---|---|
| gold_answer | 72.9 | 72.9 | 72.9 | 72.9 |
| gold_fill | 65.0 | 67.3 | 69.5 | 67.3 |
| bids_only | 63.1 | 66.7 | 67.5 | 65.8 |
| dense_rerank | 62.6 | 66.2 | 68.5 | 65.8 |
| market_rr | 64.1 | 65.3 | 66.5 | 65.3 |
| market | 63.5 | 64.1 | 64.1 | 63.9 |
| bm25 | 55.2 | 57.2 | 60.8 | 57.7 |
| gold_clues | 53.0 | 53.0 | 53.0 | 53.0 |
| trunc_middle | 46.3 | 52.9 | 56.4 | 51.9 |

Differences in accuracy (points; pooled, then per budget):

- **gold_clues - dense_rerank:** pooled -12.7 [-17.4, -8.1]; @2000 -9.6 [-14.5, -4.5]; @4000 -13.1 [-18.2, -7.9]; @8000 -15.5 [-20.1, -10.9]
- **gold_fill - dense_rerank:** pooled +1.5 [+0.3, +2.8]; @2000 +2.4 [+0.5, +4.2]; @4000 +1.2 [-1.2, +3.6]; @8000 +1.0 [-1.3, +3.3]
- **gold_fill - market:** pooled +3.4 [+0.8, +5.8]; @2000 +1.5 [-2.5, +5.3]; @4000 +3.2 [+0.2, +6.1]; @8000 +5.4 [+2.4, +8.4]
- **gold_clues - market:** pooled -10.9 [-15.5, -6.2]; @2000 -10.4 [-15.5, -5.3]; @4000 -11.1 [-15.9, -6.4]; @8000 -11.1 [-15.8, -6.3]
- **gold_answer - gold_clues:** pooled +19.9 [+15.8, +24.1]; @2000 +19.9 [+15.8, +24.1]; @4000 +19.9 [+15.8, +24.1]; @8000 +19.9 [+15.8, +24.1]
- **gold_fill - gold_clues:** pooled +14.3 [+9.9, +18.5]; @2000 +12.0 [+6.9, +17.0]; @4000 +14.3 [+9.5, +18.9]; @8000 +16.5 [+12.3, +20.7]

**How to read it (my interpretation):**
- **Gold clues alone are not enough (your scenario C):** the clue paragraphs by themselves (median 269 words) give 53.0%, below every retrieval method and the market. The decision model needs the surrounding narrative, not only the annotated sentences.
- **Guaranteeing every clue adds little (your scenario B):** gold clues plus the reranker's best passages at the same budget beat dense + reranker by only +1.5 [+0.3, +2.8] points. Even perfect clue finding would add about 1.5 points over the best selector, so on this task the selectors are near the ceiling and **the decision model's reasoning is the main limit**, not evidence finding. The market is +3.4 [+0.8, +5.8] behind this ceiling.
- The answer paragraph adds about 20 points (72.9%), but it may state the answer outright, so it is not a fair upper bound for selection; report it separately.
- **Link to RQ1:** on synthetic policies, restoring the critical clauses fixed about two thirds of compression errors (evidence was the bottleneck there). On real novels with strong selectors, the evidence is mostly already there and reasoning is the bottleneck. That contrast is a clean discussion point: where evidence loss matters (aggressive compression, lexical retrieval, LongLLMLingua) and where it stops mattering.

## 11d. Study 5 Part B: second model family [registered, 13 Dec]
Same 594 questions and budgets, with Mistral-Nemo 12B as decider and Phi-3.5-mini as agents (no Qwen). Run 13 Dec on g6e.4xlarge (about $11.5 with the result fetch). Pasted from `reports/study5_report.md` by script:

## Part B: second model family (594 questions)

- **H17: market minus bm25 (Mistral-Nemo decider, Phi-3.5-mini agents):** +7.0 [+4.8, +9.3], p = 0.0000 -> **SUPPORTED**
- market minus dense_rerank: -1.1 [-3.6, +1.4]
- accuracy (pooled): market 55.3, bm25 48.3, dense_rerank 56.3, none 24.6

**How to read it (my interpretation):**
- **H17 supported:** the market beats BM25 with a different model family too, by about as much as with Qwen (H14). The result is not specific to Qwen.
- Against dense + reranker it is again a statistical tie (−1.1, CI includes 0), the same pattern as H15.
- Per budget (`tab_mabsp_s5`, Part B rows): this family does **worse with more text** (market 59.1 → 52.0 from 2,000 to 8,000 words; dense + reranker dips at 4,000). The smaller-context Mistral model is hurt by longer input, so for it a tight budget helps: a point for budgeted selection in general.
- Rows: `tables/tab_mabsp_s5.tex` (Part B block); test row H17 in `tables/tab_results.tex`; macros `\SfiveBHseventeen`, `\SfiveBAccMarket` etc.

## 11e. Exploratory: small agents and a market + reranker hybrid [exploratory, 13–14 Dec]
Planned and run by Claude while you were away (cap $12; spent about $6.22, plus $3.76 on a first launch lost to an expired AWS sign-in). Rows in `tables/tab_exploratory.tex`; full report `reports/explore_extra_report.md`, pasted below by script.

Generated by `explore_extra.py` from the raw rows. **Exploratory, designed after study 5, explore_rr and explore_oracle on the same questions: gains are optimistic.** 95% paired cluster bootstrap by novel (seed 20261213). 594 questions on 62 novels.

- `market05`, `bids_only05`, `market_rr05`: as `market`, `bids_only`, `market_rr` but with 0.5B agents (Qwen2.5-0.5B-Instruct).
- `hybrid`: the 3B market's selection at half the budget, then the reranker's best passages up to the budget.
- Agent tokens read per question: 3B 103,314; 0.5B 103,314 (compute proxy: multiply by 3 and 0.5 billion parameters).

| Method | 2000 words | 4000 words | 8000 words | Pooled | Clue recall |
|---|---|---|---|---|---|
| hybrid | 66.3 | 67.7 | 68.4 | 67.5 | 35.5% |
| bids_only | 63.1 | 66.7 | 67.5 | 65.8 | 36.3% |
| dense_rerank | 62.6 | 66.2 | 68.5 | 65.8 | 32.8% |
| rerank_all | 62.5 | 66.2 | 68.7 | 65.8 | 32.2% |
| market_rr | 64.1 | 65.3 | 66.5 | 65.3 | 30.7% |
| market_rr05 | 62.8 | 65.3 | 67.2 | 65.1 | 31.0% |
| market | 63.5 | 64.1 | 64.1 | 63.9 | 29.1% |
| bids_only05 | 55.9 | 61.8 | 63.3 | 60.3 | 23.2% |
| market05 | 57.2 | 60.9 | 62.1 | 60.1 | 21.0% |
| bm25 | 55.2 | 57.2 | 60.8 | 57.7 | 15.4% |

Differences (points; accuracy pooled and per budget; clue recall):

- **market05 - market:** pooled -3.8 [-6.1, -1.6]; @2000 -6.2 [-9.7, -2.8]; @4000 -3.2 [-6.6, +0.2]; @8000 -2.0 [-4.7, +0.5]; clue recall -8.1 [-9.8, -6.5]
- **bids_only05 - bids_only:** pooled -5.4 [-7.8, -3.2]; @2000 -7.2 [-10.6, -3.9]; @4000 -4.9 [-8.5, -1.3]; @8000 -4.2 [-7.0, -1.4]; clue recall -13.1 [-16.1, -10.3]
- **market_rr05 - market_rr:** pooled -0.2 [-2.6, +2.2]; @2000 -1.3 [-4.4, +1.7]; @4000 +0.0 [-3.8, +3.9]; @8000 +0.7 [-2.4, +3.7]; clue recall +0.3 [-0.7, +1.3]
- **market05 - dense_rerank:** pooled -5.7 [-7.9, -3.4]; @2000 -5.4 [-8.3, -2.4]; @4000 -5.2 [-8.6, -2.0]; @8000 -6.4 [-9.5, -3.1]; clue recall -11.8 [-14.2, -9.4]
- **bids_only05 - dense_rerank:** pooled -5.4 [-7.9, -3.0]; @2000 -6.7 [-10.6, -2.9]; @4000 -4.4 [-7.8, -0.9]; @8000 -5.2 [-8.7, -1.8]; clue recall -9.6 [-12.0, -7.0]
- **market_rr05 - dense_rerank:** pooled -0.7 [-2.4, +1.0]; @2000 +0.2 [-2.3, +2.5]; @4000 -0.8 [-3.5, +1.7]; @8000 -1.3 [-3.7, +1.0]; clue recall -1.8 [-3.1, -0.5]
- **hybrid - dense_rerank:** pooled +1.7 [-0.2, +3.6]; @2000 +3.7 [+0.8, +6.7]; @4000 +1.5 [-1.2, +4.3]; @8000 -0.2 [-2.9, +2.5]; clue recall +2.7 [+1.4, +4.0]
- **hybrid - market:** pooled +3.5 [+1.5, +5.6]; @2000 +2.9 [-0.3, +6.0]; @4000 +3.5 [+1.1, +6.0]; @8000 +4.2 [+1.7, +6.8]; clue recall +6.4 [+4.9, +7.9]
- **hybrid - rerank_all:** pooled +1.7 [-0.1, +3.5]; @2000 +3.9 [+1.2, +6.6]; @4000 +1.5 [-1.0, +4.2]; @8000 -0.3 [-2.9, +2.2]; clue recall +3.3 [+2.1, +4.5]

**How to read it (my interpretation):**
- **Update 14 Dec: not confirmed on fresh data (H18 not supported, section 11f).** On DetectiveQA, the hybrid was the best selector tested: 67.5%. The market picks half the budget, the reranker fills the rest. It beats the market alone (+3.5 [+1.5, +5.6]) and is ahead of dense + reranker (+1.7 [−0.2, +3.6]; the CI just includes 0, so call it "suggestive", not a win). At the tightest budget (2,000 words) it is ahead with a CI above 0: +3.7 [+0.8, +6.7]. It keeps more gold clues than dense + reranker (+2.7 points of clue recall).
- It **matches the gold-evidence oracle** (gold clues + reranker fill, 67.3%, section 11c): combining agent bids with a reranker gets as close to "perfect clue finding" as we can measure.
- **Why it works:** the market and the reranker find different evidence (they get different questions right); the bids find narrative regions, the reranker finds question-matching passages. A useful framing: the agents' bids are a *complementary* signal to retrieval, not a replacement.
- **0.5B agents:** with BM25 relevance they lose about 4 points (60.1 vs 63.9), but **with reranker relevance they lose nothing** (65.1 vs 65.3, −0.2 [−2.6, +2.2]) and tie dense + reranker (−0.7 [−2.4, +1.0]). So the cost answer: agents 6× smaller keep the accuracy when relevance comes from the reranker, which narrows the cost gap in `fig_s5_cost` (that figure still shows 3B agents).
- Caveat for the report: designed after seeing the earlier results on the same questions, so these numbers are optimistic; label them exploratory and suggest a fresh test set as future work.

## 11f. Registered check of the hybrid on fresh data: H18 [registered, 14 Dec]
Plan `plans/HYBRID_CONFIRM.md`, tagged `hybrid-registered` before any row. 229 InfiniteBench questions (study 4), where neither the hybrid nor the reranker had been run. Run 14 Dec (g6e.2xlarge, about $4.00). H18 row in `tables/tab_results.tex`; macros `\HybridHeighteen`, `\HybridAccHybrid` etc.; full report `reports/confirm_hybrid_report.md`, pasted below by script.

Generated by `confirm_hybrid.py` from the raw rows. Plan `plans/HYBRID_CONFIRM.md` (tag `hybrid-registered`, committed before any row). 229 questions on 58 novels; 14B decider; 95% paired cluster bootstrap by novel (seed 20261214).

**H18: hybrid − dense_rerank (pooled) = +0.7 [-2.5, +3.8] points, one-sided p = 0.3251 -> NOT SUPPORTED**

Check: the re-run market agrees with study 4's market on 96.4% of decisions (bids stored rounded).

| Method | 2000 words | 4000 words | 8000 words | Pooled |
|---|---|---|---|---|
| hybrid | 76.9 | 79.9 | 79.9 | 78.9 |
| dense_rerank | 77.7 | 77.7 | 79.0 | 78.2 |
| market (study 4) | 77.7 | 78.6 | 78.2 | 78.2 |
| rerank_all | 76.4 | 77.7 | 79.9 | 78.0 |
| market_r | 77.3 | 77.3 | 79.0 | 77.9 |
| dense (study 4) | 72.5 | 73.4 | 77.3 | 74.4 |
| bm25 (study 4) | 69.9 | 71.2 | 73.8 | 71.6 |

Secondary differences (descriptive; points, pooled then per budget):

- **hybrid - dense_rerank:** pooled +0.7 [-2.5, +3.8]; @2000 -0.9 [-5.6, +3.5]; @4000 +2.2 [-2.6, +6.6]; @8000 +0.9 [-3.5, +5.6]
- **hybrid - market_r:** pooled +1.0 [-1.3, +3.3]; @2000 -0.4 [-4.4, +3.5]; @4000 +2.6 [-0.9, +6.1]; @8000 +0.9 [-3.0, +4.3]
- **hybrid - rerank_all:** pooled +0.9 [-2.2, +3.9]; @2000 +0.4 [-3.9, +4.8]; @4000 +2.2 [-1.7, +6.1]; @8000 +0.0 [-3.9, +3.9]
- **rerank_all - dense_rerank:** pooled -0.1 [-2.3, +2.2]; @2000 -1.3 [-4.4, +1.8]; @4000 +0.0 [-3.5, +3.5]; @8000 +0.9 [-2.6, +4.8]
- **hybrid - dense (study 4):** pooled +4.5 [+1.6, +7.4]; @2000 +4.4 [-0.9, +9.6]; @4000 +6.6 [+2.2, +10.9]; @8000 +2.6 [-0.4, +5.7]
- **hybrid - bm25 (study 4):** pooled +7.3 [+3.4, +11.5]; @2000 +7.0 [+2.2, +12.1]; @4000 +8.7 [+3.9, +13.9]; @8000 +6.1 [+0.4, +12.1]
- **market_r - dense_rerank:** pooled -0.3 [-3.9, +3.2]; @2000 -0.4 [-5.8, +4.8]; @4000 -0.4 [-6.6, +5.3]; @8000 +0.0 [-3.6, +3.9]

**How to read it (my interpretation):**
- **H18 not supported:** on fresh data the hybrid is only +0.7 [-2.5, +3.8] points ahead of dense + reranker. The DetectiveQA edge (+1.7) did not replicate as a reliable advantage. Report: "no reliable advantage of the hybrid over dense + reranker", not "the hybrid is worse" (the CI includes both small gains and small losses).
- On InfiniteBench the top methods are all within about 1 point: hybrid 78.9%, dense + reranker 78.2%, study 4's market 78.2%. **The market ties dense + reranker on InfiniteBench too** (re-run market − dense + reranker -0.3 [-3.9, +3.2]), so the "ties the strongest retriever" finding now holds on two benchmarks.
- Still clear: the hybrid beats plain dense retrieval (+4.5 [+1.6, +7.4]) and BM25 (+7.3 [+3.4, +11.5]).
- **What this does to the story:** the exploratory hybrid result on DetectiveQA should be reported as *not confirmed on a second benchmark*. The safe final claim: agent-based selection reaches the level of the strongest retrieval pipeline (dense + cross-encoder reranker) on two long-novel benchmarks and two model families, and beats lexical retrieval, LongLLMLingua and Chain of Agents; neither the full market nor the hybrid reliably exceeds that strongest retriever.
- Process point for the paper (a strength): the hybrid was registered before testing on fresh data, and the negative result is reported. This is exactly the check the reviewer-style advice asked for.


## 12. Contributions so far
1. **Compression changes decisions** [final]: ABSP caused wrong decisions in 27.7–43.3% of cases; restoring the critical clauses fixed about two thirds, far more than placebos.
2. **MA-ABSP:** agents each read one chunk and bid; a clearing rule buys whole sentences under a word budget with a cap per agent; no agent reads the whole document.
3. **A formal model:** exact for divisible evidence (polymatroid), a bounded loss with whole sentences, 99.3% of the optimum on real data (optimal for the bids, not for accuracy).
4. **Four pre-registered studies on unseen data** [final]: over ABSP (+6.5 word market; +11.9 sentence market), over the same score without agents (+3.6, +4.7, +2.8, replicated +1.3), and on novels over truncation, BM25 and dense retrieval (+26.9, +6.6, +3.8). Honest negatives: a second round never helped; on novels chunk bids alone did as well as the market.
5. **Study 5, real long documents with gold evidence** [final, Part A]: on DetectiveQA (594 questions) the market beats BM25 and LongLLMLingua (H14, H16), but not dense retrieval with a cross-encoder reranker (H15), and the auction adds nothing measurable over the agents' scores alone (M1 to M3). First measurement of decision-critical evidence kept, per method.


## Post-hoc baseline: the original ABSP on the novels (22 Dec)

Same questions, 14B decider, prompt and budgets as studies 4 and 5; ABSP's published scoring unchanged; not pre-registered. Market − ABSP pooled: InfiniteBench +27.1 [+21.4, +33.0] (78.2% vs 51.1%), DetectiveQA +18.4 [+14.9, +22.0] (63.9% vs 45.6%). ABSP is about as accurate as middle truncation on InfiniteBench and below it on DetectiveQA, and keeps 1–11% of gold clues (market 22–36%). Table `tab_absp_novels.tex`; macros `\AbspNovel...`; report `reports/baseline_absp_report.md`.


## Registered H19 (23 Dec): second-family decider on InfiniteBench, SUPPORTED

Market − BM25 with Mistral-Nemo deciding, study 4's 229 questions and stored 3B bids: +6.7 [+2.6, +11.0] points, p = 0.0003 (market 68.9%, BM25 62.2%). Registered scorecard now 12 of 17. Report: `reports/h19_report.md`; row in `tab_results.tex`; macros `\HNineteen...`.


## Registered H20/H21 (28 Dec): market vs original ABSP with a Mistral-Nemo decider, both SUPPORTED

H20 DetectiveQA +18.4 [+15.1, +21.8]; H21 InfiniteBench +32.0 [+26.5, +37.4]; both p < 0.0001 (Holm). Scorecard now 14 of 19. Report `reports/h20_h21_report.md`; rows in `tab_results.tex`; macros `\HTwenty...`, `\HTwentyOne...`.
