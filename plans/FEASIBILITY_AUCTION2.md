# Feasibility check 6: does agent coordination add value? (written 2026-12-06, before any code or run)

Exploratory screening, not evidence. Follows check 4 (`FEASIBILITY_QUALITY.md`), whose results had been seen: a one-round budget auction
(chunk agents bid, an auctioneer allocates, question-aware ABSP picks words) beat ABSP by 10.7 points on 169 QuALITY dev questions.
Concern raised by the author: the assignment requires a **multi-agent** method, and a one-round auction is close to centralised scoring.
This check tests whether **interaction between agents** adds value at the same budget.

## Mechanism (the multi-agent model for the report)
- **Agents:** one chunk agent per ~400-word chunk (Qwen2.5-3B-Instruct; each sees only its own chunk), an **auctioneer** that owns the word
  budget B (20% of the article) and clears the market, and a **decider** (Qwen2.5-7B-Instruct) that answers.
- **Market clearing:** each word w in chunk c has value v_w = b_c * s_w, where b_c is the chunk agent's bid (probability that its chunk helps)
  and s_w is the word's question-aware ABSP score normalised to mean 1 within the chunk. The auctioneer sets one price lambda, and each agent
  supplies its words with v_w >= lambda (at most half of its chunk). lambda is the lowest price at which supply fits the budget. This is the
  market equilibrium of the budget-constrained selection problem: maximise sum v_w subject to sum of kept words <= B.
- **Round 1:** agents bid; the market clears for half of the budget (B/2). The decider reads the round-1 evidence and **announces its
  belief**: the two most likely options.
- **Round 2:** each agent sees the announcement **and the evidence already won by the other agents**, and rebids: does its chunk contain
  information, **not already in that evidence**, that separates the two leading options? The market clears again for the remaining B/2
  (words already kept are excluded). The decider answers from all kept words.

## Methods compared (same budget, same models)
- **One-round auction** (check 4's method): the whole budget allocated on round-1 bids. No interaction.
- **Two-round auction** (above): the full interaction.
- **Two-round, no shared evidence** (ablation): round 2 sees the decider's announcement but not the evidence already won.
- References: full article, ABSP (published), BM25.

## Data
QuALITY v1.0.1 dev (SHA-256 as in check 4). **New questions:** articles in file order **from the 13th article on** (check 4 used the first 12),
all of their questions, until at least 160. Sanity: the first 5 train questions.

## Screening criteria (fixed now)
- **M1 (coordination matters):** two-round accuracy is at least 3 points higher than one-round (point estimate; the article-level bootstrap
  interval is reported).
- **M2 (still beats the base algorithm):** two-round accuracy is at least 10 points higher than ABSP.
If M1 fails, the multi-agent story rests on the one-round auction only, and that is reported plainly.

## Rubric mapping (why this is a multi-agent decision method)
| Rubric need | Where it is met |
|---|---|
| A published decision algorithm, modified | ABSP (attention-based compression) is the base; its query-agnostic, per-window budget is replaced by a market |
| Multi-agent coordination | agents with private local information, a shared scarce resource, an auctioneer and price-based clearing, two rounds with public announcements |
| Formal model | budget-constrained maximisation, its Lagrangian, the clearing price as the multiplier, and the equilibrium condition |
| Measurable improvement | accuracy at a fixed budget vs ABSP; the ablation isolates the effect of interaction |

## Result (generated from `results/feasibility_auction2/summary.json`)

169 new questions from 12 new articles.

- full: accuracy 0.751; agent tokens 0
- absp_plain: accuracy 0.657; agent tokens 0
- bm25: accuracy 0.651; agent tokens 0
- one_round: accuracy 0.680; agent tokens 7252
- two_round: accuracy 0.704; agent tokens 22154
- two_round_no_evidence: accuracy 0.704; agent tokens 14387

- two_round - one_round: +0.024 [-0.032, +0.073]
- two_round - two_round_no_evidence: +0.000 [-0.048, +0.051]
- two_round - absp_plain: +0.047 [-0.007, +0.103]
- one_round - absp_plain: +0.024 [-0.040, +0.082]
- two_round - bm25: +0.053 [+0.017, +0.090]
- full - two_round: +0.047 [+0.000, +0.101]

Criteria: {'M1': False, 'M2': False}. **Neither holds.** On these articles ABSP was much stronger than in check 4 (65.7% vs 50.3%), so check 4's
10.7-point gain did not replicate at that size. Sharing evidence between agents added nothing.
