# MA-ABSP study 3: an adaptive second round (pre-registered)

Written on 7 December 2026, while study 2 (`plans/MA_ABSP_STUDY2.md`) was running and **before its results were read**.
Nothing below has been run on the data named here.

## 1. Why
In the final study (study 1), a fixed second round of bidding lowered accuracy: two rounds minus one round was −1.8 [−3.5, −0.1]
on QuALITY and −5.1 [−8.4, −2.0] on policies. Three design faults are the likely cause:
1. **Round 1 saw only half the budget.** The decider named its two leading answers from thin evidence, so round 2 often looked
   for evidence separating the wrong pair.
2. **Round 2 always ran,** even when the decider was already sure, and spent half the budget on a narrower goal.
3. **The round-2 bids replaced the round-1 bids** instead of refining them.

**Question:** does interaction help when it is used like a value-of-information rule, that is, only when the decider is unsure?

## 2. Method
The base is the sentence market of study 2 (`sentence_market`; here `market` in `mabsp_study3.py`, the same rule with
already-bought sentences excluded). Its relevance score `SCORER` is **fixed by study 2's result before this study runs**:
- `bm25` if `market_sent_bm25` has the higher pooled QuALITY accuracy in study 2's report
- `qabsp` otherwise

This rule is fixed now. The value set in the code is checked against study 2's `summary.json` before launch, and the commit that sets it says which.

For each budget B (10%, 20% and 30% of words):

| Name | What it does |
|---|---|
| `one_round` | the sentence market with the full budget B |
| `round1` | the sentence market with 0.7 B. The decider reads it; we record its option log-probabilities and the **margin** m = p₁ − p₂ (the gap between its top two answers, with probabilities renormalised over the options) |
| `two_round` | round 1, then **every** agent rebids (the final study's REBID prompt: does my chunk have information, not already in the evidence, that separates X and Y?). The round-2 value per word is d′_s = ((b₁ + b₂)/2) · BM25(s; question + X + Y). The rest of the budget clears over sentences not yet bought, with the chunk caps carried over |
| `two_round_norebid` | the same, without rebids: d′_s = b₁ · BM25(s; question + X + Y) |
| `adaptive` (**the method**) | `two_round` when m < τ, otherwise `one_round` (round 1 simply continues). Derived from the rows above, so every τ can be evaluated without extra model calls |
| `adaptive_norebid` | the same trigger, with `two_round_norebid` |
| `bm25`, `full` | references |

**Choosing τ:**
- τ is chosen **per domain on tuning items only**, from the grid {0, 0.05, …, 1.0, 1.01}.
  - τ = 0 means never use a second round; τ = 1.01 means always use one.
- **The rule:** the highest mean accuracy of `adaptive` over the three budgets; ties go to the smaller τ, which means fewer second rounds.
- **Round-1 share:** fixed at 0.7, not tuned.

## 3. Data (not used for any result before)
| Part | Items |
|---|---|
| **QuALITY train v1.0.1** (htmlstripped; SHA-256 as recorded in `feasibility_quality.py`) | 150 articles, split by SHA-256 of the article id (`split_train`): **tuning 50 articles, 856 questions**; **test 100 articles, 1,667 questions**. The file's first article (used only by code sanity checks) is always in the tuning part |
| **Policies, tuning** | `data/mab_policy.jsonl` (the final study's 266 cases; used before, which is fine for tuning) |
| **Policies, test** | `data/mab_policy3.jsonl`: same generator and settings, seed + 101; 269 cases, 144 clusters; SHA-256 `64a99d9e7f4ecc321db963db2f8e7c070142305c258f9a0023024471ad04e97f`. No context or (context, query) pair shared with `mab_policy` or `mab_policy2` (checked) |

## 4. Tests (test rows only; τ from the tuning rows; paired cluster bootstrap, 10,000 resamples, seed 20261208; accuracy pooled over budgets)
**Primary family (QuALITY test), Holm at α = 0.05, one-sided bootstrap p:**
- **H9:** `adaptive` − `one_round` > 0. Interaction, used only when the decider is unsure, adds accuracy.
- **H10:** `adaptive` − `adaptive_norebid` > 0. The agents' rebids, not just the contrastive query, earn the gain.

**Secondary (no claims):**
- the same on policies
- `adaptive` − `bm25`
- `two_round` (always) − `one_round`, a replication of study 1's finding
- the trigger rate, the tuning curve, and agent tokens

**If τ chosen on tuning is 0 (never a second round),** H9 is reported as not supported: the method reduces to one round.

## 5. Run rules
- One AWS session, stage `mabsp3`. The order is QuALITY test, policy test, then the tuning parts. Rows are written per item, and a restart skips finished items.
- The stage is added to the scripts **only after study 2's session has ended** (scripts are never edited during a session).
- A `--limit` debug run uses QuALITY train questions and the final study's policies, and is a technical check only.
- The raw rows are committed before `python -m maraabsp.experiments.mabsp3_report` is run.
- **Estimated cost:** about 3,060 items at about 4 s each, so about 3.5 hours on g6e.xlarge, about $7.
