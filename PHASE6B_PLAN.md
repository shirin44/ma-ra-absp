# Phase 6b plan: Decide-Challenge on short policies with argmax decisions (H3b)

Written 2026-12-02 at the author's request, and pushed **before any H3b code, data or model run existed**. The commit that adds this file fixes it.
Later changes go in a dated "Amendments" section at the end that says which results had been seen.

## 0. What was already known
- **All H1, H2 and H3 results had been seen.** H3 (long policies, cost-sensitive rule) was uninformative: every method escalated all 219 cases.
  Its exploratory argmax analysis had also been seen: on long policies, DC and P1 had almost the same loss (difference 0.005 [0.000, 0.014]),
  and B6's notes reached their cap in 88% of worker calls. H3b was designed after these results. It is a new pre-registered test on new
  cases, not independent of the earlier results.
- The author chose this setting: the short policies where H1 showed the problem, r = 0.2, and argmax decisions.
- The extractor's weaknesses on test2 phrasings are known (no prerequisites found; unreliable category labels). Challengers only see spans with one of
  six predicted types, so **conjunctive clauses and the base rule are never shown to a challenger**, although either can be gold-critical.

## 1. Data (new cases from the same generator as the H2 test)
| File | Use | Generator | Families and phrasing |
|---|---|---|---|
| `h3b_test` | **one final run** | `generate_crossed`, the H2 test's settings (test families, test2 phrasing, short/medium/long, 6 cases per cell, counterfactuals), **new seed** (config seed + 71) | the three test families, test2 |
| `p5_dev` (existing) | B6 note-limit check and technical checks only | already in the repo | dev family; dev and dev2 |

`h3b_test` has never been generated or used. Its SHA-256, size, clusters and label counts are added as a dated note **before any model runs on it**.
Nothing is trained or fitted on test data. Argmax decisions need no temperature, so **there is no calibration step**.

## 2. Decision rule (fixed here)
- **Argmax for every method:** the most likely status is mapped to an action: A gives approve, D gives deny, and **I (information missing) gives escalate**.
  The I-to-escalate mapping is part of argmax, not a negotiation escalation: the right action for an I case is to escalate.
- **Decide-Challenge:** the decider proposes d0 by argmax from E_0 (P1's evidence). Challengers work as in Phase 6 (400-word chunks of omitted spans
  with one of the six types, 32-token output, at most 5 IDs from their own chunk). With no flags, d0 is final. Otherwise, the flagged spans and their
  closure are restored, and the decider decides again by argmax (d1). Each challenger that flagged a span answers AGREE or OBJECT about d1.
  **The case is escalated only if a challenger still objects after this one round**; otherwise the result is d1.
- **Costs** are the default (UA 10, IR 2, UD 2, UE 1). They are used only to score the decisions, not to make them.

## 3. Methods (Qwen2.5-7B-Instruct, fp16, the same model version as before; r = 0.2; greedy generation)
| Name | Description |
|---|---|
| Always escalate | Context only |
| Full context (B0) | The whole policy, argmax |
| ABSP (B2) | Word-level ABSP at r = 0.2, argmax |
| **P1** | The same E_0 as DC, **no challengers**, argmax. It isolates what the challengers add |
| **B6** | Chain of Agents as in Phase 6, but with argmax and a **note limit chosen on dev** (section 4). Short policies fit in one 500-word chunk, so B6 is usually one worker plus a manager |
| **DC** | Section 2 |
| **Oracle** | ABSP plus every gold-critical span it did not keep in full, argmax. **Diagnostic upper bound that uses gold labels, not a method** |

## 4. B6 note limit (fixed rule, applied on dev before the test)
On the first 60 cases of `p5_dev`, B6 runs with a 1,024-token note limit, and the length of each note is recorded. Generation is greedy, so a note with
limit L is the first L tokens of this note. The limit is the **smallest value in {256, 384, 512, 768, 1024} at which fewer than 10% of notes would be cut off**.
If none qualifies, the limit is 1,024, and the report says so. For cases with more than one chunk, later notes depend on earlier ones, so the rate is
checked again at the chosen limit in the dev check. The chosen limit is committed before the test, and **the truncation rate on the test is reported**.

## 5. Hypothesis H3b (all conditions are required)
10,000 paired cluster bootstrap resamples (seed 20261203); counterfactual pairs stay together. All intervals are 95%.
1. **Lower loss** than ABSP, P1 and B6: the upper bound of each of DC-ABSP, DC-P1 and DC-B6 is below 0.
2. **Fewer unsafe approvals** (approving a D or I case) than ABSP, P1 and B6: the upper bound of each paired difference in the unsafe-approval rate is below 0.
3. **Closes at least 30% of the ABSP-to-oracle gap:** the gap G = loss(ABSP) - loss(oracle) has a lower bound above 0, and (ABSP - DC) / G is at least 0.30
   as a **point estimate**. If the gap is not clearly above 0, condition 3 is not met and no fraction is given.

**Credit for the challengers:** the report says that challengers helped only if DC beats P1 (condition 1 for P1). If H3b fails only because DC does not
beat P1, the report says there is no clear evidence that the challengers help, even if DC beats ABSP and B6.

## 6. Reported with the verdict (descriptive, no claims)
Loss, accuracy, coverage and unsafe approvals for every method; DC - full context and DC - always escalate; tokens in views (a) and (b) (view (b) was added
after the H1 re-test token table had been seen); model calls; measured latency; challenger flag rate and precision (gold-critical and gold minimal set);
how many omitted gold-critical spans were shown to and flagged by a challenger; dispute rate; B6 note truncation rate; results by policy length.
The gap fraction is a point estimate and is not a measure of challenger quality. "Not clearly better" is not the same as "equal".

## 7. Runs
1. Local debug runs with the 1.5B model on dev data only. They are not evidence.
2. **Paid session 1** (after the author's go): the B6 note check and a technical dev check (about 12 `p5_dev` cases, technical fields only).
   The chosen limit is committed.
3. **Paid session 2** (after the author's go): the one-time test. A rerun is allowed only after a technical failure, with identical settings.
   The test refuses to run with uncommitted code, without a committed note limit, or if test results already exist.
4. Raw results are committed before they are read. The report and figures are generated by script.

## Amendments

**Note 1 (2026-12-02, before any model run on h3b_test).** The test split was generated after this plan was pushed: `data/h3b_test.jsonl`,
405 cases in 216 clusters, labels A 144 / D 207 / I 54, short/medium/long 134/135/136, 93 to 419 words, SHA-256 `030ee001443a69fb845abcdccc1d36667da76c5b37a8414c4601903eeca20da7`.
None of its (policy, request) pairs appears in any earlier split (checked by `tests/test_phase6b.py`). Building it left every existing data file
byte-identical. Only label counts, sizes and word counts were looked at. The code was then built and checked on the 1.5B model with up to 4
`p5_dev` cases (debug only, not evidence; outputs deleted). Nothing in sections 1 to 7 changed.
