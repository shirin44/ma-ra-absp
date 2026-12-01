# Phase 5 plan: acquisition controller

Written 2026-12-01 at the author's request, **before any Phase 5 controller was built or run**, and before any decision
model was run on the Phase 5 data below. The git commit that adds this file fixes it and the data generator. Later
changes go in a dated "Amendments" section, stating which results had been seen.

## 0. What was already known
- All H1 results: 1.5B pilots, the 7B pilot (n = 50), and the pre-registered 7B re-test (n = 300, SUPPORTED). **Its token and loss
  tables had been seen.** They showed two problems: in view (a), ABSP uses more tokens than the full policy (548 / 613 / 680
  against 492), and always escalating had a lower loss (0.780) than 7B with the full policy (cost-sensitive 1.143).
- The extractors, frozen in `b98d70e`; the only later change was a mechanical one, adding the reverse exception link. Their errors on the
  test2 phrasings had been seen: the semantic extractor missed every prerequisite and 58% of exceptions. Phase 5 test data uses test2
  phrasings, so extraction results on that wording are known, but no decision model has been run on test-family instances.
- **Benchmark flaw found while writing this plan:** in the original generator, each family got only one or two base case types. The
  calibration family got only D (plus A counterfactuals), so **the temperature used so far was fitted with no I cases**.
  Raw argmax does not depend on temperature, so the registered argmax verdict does not either. The cost-sensitive
  results do, including v1 verdicts, losses, coverage and the comparison with always escalating. Family comparisons in
  the old data are confounded with case type. The registered data and results are not changed.

## 1. Data (new, balanced, not used before)
`generate_crossed` in `benchmark/build.py` gives every family x phrase set x length x case type (A, A by exception, D, I) the same number
of base instances, plus a counterfactual where one exists. Splits are by policy family. The main set's test split is not used.

| File | Use | Families | Phrasings | n | Clusters | A / D / I | SHA-256 of the file |
|---|---|---|---|---|---|---|---|
| p5_train | fit the utility model | expense, leave, it_permissions | dev + dev2 | 404 | 216 | 145 / 205 / 54 | `51a3121d09153c57b2a4d6070ff620b30cb28c5dca309d046e9b52134adeb50f` |
| p5_dev | choose ridge or boosted trees | travel | dev + dev2 | 137 | 72 | 50 / 69 / 18 | `de7cc6e091d0276308206c6889b136c121c7c04634b58ad1f30456a8be332f04` |
| p5_cal | temperature only | vendor_payment | dev + dev2 | 266 | 144 | 94 / 136 / 36 | `71408a59a586c8b83a8ecfe0da9c7a2a2e5b08967f311220eca0809186e45fa4` |
| p5_test | final evaluation, **one run** | data_access, procurement, facility_access | test2 | 404 | 216 | 144 / 206 / 54 | `626e2cfdc0aa0b1c50549bab0c7ef515d4e2ff5a3080614260254bb748ef765e` |

Training uses two phrase sets so that the controller does not depend on one wording. The always-escalate loss on p5_test is known
from its labels: 350/404 = **0.8663**.

## 2. Fixed settings
- **Model:** Qwen2.5-7B-Instruct, fp16 (the model version used for H1), with the same prompt. One temperature is fitted on
  p5_cal, full context only, and used for every method.
- **Decision rule:** cost-sensitive, with the default loss matrix (UA 10, IR 2, UD 2, UE 1).
- **Compression:** DistilGPT2 ABSP, r in {0.2, 0.4, 0.6}, with B_0 = floor(r x words). **The primary r is 0.4.** The extractor is
  the frozen semantic one (rho_min = 0.4, eta = 1). If cl(M) does not fit, B_0 is raised to its length; the overrun rate and
  size are reported, and the extra tokens are charged.
- **Controller (Algorithm 1):** J = 2 and epsilon = 0. lambda = 5e-4 loss per token, so one escalation costs as much as 2,000 tokens; 0, 1e-4
  and 1e-3 are sensitivity checks. The acquisition budget is b_0 = 2 x the tokens in the full-context prompt. lambda, epsilon, J and b_0 are not tuned.
- **Actions:** at most k = 8 per step. One is full context; the others each retrieve an omitted span and its closure. Omitted spans linked
  by a predicted edge to a span in E_t come first, then the highest rho (ties: source order). The estimated cost of an action is the token
  count of the next decision prompt, which is exact. An action is infeasible if it costs more than b_t or has been executed already. Agent
  consultation (P3) and the Chain of Agents baseline (B6) are **not included**.
- **Verification:** fails if a span in E_t has a predicted dependency in U_t; the output is then H. The paper's other check, for opposing
  constraints, has no finalised rule, so it is **not implemented**; the write-up must say so.
- **Utility model:** the features in Section 4.7 only, with no gold labels or gold spans: p_t, the minimum risk, omega, rho, predicted category,
  link to E_t, unresolved dependencies, last verification, cost, and whether the action is full context. Targets are the realised
  Delta L, including negative values. For each p5_train instance and r, every candidate is executed at t = 0, and again at t = 1 after one uniformly
  random t = 0 candidate. Ridge (standardised features, alpha = 1) and LightGBM (200 trees, learning rate 0.05, 15 leaves,
  at least 30 samples per leaf, seed 20261201) are compared by mean squared error on p5_dev targets built the same way. The lower one is used
  and **frozen and committed before the test run**. For each other loss matrix, the utility model is refitted from the same
  saved probabilities, using the same model type.

## 3. Methods (all with the same model, temperature and decision rule)
| Name | Description |
|---|---|
| **Always escalate** | Always H; no tokens; coverage 0 |
| B0 | Full context |
| B1 / B2 | Random / ABSP word compression |
| B4 | ABSP, with every span that the frozen lexical cues class as a constraint restored in full (extra tokens charged) |
| B5 | ABSP, then restore the omitted span (fewer than half its words kept) most similar to the query, and decide again |
| P1 | Dependency-aware ABSP, no acquisition; verification on, as in P2 at t = 0 |
| P2 | P1 + learned acquisition (the proposed method) |

Ablations of P2:
- **Random or relevance acquisition:** the same P1 start, candidates and verification, with **exactly as many acquisition steps as P2 took on that
  instance** (fewer if none is feasible). Candidates are picked uniformly at random (seeded) or by highest rho. Full context is not a candidate.
- **No dependency edges:** no edges in selection, closure or verification, and no edge features. The utility model is refitted without
  them **on the same rollouts, which were generated with edges**. This limitation will be reported.
- **No escalation:** the lower-risk action of A or D is always used, and verification is ignored.
- **Symmetric loss:** the symmetric matrix is used to choose actions and to evaluate them.

Cost-sensitivity: the default, moderate (UA 5), severe (UA 20) and symmetric matrices. Only the default can decide the verdicts.

## 4. Outcomes
1. **Native expected loss**, always next to **coverage** (1 - escalation rate) and the **unsafe approval rate**. Always escalate
   appears in every loss table and frontier plot.
2. **Loss at matched coverage c**, so that a method cannot win just by escalating more. For each method, instances are ranked by the estimated
   risk of their better autonomous action, min(R(A), R(D)), lowest first. Instances that fail verification come after all the others; ties
   follow file order. The first ceil(c x n) take that action and the rest take H. The loss is averaged over all n. **The primary c is 0.5**;
   0.3 and 0.7 are secondary. Ranking uses only model outputs, never labels.
3. **Per-request token cost, in two pre-specified views.** Every component is also reported separately: DistilGPT2, sentence
   encoder, and decision-model tokens (prompt included, summed over all calls). So are model calls, and the latency of
   each component when it was first computed.
   - **(a) Total tokens, including DistilGPT2 every time. PRIMARY, as Section 3 says.**
     a = DistilGPT2 + encoder + decision tokens.
   - **(b) Amortized, with ABSP scoring cached per policy.** ABSP scoring does not depend on the query, so in deployment it can run once
     per policy. The cost with a cache hit is b = encoder + decision tokens; the first request for a policy still costs (a). With K
     requests per policy, the mean cost is encoder + decision + DistilGPT2 / K. **The headline (b) is the cache-hit cost, the limit for large K,
     so it is a best case for this cache.** K = 1 gives (a); K = 10 and 100 are also reported, plus the smallest whole K at which the method's mean
     cost is below B0's (or "none").
   - **(b) was added after the re-test token table had been seen.** The author asked for it in the same message that approved Phase 5. It
     must be described that way wherever it is reported, and it never replaces (a).
   - **The benchmark cannot measure reuse.** No policy text in the Phase 5 files is used by more than 2 requests, and those are
     counterfactual pairs. K is an assumption about deployment, not a result.
   - **Encoder tokens are charged in both views.** The encoder reads every span (about 365 tokens per request on the older extractor data), so
     methods that use it may cost more than B0 **even in view (b)**. Span embeddings do not depend on the query either. Costs
     with those cached too (only the query is encoded) are shown as **supplementary view (c)**, which the assistant added. No claim may be based on (c).

## 5. Hypotheses and verdicts (p5_test, 7B, default loss, r = 0.4)
Differences use a paired bootstrap with 10,000 resamples of counterfactual clusters (seed 20261201) and 95% percentile intervals.

**H2 (primary: decision quality)** is SUPPORTED only if all of these hold; otherwise it is NOT SUPPORTED:
1. P2's native loss is lower than always escalate's (upper limit of the interval for P2 - always escalate < 0).
2. At c = 0.5, P2's loss is lower than P1's (upper limit of P2 - P1 < 0): acquisition helps.
3. At c = 0.5, P2's loss is lower than that of relevance acquisition with the same number of steps (upper limit < 0): learning helps.

If P2 makes no acquisitions, H2 is NOT SUPPORTED. Nothing else can replace a failed condition. All three must hold, so no
correction for multiple tests is needed. The comparisons with B0 and every other method are reported but are not part of H2.

**Token savings** are separate claims, and do not change H2. In each view, P2 "uses fewer tokens than full context" only if
the upper limit of the interval for P2 - B0 is below 0. (a) decides the main claim. If it holds only in (b), the paper must say
that there is no saving in (a), and that a saving exists only with cached scoring and enough requests per policy. **The likely result, stated in advance:**
no saving in (a) on these short policies, and possibly none in (b).

Everything else, including other values of r, c, lambda and the loss matrix, the ablations and the per-family results, is **secondary and descriptive**.
Longer policies are out of scope: they would be a separate experiment with its own plan.

## 6. Order of work
1. Commit this plan and the data generator.
2. Build and unit-test the code. Debug with the 1.5B model on p5_train and p5_dev only; those runs are for development, not evidence. No
   decision model sees p5_test until step 4.
3. With the author's approval, run 7B on p5_train, p5_dev and p5_cal. Fit the temperature and the utility model. **Commit the frozen models
   and code.**
4. With the author's approval, run p5_test **once** with that commit. A run that fails for technical reasons may be repeated with the same settings, and every
   attempt is logged. A finished run is never repeated.
5. Report every outcome, whatever it shows. Tables and the safety-cost frontier plots, for both (a) and (b), are generated by script
   from the raw results.

---

# Amendments

## Amendment 1 (2026-12-01): before any 7B Phase 5 run
Requested by the author. The sections above are unchanged; where they differ from this amendment, **this amendment applies**.

**What had been seen when this was written**
- Everything in Section 0.
- **No 7B model had been run on any Phase 5 data, and no decision model had been run on p5_test.**
- **1.5B code checks on p5_train, p5_dev and p5_cal (development only).** A 12-instance-per-split debugging run covered rollouts, fitting
  and evaluation on p5_dev. 99% of its training targets were zero, dev targets were all zero, P2 acquired nothing at any r, and every
  method shown in its frontier plot had 0% coverage. A 4-instance-per-split rehearsal ran rollouts only. Neither is evidence, and neither was used for any change below.
- **Structural diagnostics on p5_train and p5_dev (541 instances) with the frozen extractor and no decision model** (items A to C).
  Item A used the gold critical spans as an offline diagnostic. The controller never sees them.

**A. Primary r: 0.2 instead of 0.4.** It applies to every H2 condition and to the token claims; r = 0.4 and 0.6 are secondary.
The choice is **based on how many gold-critical spans P1 drops, not on any decision results**: 146 / 65 / 14 at r = 0.2 / 0.4 / 0.6
across those 541 instances. At 0.4 there is little for acquisition to recover. It is a choice made after seeing a property of the
train and dev data, and must be reported as such. **Known cost:** at r = 0.2, cl(M) does not fit B_0 in 47.5% of those instances (18.5%
at 0.4 and 1.8% at 0.6), so P1 and P2 often start with more than the nominal 20% of words. The rate and size of overruns are reported, the tokens are charged, and
r = 0.2 must not be described as a 20% context whenever cl(M) overruns.

**B. New feature, "soft link".** For each retrieval candidate, the feature is the highest cosine similarity between the embedding of its
omitted seed span and that of any span in E_t. It is 0 for full context and when E_t is empty. The embeddings come from the frozen sentence
encoder and are already computed for rho, so this adds **no** encoder tokens. Labels and gold spans are not used. The predicted category of
the candidate, which the author also asked for, **was already a feature** in Section 2 and is kept. Reason: closure selection makes the hard link always 0. In the
diagnostic, 0 of 11,989 candidate actions were retrievals linked to E_t. The hard-link and unresolved-dependency features are kept,
although they are constant when edges are used. The soft link does not use predicted edges, so it **stays in** the "no dependency edges" ablation.

**C. Verification is removed from the controller.** H now comes only from the cost-sensitive rule. This changes Section 4.7's and
Algorithm 1's stopping rule, as well as these parts of the plan:
- P1 and every version of P2 run without verification.
- The "last verification result" feature is removed, because the controller no longer makes that check. It carried no
  verification information: the check always passed, so the value only showed the step.
- Matched-coverage ranking (Section 4.2) uses risk alone, with ties in file order. Verification no longer puts cases last.
- The "no escalation" ablation now only stops the cost-sensitive rule from choosing H.

The check is still computed as a **diagnostic**, and its result is never used. **Its vacuity will be reported as a finding:** E_0 and every retrieval are
closed under the predicted edges, so no retained span can have a predicted dependency that is omitted. The diagnostic
found 0 failures in 541 starting states at each r, and 0 after 11,989 single actions. This follows from the design and says
nothing about whether the predicted edges are right: missing edges cannot be detected this way. Failures (expected: 0) will also be
counted in the 7B rollouts and the test run. The opposing-constraints check is still not implemented.

**Unchanged:** the data and their hashes, splits, 7B model, temperature procedure, loss matrices, lambda, epsilon, J, k, b_0,
utility-model types and how one is chosen, baselines, the three H2 conditions and their thresholds (now at r = 0.2), matched coverages, bootstrap,
cost views (a), (b) and (c) and what may be claimed from them, the single test run, and the order of work.

## Correction to Amendment 1 (2026-12-01): facts only, no change to the method
Written while the 7B training rollouts were running and before any of their results had been seen. Code, features and analysis are
unchanged. Amendment 1 says that closure selection makes the hard link "always 0" and calls the hard-link feature "constant". **That is wrong.**
- Exceptions are linked both ways, so under closure they cannot be split from the clause they modify.
- A threshold is linked to its boundary clause **in one direction only**. If the boundary clause is in E_t and the threshold is
  not, the threshold is a hard-linked candidate. On p5_train and p5_dev, 126 of the 1,370 predicted edges are one-way.
- The earlier diagnostic covered only t = 0, where 0 of 11,989 candidate actions were hard-linked. A new one (frozen extractor, approximate
  token counts, no decision model or labels) covered every t = 1 state reached by one t = 0 action (full context included). There, **2 of 75,496** candidate
  actions were hard-linked (1 / 1 / 0 at r = 0.2 / 0.4 / 0.6). So the hard link is **almost always 0, not always**.
- The **unresolved-dependency count is always 0 whenever edges are used**. E_0 and every set added to it are closed, and a union of
  closed sets is closed. The new diagnostic found no exceptions. The finding that verification cannot fail therefore still holds, for the same reason.

## Amendment 2 (2026-12-01): after the 7B rollouts were collected, before anything was fitted
Requested by the author. **What had been seen:** file completeness (row counts, instance IDs, commit, model version and feature names) and, for this
amendment, three inputs that do not depend on decisions: the unresolved-dependency count, the hard link and the diagnostic verification result.
**No probability, decision, loss or Delta L from the 7B Phase 5 data had been looked at, and nothing had been fitted.** No decision model had been run on p5_test.

**Change: the unresolved-dependency count is removed from the utility model's features.** It is always 0 when edges are used (see the
Correction above), and was 0 in all 22,063 saved p5_train and p5_dev rows. A unit test on synthetic data shows that removing an always-zero input
does not change the predictions of ridge or LightGBM with these settings. The rollouts are **not** repeated. The saved rows still contain
the count, but fitting no longer reads it. The models now have **20** inputs, or **19** without edges: p_t (3), minimum risk, omega,
rho, soft link, cost / 1000, the full-context indicator, 10 category indicators, and the hard link (left out of the no-edges ablation).

**Noted, not changed:** the hard link was also 0 in all 22,063 rows, so neither model can learn from it, even if it is nonzero
on p5_test. It follows that the no-edges ablation's utility model gives the same predictions as P2's for the same inputs. That ablation can differ from P2 only
through selection, closure and which candidates are offered. Everything else is unchanged.
