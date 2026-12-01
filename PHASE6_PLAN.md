# Phase 6 plan: Decide-Challenge (H3)

Written 2026-12-02 at the author's request. The git commit that adds this file fixes it, together with the data generator, the method
and the B6 baseline. Later changes go in a dated "Amendments" section that says which results had been seen.

## 0. What was already done and known
- **Order of work, stated honestly.** The author asked for the plan before anything was built. When that message arrived, the data
  generator, `agents/decide_challenge.py`, `agents/chain_of_agents.py` and their unit tests **had already been written**. Unit tests had
  been run with stand-in models. The runner and report had not been written. **No language model had been run on any Phase 6 data, and
  p6_test had only been used for data checks** (its size, labels, word counts and hash). An earlier idea for Phase 6 (P3: selective workers inside the
  P2 controller) was **never built**; the author replaced it with Decide-Challenge before any Phase 6 run.
- **All H1 and H2 results had been seen**, including that H2 was not supported. Decide-Challenge was designed after that. H3 is
  a pre-registered test on new data of a method designed with that knowledge. It is not independent of the earlier results.
- In the H2 test (short policies, r = 0.2, temperature 6.279), the losses were: ABSP 0.839, P1 0.733, P2 0.733, full context 0.757 and always
  escalate 0.866. So **P1 alone may beat ABSP here too**, and H3's first condition could be met with no help from the challengers. Section 5 deals with this.
- The semantic extractor's errors on the test2 phrasings had been seen: it found no prerequisites there, and its category labels were unreliable. Challengers read only
  spans that the extractor gives one of six types, so they cannot flag a clause that it labels differently. **Conjunctive clauses and the base rule are
  not among the six types**, so the challengers never see a span given either label, although either can be gold-critical.
- The new families and test3 phrasings were first written for exploratory studies X1 to X4, which have not been run. X3 and X4 also use
  these two families, with different cases. **If those studies run later, they must state this overlap.**

## 1. Data (new; `generate_long` in `benchmark/build.py`)
Policies have 1,000 to 3,000 words (targets 1,100, 2,000 and 2,900) and use the same rule engine. About half of the extra clauses are off-topic rules with
realistic wording and cue words, each limited to another kind of request ("For a parking permit only, ..."). The rest are administrative.
None affects f*. Every family x length x case type (A, A by exception, D, I) has the same number of base cases.

| File | Use | Families | Phrasings | n | Clusters | A / D / I | SHA-256 |
|---|---|---|---|---|---|---|---|
| p6_test | **one final run** | vehicle_booking, training_sponsorship (never used before) | test3 (never used before) | 219 | 120 | 80 / 109 / 30 | `b73c7961e1a86c02ccdebd12e1f423cca612916c56c6ca2c7250a3f5ab26127a` |
| p6_cal | temperatures only | vendor_payment | dev2 | 60 | 60 | 30 / 15 / 15 | `3b9d8e5598a95eb76bff5e481b7dc34100df57eea38715cf5e26742589ec184b` |
| p6_dev | technical checks only | travel | dev2 | 12 | 12 | 6 / 3 / 3 | `8b988c58258bad8a54441b70d644316c2d0b3797cbb0853a0130b39d885d545c` |

p6_test includes counterfactual pairs; p6_cal and p6_dev do not. Always escalating has a loss of 189/219 = **0.8630** on p6_test, known from the labels.
Phase 6 has **no training data**, because nothing is trained.

## 2. Methods (Qwen2.5-7B-Instruct, fp16, same model version as H1 and H2; nominal r = 0.2)
All methods use the cost-sensitive rule with the default costs (UA 10, IR 2, UD 2, UE 1). Generation is greedy. The same evidence is always rendered the same way.

**Decide-Challenge (DC).** Settings are in `configs/default.yaml: phase6`, and the exact prompts are in the code.
1. **Decider:** proposes d0 from E_0, the output of dependency-aware compression (P1), with the same frozen extractor and settings as H2.
   If cl(M) does not fit, the budget is raised as in Section 4.4; this is reported and charged.
2. **Challengers:** the omitted spans with predicted type exception, prerequisite, negation, threshold, authorization or temporal are split, in source order, into
   chunks of at most 400 words. One challenger reads each chunk, together with the request and d0 (including when d0 is escalate). It returns the IDs of spans that
   would change d0 or show that information is missing. It does not see E_0. Output is capped at 32 tokens. Only IDs from its own chunk count, at most 5
   per challenger; any others are discarded and counted. Nothing is generated from free text.
3. **Negotiation (one round):** with no valid flags, d0 is final. Otherwise, the flagged spans and their closure are restored, and the decider
   decides again (d1). Each challenger that flagged a span then sees the new evidence, d1 and its flagged clauses, and answers AGREE or OBJECT. The label with
   the higher next-token probability counts. **If any of them objects, the result is escalate; otherwise it is d1.**

**Baselines**
| Name | Description |
|---|---|
| Always escalate | Always H; 0 tokens; coverage 0 |
| Full context (B0) | The whole policy |
| ABSP (B2) | Word-level ABSP at r = 0.2 |
| **P1** | The same E_0 as DC, **with no challengers**: it isolates what the challengers add |
| P2 | Learned acquisition, frozen as in H2 (models from `c779106`). Its features use the H2 temperature (6.279), and its decisions use the Phase 6 temperature. Its utility model was trained on **short** policies and is not retrained, so it is used outside the conditions it was trained for |
| **B6** | Chain of Agents (Zhang et al., 2024), with prompts based on the paper's published ones. The whole policy is split into chunks of at most 500 words, and workers run in order, each adding to a note (at most 256 tokens). A manager sees only the last note and decides, with the same label scoring and cost-sensitive rule. B6 uses no proxy model, encoder or extractor. The share of notes that reach the cap is reported |
| **Oracle** | ABSP plus every gold-critical span that it did not keep in full, as in H1. **Diagnostic upper bound that uses gold labels, not a method** |
| Oracle on E_0 | E_0 plus every omitted gold-critical span. A secondary diagnostic; not used in H3 |

**Temperatures** are fitted on p6_cal before the test and then frozen: one on full-context decisions, for every method except B6, and **one
for B6**, on the manager's decisions after the full chain. B6 has its own because its manager reads notes instead of policy text, and using the other temperature
could put it at a disadvantage. The agree/object choice and the challengers' outputs use no temperature.

## 3. Outcomes
- **Native expected loss** (primary), always shown with **coverage** (1 - escalation rate) and the **unsafe approval rate**. Always escalate is in every table. Also accuracy
  and loss at matched coverage 0.3, 0.5 and 0.7. Cases are ranked as in Phase 5, by min(R(A), R(D)) from the last decider call. DC's disputed cases come last.
- **Tokens** per request in views (a), primary, and (b), defined in `PHASE5_PLAN.md`: agent prompts and generated tokens count in both. **View (b) was added after the
  H1 re-test token table had been seen.** Also proxy, encoder, decider/manager and agent tokens separately, and (b) with K = 10 and 100.
- **Model calls** (decider/manager and agent calls), and **latency** as the sum of measured times, with calls made one after another. Challengers could run in parallel; this is not measured.
- **Challenger diagnostics** (gold labels are used only for this analysis, after the run): the share of challengers and of cases with a valid flag; **flag precision** =
  the share of distinct flagged spans per case, before closure, that are gold-critical, and separately the share that are in the gold minimal sufficient set; recall of gold-critical
  spans omitted from E_0, and the share of them that challengers could see; invalid IDs and outputs that reach the cap; review outcomes, disputes, and how many
  decisions changed from d0 to the final action, and how many of those became correct or wrong.

## 4. H3 (p6_test, default costs, r = 0.2)
Differences use a paired bootstrap with 10,000 resamples of counterfactual clusters (seed 20261202) and 95% percentile intervals.

**H3 is SUPPORTED only if all three conditions hold; otherwise it is NOT SUPPORTED.**
1. **Better than ABSP:** the upper limit of the interval for loss(DC) - loss(ABSP) is below 0.
2. **Better than Chain of Agents:** the upper limit of the interval for loss(DC) - loss(B6) is below 0.
3. **Closes at least X = 50% of the ABSP-to-oracle gap.** With G = loss(ABSP) - loss(Oracle), both of these must be true:
   (i) the lower limit of the interval for G is above 0, so there is a gap to close;
   (ii) (loss(ABSP) - loss(DC)) / G is at least 0.50, as a point estimate. If (i) fails, condition 3 is NOT MET and no fraction is given.
   The interval for (loss(ABSP) - loss(DC)) - 0.5 x G is also reported, but does not decide the condition.

All three conditions are required, so there is no correction for multiple tests. **X = 50% was chosen as "at least half", with no Phase 6 results.** The first two conditions need
interval evidence; 3(ii) is a point estimate, which is weaker, and must be described that way.

## 5. How the result must be read
1. **Attribution.** H3 compares DC with ABSP, but DC starts from P1's evidence. The report must always show DC - P1 (loss difference and interval). If the upper limit
   is not below 0, it must say **that there is no clear evidence that the challengers help, even if H3 is supported**, because the gain over ABSP could come from compression.
2. **Escalation.** DC can also lower its loss by escalating disputed cases. Coverage, matched-coverage loss and the always-escalate baseline must appear next to the verdict. The report must
   say so if DC does not beat always escalating (the upper limit for DC - always escalate is not below 0).
3. **The gap is measured from ABSP.** The oracle restores spans to ABSP, not to E_0, so DC could close more than 100% of it. The fraction is not capped, and it is not a measure of how well the challengers find clauses.
4. **No token claim is part of H3.** In view (a), ABSP reads the whole policy with DistilGPT2, and E_0 also uses the sentence encoder. Both costs grow with policy length,
   so **DC is not expected to use fewer total tokens than full context**, in either view. DC - B0 and DC - B6 token differences, with intervals, are descriptive.
5. All comparisons not in Section 4 are **secondary and descriptive**. Anything not in this plan is **exploratory** and labelled that way.
6. The policies are synthetic, the same AI assistant wrote the generator and methods, and 219 cases in 120 clusters may be too few to detect small differences.
   A result that is not clearly better is not evidence that the methods are equal.

## 6. Order of work
1. Push this plan (with the code it fixes) **before any model runs**.
2. Write the runner, report and their tests. Debug with the 1.5B model **on p6_dev only**; that is not evidence.
3. **Session 1:** run 7B on p6_cal (full context, and the full chain) and run every method on p6_dev. **The 7B p6_dev run is only for technical checks:** run time, memory, whether
   outputs can be parsed, and how often caps are reached. Its decisions and losses are not analysed. The method may change after this only to fix a technical failure,
   through a dated amendment before the test that says what was seen. The H3 conditions and X will not change. Then fit the two temperatures, and commit them
   with the code (the **freeze**).
4. **Session 2:** run p6_test **once**, from the frozen commit. The runner refuses to start unless the frozen files are committed, there are no uncommitted changes
   outside results/, the full model is used, and there are no test results yet. The raw results are committed before they are read.
5. **Session 3 is only for a technical failure of the test**, using the same commit and settings. Every attempt is logged. A finished run is never repeated.
6. Report every outcome, whatever it shows. All tables and figures are generated by script.

## 7. Separate post-hoc analysis (EXPLORATORY; not part of H3)
At the author's request, P2 and ABSP (B2) will be compared using the **finished H2 test results** (p5_test, default costs). Both losses, and the fact that P2's is lower, **had already been seen**. The
comparison uses native loss and loss at 50% coverage, at r = 0.2 (first), 0.4 and 0.6. Differences are paired, with the Phase 5 bootstrap (10,000 resamples of clusters, seed 20261201) and 95% intervals.
It needs no new runs, has no pass/fail criterion, cannot change the H2 verdict, and is not corrected for multiple comparisons.

---

# Notes and amendments

## Note 1 (2026-12-02): after session 1, before the test. The method, H3, its conditions and X are NOT changed
**What had been seen:** session 1's technical dev check (no decisions or losses), and the 60 p6_cal cases with their labels. **No model had been run on p6_test.**
- **Technical:** 33/33 challenger outputs could be parsed. There were no invalid IDs or challenger caps, and the peak GPU memory was 15.9 GB. The mean time was 46 s per dev case, so the
  test should take about 170 minutes of model time. There was no technical failure, so there is no amendment to the method.
- **Temperatures (fitted as planned, now frozen): 15.056 for full context and 42.807 for B6.** Both are very high, and the B6 value is close to the search limit of 50. After fitting,
  the NLLs are 1.073 and 1.092, almost the same as uniform guessing (1.099).
- **At these temperatures, all 60 p6_cal cases are escalated, both with full context and with B6 (coverage 0%).** Under full context, the highest p(A) is 0.55 (approval
  needs 0.90) and the highest p(D) is 0.46. Argmax accuracy on p6_cal is 0.467 with full context (below the 0.50 majority rate) and 0.350 with B6.
- **B6's notes reached the 256-token cap in 262 of 280 cases in calibration and 53 of 56 in the dev check.** This may put B6 at a disadvantage. Its prompts and
  cap were fixed in advance and are not changed. The result must be reported with the share of notes that reached the cap.
- **Expected result, stated before the test:** most or all methods may escalate every case. Their losses would then be at or near 0.863, the differences would be near 0, and the
  ABSP-to-oracle gap may not be clearly above 0. H3 would then be **NOT SUPPORTED because the cost-sensitive rule gives almost no automatic decisions**. That would **not** be evidence
  that challengers cannot help, and the report must say so. If coverage is near zero for every method except always escalate, the verdict must be described as uninformative about the challengers.
- **Why the test still runs as planned:** the author approved it in advance and ruled out changing criteria after seeing results. Changing the temperature procedure or the decision rule
  now would change the method after seeing data. Any new design needs its own plan and new test cases.

**EXPLORATORY argmax analysis, added here before the test but after seeing the calibration results above.** It cannot change the H3 verdict. Each method's last
decider or manager log-probabilities are mapped to an action by argmax (A to approve, D to deny, I to escalate), which does not depend on temperature. DC's disputed cases still take H. Always escalate is
the reference. For each method, the report gives loss (default costs), accuracy, coverage and unsafe approval rate, and the paired differences DC - P1, DC - ABSP, DC - B6 and ABSP - oracle, with
the same bootstrap. **Limit:** DC's challengers still respond to the cost-sensitive proposal d0, which may nearly always be escalate, and reviews
respond to d1. So this analysis looks at the evidence that DC ended up with, under a different final rule. **It is not a test of a Decide-Challenge method that uses argmax decisions.**
