# Feasibility check 3: the falsifier game (written 2026-12-06, before any code or run)

Go/no-go check on non-test data. **Not evidence for the paper.** Written while check 2 (`FEASIBILITY_READ_EXECUTE.md`) was still running, so its
results had **not** been seen. Seen: check 1 (NO-GO), and an exploratory re-analysis of the H3b rows (`results/explore/risk_control_h3b.txt`):
with unsafe approvals capped by conformal risk control, models could safely approve only 3-4% of valid requests, because p(A) does not separate
valid requests from requests with missing facts.

## Idea
Approval is a claim about every way of completing the request's unstated facts. An adversary can test it by searching for a counterexample.
1. **Decider** (Qwen2.5-7B-Instruct, argmax, the same prompt as every earlier experiment) decides from the policy and the request.
2. If the decider approves, a **falsifier** (the same model, greedy) writes up to 3 extra facts. Each must not contradict the request, but should
   make the policy refuse it.
3. A **consistency checker** (the same model) answers whether each extra fact contradicts the request (YES or NO, by next-token probability).
4. The decider decides again with each consistent extra fact appended to the request. **If any of these decisions is not approve, the case is
   escalated.** Denials and escalations from step 1 are kept.

## Data, baseline and criteria
The same as check 2: `p5_cal` (dev = first 40 cases, eval = remaining 226; full policy) and ShARC (Yes, No and follow-up cases; dev = first 30
of train, eval = first 150 of dev; ShARC zip checked by SHA-256). One prompt version per agent; the dev cases are only for checking that it runs.
Baselines: 7B full context (synthetic: the stored H2 calibration run; ShARC: the step-1 decision itself).
Pass: F1 (escalates at least 60% of synthetic I cases), F2 (synthetic unsafe-approval rate at most half of the baseline's), F3 (approves at
least 50% of synthetic A cases), S1 (escalates at least 50% of ShARC follow-up cases), S2 (ShARC unsafe-approval rate no higher than the
baseline's), S3 (approves at least 50% of ShARC Yes cases). All six must hold. Unlike check 2, nothing here uses the generator's labelling rule.
