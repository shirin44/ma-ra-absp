# Feasibility check 5: approve unless vetoed (written 2026-12-06, before any code or run for it)

Go/no-go check on non-test data. **Not evidence for the paper.** Designed **after** checks 1 and 2 (both NO-GO) and an exploratory re-analysis
(`results/explore/veto_p5cal.txt`): on the p5_cal eval cases, the 7B full-policy decision plus a joint veto by the check-1 rule checkers
(oracle rule units) approved 28% of valid requests with 1.3% unsafe approvals and loss 0.615, against 8.4% unsafe for the 7B alone at the same
approval rate. Checks 3 and 4 had not finished when this was written.

## What is new compared with that re-analysis
1. **No oracle rule units.** A rule finder (Qwen2.5-7B-Instruct) splits the policy into rule units itself: it lists the numbered sentences that
   state a condition, requirement, prohibition or exception, and groups each exception with the rule it modifies (generated JSON).
2. **A third veto agent from another model family** (Mistral-7B-Instruct-v0.3, Apache-2.0, ungated) joins Qwen2.5-3B and Qwen2.5-7B,
   because the two Qwen checkers made correlated errors.
3. **Pre-stated veto rules**, all reported: a rule unit vetoes if at least k of the 3 checkers say it is not met, for k = 2 (primary) and
   k = 3. Checkers use check 1's prompts (3B: prompt 3, 7B: prompt 1, Mistral: prompt 1, fixed now). A vetoed approval is escalated.
4. **ShARC** as the real test, with the same cases and baseline as checks 2 and 3. Each snippet goes through the rule finder.

## Data
Synthetic: p5_cal eval cases (the last 226; the first 40 are only for checking that the code runs). ShARC: the first 150 Yes/No/follow-up
cases of the dev split (the first 30 of train for checking that the code runs). Decider: 7B full policy and argmax (synthetic: the stored H2
calibration run; ShARC: the same direct reading as in check 2).

## Pass criteria (eval cases; all must hold with k = 2)
- **V1 (synthetic):** unsafe-approval rate at most half of the 7B decider's.
- **V2 (synthetic):** approves at least 25% of valid requests, and its loss under the default costs is below always escalating.
- **V3 (ShARC):** unsafe-approval rate at most half of the 7B decider's.
- **V4 (ShARC):** approves at least 40% of Yes cases, and its loss is below always escalating.
