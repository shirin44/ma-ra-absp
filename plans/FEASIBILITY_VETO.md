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

## Result (generated from `results/feasibility_45/feasibility_veto/summary.json`)

- **synthetic** (226 cases; rule-finder failures 37):
  - always escalate: {'valid approved': 0.0, 'missing escalated': 1.0, 'unsafe approvals': 0.0, 'loss': 0.872}
  - decider alone: {'valid approved': 0.753, 'missing escalated': 0.0, 'unsafe approvals': 0.177, 'loss': 2.009}
  - veto k=1 (found units): {'valid approved': 0.37, 'missing escalated': 0.276, 'unsafe approvals': 0.088, 'loss': 1.314}
  - veto k=2 (found units): {'valid approved': 0.617, 'missing escalated': 0.138, 'unsafe approvals': 0.119, 'loss': 1.522}
  - veto k=3 (found units): {'valid approved': 0.704, 'missing escalated': 0.103, 'unsafe approvals': 0.15, 'loss': 1.774}
  - veto k=1 (oracle units): {'valid approved': 0.074, 'missing escalated': 0.793, 'unsafe approvals': 0.0, 'loss': 0.558}
  - veto k=2 (oracle units): {'valid approved': 0.148, 'missing escalated': 0.793, 'unsafe approvals': 0.0, 'loss': 0.531}
  - veto k=3 (oracle units): {'valid approved': 0.284, 'missing escalated': 0.69, 'unsafe approvals': 0.013, 'loss': 0.615}
- **sharc** (150 cases; rule-finder failures 0):
  - always escalate: {'valid approved': 0.0, 'missing escalated': 1.0, 'unsafe approvals': 0.0, 'loss': 0.733}
  - decider alone: {'valid approved': 0.683, 'missing escalated': 0.575, 'unsafe approvals': 0.113, 'loss': 1.453}
  - veto k=1 (found units): {'valid approved': 0.302, 'missing escalated': 0.725, 'unsafe approvals': 0.047, 'loss': 0.973}
  - veto k=2 (found units): {'valid approved': 0.54, 'missing escalated': 0.6, 'unsafe approvals': 0.1, 'loss': 1.387}
  - veto k=3 (found units): {'valid approved': 0.651, 'missing escalated': 0.6, 'unsafe approvals': 0.1, 'loss': 1.34}
- Criteria: {'V1': False, 'V2': False, 'V3': False, 'V4': False}. **Verdict: NO-GO.**
- With rules found by the 7B (instead of the generator's annotations), the veto lost most of its effect; with oracle rules and the third (Mistral) checker, it
  blocked so often that few valid requests were approved.
