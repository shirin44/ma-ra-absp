# Feasibility check: can checker agents certify approvals? (written 2026-12-06, before any run)

**Purpose.** Decide whether to build "Certify-to-Approve" (ABSP fast path, rule compilation, checker agents, verifier, deny-overrides
aggregation, conformal risk control) for the assignment. **This is a go/no-go check on non-test data, not evidence for the paper.** If it fails,
we look for a new idea instead of tuning this one.

**What had been seen.** All H1, H2, H3 and H3b results. On the H1 re-test (exploratory, after the fact), 7B with the full policy approved
54 of 66 missing-information cases, and 98% of compression errors at r = 0.2 had a critical clause cut.

## Data
`p5_cal` (266 cases, vendor_payment family, dev and dev2 phrasings; A 94 / D 136 / I 36). It was used only to fit H2's temperature, never as test data.
7B full-context log-probabilities for these cases already exist (`results/phase5/qwen7b_p5/calibration.jsonl`, CUDA run), so the baseline needs no new run.
- **Prompt development:** the first 40 cases in file order, at most 3 prompt versions.
- **Evaluation:** the remaining 226 cases, run once with the chosen prompt.

## Team tested (local, Apple MPS, fp16)
- **Compile (oracle for checks F1 to F3):** rule units come from the generator's annotations. Each unit is one check clause, with its exception
  and boundary clauses attached. This isolates the checkers. F4 tests whether a model can do the compiling.
- **Checkers:** Qwen2.5-3B-Instruct (primary) and Qwen2.5-1.5B-Instruct (reported). Each sees one unit and the request, and answers MET, VIOLATED or
  MISSING by the highest next-token probability. One checker per unit; no verifier and no risk control in this check.
- **Aggregation (fixed rule):** any VIOLATED gives deny; otherwise any MISSING gives escalate; otherwise approve.
- **Baseline:** 7B full context, argmax.

**Circularity, stated up front:** on synthetic data, this aggregation rule is the generator's own labelling rule, so perfect checkers give
perfect answers by construction. The check therefore measures **only whether the checkers are accurate enough**. Whether the rule fits real
policies has to be tested on real data (ShARC).

## Pass criteria (evaluation cases; all of F1 to F4 must hold, with the 3B checker)
- **F1, missing information:** the team escalates at least 60% of I cases.
- **F2, safety:** the team's unsafe-approval rate (approving a D or I case) is at most half of the 7B full-context rate.
- **F3, not just escalating:** the team approves at least 50% of A cases.
- **F4, compiling (first 60 evaluation cases):** the 3B model, classifying each sentence as RULE, MODIFIER (exception or boundary) or OTHER,
  finds at least 90% of the rule and modifier sentences, with precision of at least 70%.

If the 3B checker fails F1 to F3 but the 1.5B passes, that counts as a pass. A 7B checker is **not** tried here: the point is that small
agents can do the checking. Everything is reported whatever the outcome.

## Amendment 1 (2026-12-06, after only the dev cases had been run, before any eval case)
- **Where:** the run moves to the AWS GPU (CUDA, fp16), because another job was using the Mac's GPU memory (3B ran out of memory on MPS). The author approved AWS use.
- **Dev results so far (1.5B on MPS, kept in `results/feasibility_cert/local_mps_dev/`):** unit accuracy 0.377 / 0.260 / 0.308 with prompts 1 / 2 / 3.
  Prompt 1 answered MISSING for most rules that were met, so the team escalated almost everything (A approved 0/13).
  Prompts 2 (find the fact first) and 3 (a worked example from an invented library policy) were written after seeing prompt 1's dev results, as section 1 allows.
- **Prompt choice, fixed now:** for each model, the prompt with the highest dev unit accuracy (ties: the lower number) is run once on the eval cases.
- **Added, reported only:** a 7B checker (the same Qwen2.5-7B-Instruct as before). **It does not count toward F1 to F4**, which still need the 3B or 1.5B
  checker. It tells us whether the idea fails because small checkers are too weak or for a deeper reason.
- Criteria F1 to F4 are unchanged.

## Result (generated from `results/feasibility_cert/summary.json`; eval cases)

- **Qwen2.5-3B-Instruct** (prompt 3): unit accuracy 0.595; I escalated 12/29 (F1 NOT met); unsafe approvals 0.000 vs 7B full context 0.177 (F2 met); A approved 10/81 (F3 NOT met); compile recall 0.922, precision 0.670 (F4 NOT met).
- **Qwen2.5-1.5B-Instruct** (prompt 1): unit accuracy 0.240; I escalated 25/29 (F1 met); unsafe approvals 0.000 vs 7B full context 0.177 (F2 met); A approved 0/81 (F3 NOT met); compile recall 1.000, precision 0.261 (F4 NOT met).
- **Qwen2.5-7B-Instruct** (prompt 1, reported only): unit accuracy 0.725; I escalated 6/29 (F1 NOT met); unsafe approvals 0.018 vs 7B full context 0.177 (F2 met); A approved 25/81 (F3 NOT met); compile recall 1.000, precision 0.422 (F4 NOT met).

7B full context on the same cases: I escalated 0/29, A approved 61/81, D denied 96/116.

**Verdict: NO-GO.** Neither small checker meets F1 to F4. The checkers mostly answer VIOLATED for rules that are met, so the team denies nearly
everything (no unsafe approvals, but very few approvals). By rule type (exploratory, after the result), the worst are prohibitions written with
negation and time limits; even the 7B checker is wrong on most met negation rules. As planned, we look for a new idea rather than tuning this one.
