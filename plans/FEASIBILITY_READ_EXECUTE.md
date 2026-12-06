# Feasibility check 2: "agents read, a program decides" (written 2026-12-06, before any code or run)

Go/no-go check on non-test data. **Not evidence for the paper.** It follows the NO-GO of `plans/FEASIBILITY_CERT.md`, whose results (including
the exploratory breakdown by rule type) had been seen: models read thresholds, prerequisites and approvers well, but judge negated rules and
missing facts badly. This design moves every judgement out of the models.

## Design
1. **Rule reader** (Qwen2.5-7B-Instruct, greedy JSON): turns each rule unit into `{"combine": "all"|"any", "conditions": [...], "exceptions": [...]}`.
   Each condition is `{"fact", "test", "value"}` with test in at_most, less_than, at_least, more_than, equals, not_equals, is_yes, is_no.
   A unit passes if its conditions pass (all or any), or if any exception passes. Unparseable output counts as "unknown".
2. **Fact finders** (Qwen2.5-3B-Instruct, and separately Qwen2.5-7B-Instruct): answer one question per condition about the request.
   Numbers: "give the number or NOT STATED". Categories: "quote the request's words or NOT STATED". Yes/no facts: YES, NO or UNSTATED.
3. **Auditor (code):** a number or quote that does not appear in the request is treated as NOT STATED.
4. **Executor (code):** numeric comparisons; categories match if one normalised text contains the other, otherwise the fact finder model answers
   SAME or DIFFERENT; three-valued logic; deny overrides; any unknown escalates.

## Data and prompt development
- **Synthetic:** `p5_cal` as in check 1 (dev = first 40 cases, eval = remaining 226), oracle rule units as in check 1, 7B full-context baseline
  from the stored H2 calibration run.
- **ShARC** (real government rules, CC BY-SA 3.0, official zip downloaded at run time and checked by SHA-256): cases whose answer is Yes, No or a
  follow-up question. Yes = approve, No = deny, follow-up = missing information (escalate). Each snippet is one rule unit; the request is the
  question, scenario and earlier follow-up answers. Dev = the first 30 such cases of the **train** split; eval = the first 150 of the **dev** split.
  Baseline: 7B reading the snippet directly, argmax, with the same prompt as every earlier experiment.
- **Two rule-reader prompts** (v1 instructions only; v2 plus two worked examples from an invented library policy) are written before any run.
  The one with the higher accuracy on the dev cases (synthetic unit accuracy plus ShARC 3-way accuracy, averaged; ties: v1) is run once on eval.
  The fact-finder prompts have one version each.

## Pass criteria (eval cases; all must hold for at least one fact-finder model, with the 7B reader)
Synthetic: **F1** escalates at least 60% of I cases; **F2** unsafe-approval rate at most half of 7B full context; **F3** approves at least 50% of A cases.
ShARC: **S1** escalates at least 50% of follow-up cases; **S2** unsafe-approval rate (approving a No or follow-up case) no higher than the 7B
baseline's; **S3** approves at least 50% of Yes cases.
On synthetic data the executor's logic is the generator's labelling rule (circular), so F1 to F3 test only reading accuracy; S1 to S3 are the real test.
Everything is reported whatever the outcome. If it fails, we stop and rethink with the author.

## Amendment 1 (2026-12-06, before the AWS run; no 7B output on any case had been seen)
A local crash test with the 1.5B model as reader and finder used the first 3 **eval** cases of each set, by mistake, and two of their traces
were read (outputs deleted; 1.5B only). They showed three code bugs, now fixed: (1) a category test with no value is read as a yes/no question;
(2) the auditor matches whole words only (before, "no" was found inside "not"); (3) a leading "A:" is stripped from answers.
Debug runs now use only dev cases. The design, prompts, data and criteria are unchanged.
