# Pre-registration: H1 re-test on a larger sample

Written 2026-12-01, requested by the author. The git commit that adds this file fixes its content and the selection code.

## What was already known (stated honestly)
- **This was not written before every 7B result was seen.** At 03:24 UTC, before this plan was requested, the assistant's check of
  the 7B pilot's job log showed the two overall verdicts: **SUPPORTED** (current criteria, argmax) and **UNTESTABLE** (original
  criteria, cost-sensitive). It also showed the fitted temperature (3.924). SUPPORTED means the full-context check passed.
- The assistant had **not** seen any 7B accuracy, e_comp, oracle or placebo numbers when this was committed. The result files had
  been copied to the Mac but not opened. When the author requested this plan, the assistant had not yet told them any 7B result.
- All 1.5B results had been seen. The current criteria were set after the first 1.5B results and before any 7B run.
- So this plan is fixed **before the re-test is run and before the detailed 7B pilot numbers were seen**, but not before the 7B pilot verdicts.

## Why
The 1.5B pilot (n = 50) had only 5 to 7 compression errors at each r, too few to trust the oracle/placebo comparison. The same
number of cases is used in the 7B pilot, whose error counts have not been seen.

## Plan
1. **When:** only if the 7B pilot passes the full-context check (B0 argmax accuracy above the majority rate). The SUPPORTED verdict implies
   that it did; this will be confirmed from its tables. The re-test needs another AWS start, which needs the author's approval.
2. **Decision:** the 7B pilot verdict **does not unlock Phase 5**. Phase 5 starts only if the re-test verdict is SUPPORTED under
   `h1_criteria`. If it is NOT SUPPORTED or UNTESTABLE, Phase 5 stays on hold. Both results will be reported, whatever they show.
3. **Sample (`data/confirm.jsonl`, n = 300):** the main set has only 163 dev instances, fewer than the 300 requested. The sample uses all of them,
   plus whole train clusters (a counterfactual pair or a single instance) in random order with seed `seed + 10`, skipping any that would take it
   over 300 (`select_confirm` in `benchmark/build.py`). It contains no calibration or test instances, and no main-set instance is identical
   to a pilot instance. The pilot used the same four families and phrasings, so these are new instances, **not new families**.
   Splits {'dev': 163, 'train': 137}; families {'travel': 163, 'expense': 50, 'leave': 46, 'it_permissions': 41}; labels {'I': 66, 'D': 149, 'A': 85}; majority rate 0.4967.
   SHA-256 of the instance IDs, in order and joined by newlines: `71f8038e118a1b8b793636d3e5bfb7f2368ea4918799e6de57be6e474de1cf6d`
4. **Unchanged from the 7B pilot:** Qwen2.5-7B-Instruct (fp16), prompt and labels, DistilGPT2 ABSP, r in {0.2, 0.4, 0.6}, both placebos,
   seeds, the calibration set (all 136 calibration instances), and every criterion in `configs/default.yaml`:
   - the full-context check: B0 argmax accuracy must be above this sample's majority rate, otherwise UNTESTABLE
   - for `absp_normalized` at one or more r, all at the same r: e_comp >= 0.10; the oracle fixes >= 50% of compression errors;
     the oracle fixes more than `placebo`; and it fixes more than `placebo_constraint` on the errors where both restore
     the same number of spans (with none, this is not met)

   The verdict is calculated by `pilot_report.py` with no manual choices. The original criteria (`h1_criteria_v1`) are reported too,
   but do not decide Phase 5. The oracle is a diagnostic upper bound, not a method.
5. **One run:** there is one re-test run. If it fails for technical reasons, it may be repeated with the same settings, and every attempt is logged.
   A finished run will not be repeated. The criteria, sample, model and prompt will not be changed after seeing its results. Any other
   analysis will be labelled exploratory.
6. **Reported for every r:** the number of compression errors and of matched errors, as well as the rates. Confidence intervals for
   e_comp (pairs resampled together) are descriptive and do not decide the verdict. Nothing is corrected for testing three values of r.

Command (on the GPU instance, after the benchmark is built):
`.venv/bin/python -m maraabsp.experiments.pilot --model main --data confirm --tag qwen7b_confirm`,
then `.venv/bin/python -m maraabsp.experiments.pilot_report --tag qwen7b_confirm`.
