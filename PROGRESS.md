# PROGRESS

> ## FINAL RESULTS: H1 SUPPORTED, H2 NOT SUPPORTED
> **H1** was supported in the pre-registered 300-case re-test. **H2** was not supported in the one-time final test (404 cases): P2's loss is lower
> than always escalating's, but P2 is not clearly better than P1 or relevance acquisition at 50% coverage. P2 uses more tokens
> than full context in both cost views. In view (b) only, ABSP alone uses fewer, but its loss is higher.
> See `results/phase5/qwen7b_p5/REPORT.md` (generated from the raw results).

## Status
| Phase | Status |
|---|---|
| 1 Setup | Done |
| 2 Benchmark | Done; labels are reproduced by f* in the tests |
| 3 Core components | Built and tested (28 tests pass). The extractor is weak (see below) |
| 4 Pilot | Run with the 1.5B model: untestable. **The 7B run has not happened yet: 7B pilot and pre-registered re-test done: the re-test is supported** |
| 5 Controller | Plan (`414c72a`), Amendments 1 (`a250252`) and 2 (`a9087db`), all pushed before fitting. Built and tested (50 tests). **7B models fitted and frozen (`c779106`). The one-time p5_test run is finished (session 8): H2 is not supported. It will not be repeated.** Agents (P3, B6) are out of scope |

Hardware: Apple M1 Pro, 16 GB unified memory, MPS, no NVIDIA GPU. Python 3.12 venv. 7B at fp16 does not fit, so it needs AWS.
The project is its own git repo at `~/Desktop/ma-ra-absp`, pushed to a **private** GitHub repo. Before making it public, review the AWS instance and security group IDs and the unpublished .tex files: they are in the git history. `~/Desktop/ABSP` was only read.

## Checked against the papers (Sections 3 and 4, and `~/Downloads/ABSP__JCDL.pdf`)
- **Original ABSP:** normalised score (Eq. 5), **DistilGPT2**, and 480-token chunks cut only at word boundaries. My
  first version used gpt2 and fixed chunks. Its run is kept in `results/superseded_gpt2/` and must not be reported.
  Column sum (notebook scoring, fixed chunks) is logged as a side result only.
- **Already matched:** e_UA, e_IR, e_UD, e_UE, e_comp. **Corrected:** e_comp_UA (the full-context decision must be
  correct), the separate loss costs and Proposition 1, one-way closure (z_i <= z_j), M without the base rule clause,
  and rho limited to [0, 1]. Pilot rows now also record r_w and r_tok. Selection uses omega + eta * rho.
- Tests cover the Section 4 worked example, Propositions 1 and 4(i) (closure), and ABSP as a special case.
- Section 4.4's overrun rule is used: the budget is raised to the length of cl(M), the instance is flagged, and the rate and size are reported.
- **Not built yet (Phase 5):** verification, acquisition features, and Algorithm 1.

## Findings
1. **Pilot (1.5B):** see the box at the top. Temperature 3.202, fit on 136 calibration instances.
2. **ABSP drops critical spans.** Share of gold-critical spans keeping under half their words: 84% at r=0.2,
   73% at 0.4, 34% at 0.6. This says nothing yet about decisions.
3. **Oracle recovery is confounded.** Under argmax (secondary), oracle recovery beats full context (0.66 vs 0.34 at
   r=0.2). The span is chosen using the gold label, so it may point to the answer. The placebo doesn't control for that.
4. **The lexical extractor only works on its own phrasings.** Constraint recall was 1.00 on the phrasings its cues came
   from and **0.016 (1.6%) on the original test phrasings** (`results/extractor/extractor_v1_lexical.md`, git 98f7c77). On the fresh
   test2 set it was 0.023.
5. **Semantic extractor (prototype embeddings), one run on test2:** constraint recall 0.982, precision 0.703; edge recall
   0.425, precision 0.674. Prerequisite recall is 0 and exception recall is 0.419, so category labels are unreliable.
6. **Size of M (semantic extractor, rho_min = 0.4).** "Critical recall" = share of gold-critical spans with a constraint
   category that are in M. Raising rho_min reduces overruns but drops critical spans:

   | Set | rho_min | critical recall | overrun rate r=0.2 | r=0.4 | r=0.6 |
   |---|---|---|---|---|---|
   | dev2 | 0.3 | 0.688 | 0.510 | 0.180 | 0 |
   | dev2 | **0.4** | 0.534 | 0.350 | 0.060 | 0 |
   | test2 | **0.4** | 0.681 | 0.357 | 0.047 | 0 |

   When the budget overran on test2, the raised budget averaged 1.58 x B_0 at r=0.2 and 1.09 x at r=0.4.
7. **Greedy vs exact ILP** (semantic, test2 short instances, where cl(M) fits): the mean gap is 0 at r=0.2
   (18% feasible), 0.011 at r=0.4 (87%) and 0.009 at r=0.6 (100%).

No zero-shot LLM extractor was built or run. One LLM call per clause would probably process more tokens than reading the
full policy (about 450 tokens per prompt). This is a judgement, not a measurement.

**Update: 1.5B pilot v2** (`results/pilot/qwen1.5b_v2/`, git `5bdcfdc`), raw argmax, length-matched placebo: B0 accuracy is 0.34
against a 0.50 majority rate, so H1 is **still untestable** under both sets of criteria. The 0.9 threshold explains the
escalations, not the model's low accuracy. At r=0.2 / 0.4 / 0.6, e_comp is 0.14 / 0.10 / 0.12; the oracle fixes 0.71 / 0.60 / 0.33 of
those errors and the placebo fixes 0. These don't count as support, because the full-context check fails.
Recovered spans were **already** restored in their source positions in the first pilot (now tested), so position does not explain
finding 3. The gold label still chooses which span to restore, and the placebo does not control for that.

**Update: second placebo** (requested by the author; `results/pilot/qwen1.5b_v3/`, git `3980c8a`). `placebo_constraint` restores non-critical
constraint clauses in their source positions: clauses whose removal alone does not change the label. They may be in the strict minimal
set, which often contains nearly every clause when y = A. There can be too few of them, so the comparison with the oracle uses only
errors where both restore the same number of spans. Beating this placebo was added to the current H1 criteria **before any 7B result**;
with no matched errors, the check is not met. v1 is unchanged.
1.5B, argmax: at r=0.2, it fixes 0.43 of 7 matched errors (oracle 0.71); at 0.4, 0 of 5 (oracle 0.60); at 0.6, 0 of 6 (oracle 0.33).
So at r=0.2, some recovery comes from restoring any policy clause. Very few errors, and H1 is still **untestable** (B0 0.34).
**Oracle results are a diagnostic upper bound, not a method** (the author's decision); the reports now say so.

## 7B pilot (`results/pilot/qwen7b/`, git `f884bfb`, CUDA, n = 50)
Current criteria (raw argmax), `absp_normalized`. The last two columns use only errors where the constraint placebo and the oracle restore
the same number of spans.

| r | e_comp | Errors | Oracle fixes | Placebo fixes | Matched errors | Constraint placebo fixes (matched) | Oracle fixes (same errors) |
|---|---|---|---|---|---|---|---|
| 0.2 | 0.40 | 20 | 0.750 | 0.050 | 20 | 0.250 | 0.750 |
| 0.4 | 0.32 | 16 | 0.688 | 0 | 14 | 0.286 | 0.714 |
| 0.6 | 0.32 | 16 | 0.625 | 0.062 | 14 | 0.143 | 0.714 |

- **Random compression causes more errors than ABSP** (e_comp 0.66 / 0.56 / 0.38). This is not evidence that ABSP is worse
  than random. Random compression was not part of the H1 criteria.
- **The column-sum side result** has e_comp 0.58 / 0.44 / 0.24.
- **The full-context model gets none of the 9 insufficient-information (I) cases right** by argmax (7 A, 2 D). Its full-context unsafe approval rate is 0.20.
- **Cost-sensitive rule:** it escalates 58% of full-context cases, and B0 accuracy is 0.50. e_comp is 0.24 / 0.20 / 0.22. At every r, the numbers meet
  the v1 error and recovery checks, but v1 is UNTESTABLE because it fails the full-context check.
- Temperature is 3.924 (calibration NLL 1.372 before fitting, 0.769 after).
- The oracle is a diagnostic upper bound: gold labels choose its spans. It shows that the omitted clauses matter, not that a system could find them.
- Error counts are 20 / 16 / 16, more than the 5 to 7 with 1.5B, but still small. Cases overlap across r, so these are not independent.

**Pre-registration:** `PREREGISTRATION.md` (`34bd80c`) was committed and pushed at 03:30 UTC, before these detailed results were opened.
The job log had already shown the two verdicts and the temperature at 03:24, as the plan states.

## Re-test (pre-registered: `PREREGISTRATION.md`, `34bd80c`; results in `results/pilot/qwen7b_confirm/`)
One run, git `4eddc4f` (plan, configs and src identical to `34bd80c`), using the 300 planned cases in order, and the same model version and
temperature as the pilot. **Verdict: SUPPORTED** (`h1_criteria`, raw argmax). **v1 (cost-sensitive): SUPPORTED.**

| r | e_comp | Errors | Oracle fixes | Placebo fixes | Matched errors | Constraint placebo fixes (matched) | Oracle fixes (same errors) |
|---|---|---|---|---|---|---|---|
| 0.2 | 0.433 | 130 | 0.638 | 0.162 | 129 | 0.287 | 0.643 |
| 0.4 | 0.323 | 97 | 0.649 | 0.144 | 95 | 0.274 | 0.663 |
| 0.6 | 0.277 | 83 | 0.614 | 0.084 | 78 | 0.256 | 0.641 |

- v1, cost-sensitive: e_comp is 0.317 / 0.270 / 0.227, the oracle fixes 0.747 / 0.667 / 0.662 and the placebo fixes 0.095 / 0.074 / 0.029.
- **Exploratory** paired bootstrap differences (95% CI), r = 0.2 / 0.4 / 0.6. Oracle minus constraint placebo: +0.357 [0.261, 0.452],
  +0.389 [0.253, 0.522], +0.385 [0.237, 0.524]. ABSP minus random e_comp: -0.117 [-0.171, -0.063], -0.093 [-0.151, -0.036],
  -0.023 [-0.081, 0.034]. At r = 0.6, that interval includes 0.

**Limits and problems**
1. **No token saving in this setup.** Mean tokens for ABSP, counting the DistilGPT2 proxy: 548 / 613 / 680, against 492 for the full policy. The
   decision model alone reads fewer (231 / 295 / 363, prompt included). A proxy token is cheaper than a 7B token, but Section 3 counts
   every processed token. Policies are short (median about 240 words in the main set), so this may change with longer ones. Not tested.
2. **Always escalating has an expected loss of 0.780.** The cost-sensitive rule's loss is 1.143 with the full policy and 0.983 / 1.053 / 1.250 with ABSP.
   Argmax loses more (2.517, and 2.210 / 2.597 / 3.213). Random compression with the cost-sensitive rule has 0.773 / 0.780 / 0.880, but
   mostly because it escalates 97.7% / 88.0% / 77.3% of cases. Phase 5 must include an always-escalate baseline, and report coverage next to loss.
3. **Full-context argmax is weak on I cases:** 5 of 66 are right, and 54 are approved. Its unsafe approval rate is 0.237. With
   the cost-sensitive rule, 22 of 66 I cases are approved (unsafe approval rate 0.073).
4. The oracle is a diagnostic upper bound. A placebo fixes 8 to 29% of errors, so some recovery does not depend on the critical clause.
5. New instances, but the **same four families and phrasings** as the pilot. This is not evidence for new families or wording.
6. Verdicts are not corrected for three values of r. The same cases are used at each r. The 7B pilot verdicts and temperature were known when the plan was written.

**Figure:** `docs/paper/figures/fig_h1_retest.{pdf,png}`, from `h1_retest.csv` (built from raw results by `h1_figure_data.py`, committed in
`71dccbe` before any re-test results were on the Mac). All panel (b) bars use the same matched errors (129 / 95 / 78). The 95% CIs use 10,000
bootstrap resamples shared by all bars, with pairs kept together. `h1_retest_differences.csv` has the exploratory differences. The author's
updated `make_h1_figure.py` was not found, so the requested changes were made in the repo copy. `h1_preview.csv` is pilot data and is not used.

## Paused (author's decision, 2 December 2026)
Exploratory studies X1 to X4 (long policies, Mistral-7B, new families, soft-link shortlist) are **paused**. Their data generators are committed, but their
plans are not written. No model has run on their data. If they resume, they must say that X3 and X4 share families with Phase 6.

## Phase 6: Decide-Challenge (H3)
Plan: `PHASE6_PLAN.md`, pushed before any language model ran on Phase 6 data (`a7c40f0`). The method code and its stand-in tests had already been written; the plan says so.
Session 1 fitted the temperatures: **15.06 (full context) and 42.81 (B6)**. At these values, all 60 calibration cases are escalated with both methods.
B6's notes reached their cap in 262 of 280 cases. Note 1 in the plan records this, what to expect from the test, and an exploratory argmax analysis. All of this was added **before the
test, with no change to the method or to H3**. The author had approved the test in advance and ruled out changing criteria, so it runs as planned.

## Phase 5: findings before any Phase 5 results
1. **Benchmark flaw (my mistake).** In the old generator, each family got only one or two base case types, so family and case type are
   confounded. The calibration family got only D (plus A counterfactuals), so **the old temperature was fitted with no I cases**. Argmax
   decisions do not depend on temperature, so the registered argmax verdict is unaffected. The cost-sensitive results depend on it, including v1 verdicts, losses,
   coverage and the comparison with always escalating. The registered data and results are unchanged; Phase 5 uses new balanced data.
2. **Verification never fails, and the dependency-link feature is almost always 0** (corrected: I first said "always"). E_0 and every retrieval are closed
   under the predicted edges, and exceptions are linked both ways. Thresholds link to their boundary clause in one direction only, so 2 of 75,496 candidate
   actions at t = 1 were hard-linked (0 of 11,989 at t = 0). See the correction in `PHASE5_PLAN.md`. On p5_train and p5_dev (541 instances, frozen extractor, no decision model), verification failed in 0 starting states
   and after 0 of 11,989 single actions over the three r values; 0 retrievals were linked to E_t. So verification cannot cause escalation,
   and the link feature cannot point to a dropped exception, as the Section 4 example describes. The method was first built as planned. **Amendment 1** then added a soft link (highest embedding similarity to a retained
   span) and removed verification from the controller. The check is now only a diagnostic, and its vacuity will be reported as a finding. On the 12-instance debug
   train and dev rollouts, the soft link varies (0.035 to 0.910, 886 retrievals), and no hard links appeared in those rows. Section 4 needs to be updated to match.
3. **Little to recover at the primary r = 0.4.** In those 541 instances, P1 omits 146 / 65 / 14 gold-critical spans at r = 0.2 / 0.4 / 0.6, and one retrieval can
   reach 144 / 63 / 14 of them. This was a diagnostic using gold labels, and is not a controller input. H2 may have little power at r = 0.4,
   so **Amendment 1 made r = 0.2 primary**, based on these counts and not on decision results. Overrun rates there: 0.475 / 0.185 / 0.018.
4. **P1 and P2 are unlikely to use fewer tokens than full context in view (b).** They use about 384 encoder tokens and 290 DistilGPT2 tokens per
   request, plus at least one decision prompt. With that encoder cost, their decision calls would need to average under roughly 110 tokens to beat
   a full prompt of about 490, and the instructions and request alone are probably longer. Caching the span embeddings too (view (c)) might change
   this, but (c) is supplementary and cannot support a claim.
5. **The 1.5B debugging run is not evidence.** It used 12 instances per split. A crash with LightGBM and PyTorch in one process was
   fixed by making predictions from the saved trees, which match LightGBM's predictions in a test.

`docs/paper/05_results.tex` is a new draft with the H1 text, figure, caption and limits. No existing draft was found, and it has not been compiled (no LaTeX here).

## Phase 5: fitting (`results/phase5/qwen7b_p5/frozen/`, code `a9087db`, models frozen in `c779106`)
- **Temperature 6.279**, fitted on the balanced p5_cal (94 A / 136 D / 36 I). NLL is 2.363 at T = 1 and 0.857 after fitting. The old value, 3.924, came from a set with no I cases.
- **LightGBM was selected:** dev MSE 0.0388, against 0.0426 for ridge. Always predicting 0 scores 0.0426 and always predicting the training mean scores 0.0427,
  so the improvement over both is small, and ridge is barely better. Training targets: 95.8% zero, 2.5% positive and 1.8% negative.
- The diagnostic verification check failed in 0 of 44,126 checks. The hard link and the unresolved count were 0 in all 22,063 rows.

**Development diagnostics (not evidence), computed after the models were frozen. Nothing was changed because of them.**
- **P2 rarely acquires.** At t = 0 on p5_dev, it acquires in 10 / 7 / 4 of 137 states at r = 0.2 / 0.4 / 0.6 (7.3% / 5.1% / 2.9%). The median best utility is below 0
  (-0.118 at r = 0.2) after the token cost. The mean realised loss reduction over those states is 0.100 / 0.143 / 0.750, from very few cases.
  With so few acquisitions, P2 and P1 will often be identical, so **H2 conditions 2 and 3 will be hard to meet**.
- **Full context never approves on p5_cal.** With the new temperature, the highest p(A) is 0.899, just under the 0.9 that approval needs (Proposition 1). Coverage is
  30.5% (50.4% with the old temperature), all denials. The loss is 0.605, against 0.865 for always escalate. The temperature was fitted on these same cases.
- lambda = 5e-4 and the temperature procedure were fixed before these numbers were seen. Changing either now, to make P2 acquire more, would be a choice made
  after seeing development results. The planned sensitivity checks already cover lambda = 0, 1e-4 and 1e-3, but cannot change the H2 verdict.

**Section 4 check (author's file `216d6c4c`, committed unchanged in `1b26c17`):** the Section 4.7 feature list now matches the code. Reported to the author:
1. Dependencies of retained spans are **always** retained. The rare hard link comes from an omitted span that depends on a retained one.
2. The text says verification was removed before "any evaluation" of the controller, but a 12-instance 1.5B debugging evaluation had already run with it. It was removed before any **7B** Phase 5 run.
3. The text says the results section will evaluate whether the soft link helps, but no planned ablation tests it separately.

**`docs/paper` edits are never reset:** on 2026-12-01, a search found no stash, reset, checkout, restore or similar command in the project scripts or the assistant's
shell helpers, and no Git hooks, stashes or extra worktrees. Apart from commits, the reflog has no entries. This cannot rule out other programs, such as an editor or sync tool.

## Extractor audit trail
- `dev` phrasings: source of the lexical cues. `test` phrasings: seen and unedited; no longer generated (reproduce at 98f7c77).
- `dev2` phrasings (with their own distractors): used for development, on train and dev families only.
- The extractors and rho_min were frozen in `b98d70e`. `test2` phrasings and distractors were written **after** that, and
  evaluated **once** (`0026491`). Nothing has been tuned on them since. Don't tune on them.
- **rho_min:** my rule was fixed before the dev2 results: the largest value with at least 0.80 recall on critical spans. It chose 0.2
  for both extractors (for the lexical one, only as the fallback). Because the author asked for rho_min to be **raised**, I limited
  the choice to values above 0.3 **after seeing dev2**. That gave 0.4 by the fallback; neither extractor reaches 0.80 there on dev2.
- **Limitation:** one author (Claude) wrote the benchmark, every phrase set and the extractors. This reduces
  circularity but doesn't remove it. The train, dev and calibration families still use `dev` phrasings, so
  Phase 5 training would see a better lexical extractor than the test data does. Fix this before Phase 5.

## Decisions needing review
1. **Settled by the author: use the stricter minimal set** (now `gold_minimal`). The wording in Section 3.3 is kept as
   `gold_minimal_literal` for comparison. The update was applied after the `qwen1.5b` pilot, where it is called `gold_certifying`.
2. **Settled by the author: add the link from the modified clause to its exception.** The links now go both ways, in the gold edges and in
   both extractors (a mechanical change made after test2 had been seen; nothing was tuned and rho_min stayed at 0.4).
   For the semantic extractor, the overrun rate at r=0.2 / 0.4 / 0.6 changed on test2 from 0.357 / 0.047 / 0 to 0.377 / 0.053 / 0, and on
   dev2 from 0.350 / 0.060 / 0 to 0.397 / 0.100 / 0. Edge recall on test2 went from 0.425 to 0.379 (the gold edges changed too).
   See `results/extractor/{dev2,test2}_v2.md`; the files without `_v2` use the old edges.
3. **Settled by the author: keep Section 4.4's rule.** The budget grows, and the overrun is logged, reported and charged in actual tokens.
   Only the selection code exists so far; Phase 5 must charge the actual tokens.
4. **rho_min = 0.4** lowers critical recall (finding 6). `eta = 1.0` is a default and has not been tuned.
5. **H1 criteria changed at the author's request:** the full-context check and error counts now use raw argmax. This was changed
   **after** the 1.5B results were seen (argmax B0 was already known to be 0.34) and **before** any 7B run. The original criteria
   (`h1_criteria_v1`) are always reported too. The thresholds are unchanged, and are my choices, as is the 50% threshold for an "omitted" span.
6. The base rule clause has its own category, `rule`, which isn't in the paper's taxonomy.

## Reproduce and find results
Commands are in README.md. Result files:
| File | Contents |
|---|---|
| `results/pilot_report.md` | 1.5B pilot: interpretation and generated tables |
| `results/pilot/qwen1.5b/` | `raw.jsonl` (1,850 decision rows), `calibration.jsonl`, `meta.json` (config, seed, git `0c7bf7b`), `tables.md`, `summary.json` |
| `results/extractor/{dev2,test2}.{md,json}`, `frozen.json` | Extractor metrics, overrun rates, greedy vs ILP; frozen rho_min |
| `results/extractor/extractor_v1_lexical.{md,json}` | First lexical evaluation (the 1.6% result); it used the older edge direction and M definition |
| `results/superseded_gpt2/` | Invalid gpt2 run, kept for the record |

`dev2.md` says "uncommitted changes" because it was generated just before the freeze commit. The pilot and test2 runs used clean commits.
The pilot's decision-model cache was partly filled by the gpt2 run, so some latencies in `raw.jsonl` come from that run.
Commit `da02ba7` had a failing ILP test; it was fixed in `98f7c77`.

## AWS
- Instance: **`i-04cffd5de92e867bc`** (`AISI-gpu-training`), g5.xlarge, Deep Learning PyTorch 2.13 AMI (Ubuntu 26.04), 200 GB gp3,
  stops (doesn't terminate) on shutdown. Profile `AISI`, us-east-1. The author approved the 7B pilot on 2026-11-30.
- SSH: The author's IP was not in security group `sg-0c62ef291d7800ca7`. The author approved a temporary rule for that IP (/32, port 22).
  It is removed once the instance is confirmed stopped. The five existing rules are not changed.
- Nothing has been written to S3. Pilot results fit in git; never use the AISI bucket.
- `results/logs/aws_sessions.log` has one line per session that ends normally or with an error.
  Costs are compute-only estimates at an assumed $1.006/hour, not from a bill.
- Command: `MAX_MIN=90 caffeinate -i scripts/aws_session.sh i-04cffd5de92e867bc --go qwen7b` (profile `AISI`)

| Session | Start (UTC) | Stop (UTC) | Result | Final state | Estimated cost |
|---|---|---|---|---|---|
| 1 | never started (attempt 2026-11-30 15:46:43) | n/a (checked stopped 15:46:52) | InsufficientInstanceCapacity; SSH rule `sgr-0a554f795c602be77` added, then removed | stopped | $0.00 |
| 2 | 2026-11-30 15:58:10 (attempts at 15:48 and 15:53 had no capacity; the third worked) | 2026-11-30 16:06:21 | **Failed in setup: 10 GB free, 40 GB needed.** Nothing was installed and no model was downloaded or run; git `945be52` was copied and cloned in the home folder. SSH rule `sgr-0bb5ec9ddb386dff0` added, then removed (checked; the 5 original rules remain) | stopped (checked) | $0.14 |
| 3 (`STORAGE=nvme`) | 2026-12-01 00:44:26 | 2026-12-01 01:00:47 | **Failed in setup: the DistilGPT2 download returned 404.** NVMe disk found (216 GB free), CUDA PyTorch 2.15.0+cu132 installed on Python 3.14, 7B model downloaded; **no model was run**. git `7d64014`. SSH rule `sgr-0d106efad48ed494e` added, then removed (checked; the 5 original rules remain) | stopped (checked) | $0.27 |
| 4 (`STORAGE=nvme`) | 2026-12-01 01:15:27 | 2026-12-01 01:24:36 (AWS's record) | **Failed: the smoke test was killed while loading the 7B model**, so there are no results. Setup and 27 tests passed. git `07b6dd1`. SSH rule `sgr-04e840032a087c2ef` removed at 02:52 (checked; the 5 original rules remain) | stopped (confirmed at 02:52) | $0.15 |
| 5 (`STORAGE=nvme`, runs without the Mac) | 2026-12-01 03:05:28 | confirmed at 03:32:27 (AWS gave no stop time; already stopping at 03:29) | **OK:** the 7B pilot finished at 03:17, git `f884bfb`. Results were copied before shutdown. The first SSH rule, and every rule added as the Mac's IP changed (approved, single addresses only), were removed (checked; the 5 original rules remain) | stopped (checked) | at most $0.45 |
| 6 (`STORAGE=nvme`, `DATA=confirm`, runs without the Mac) | 2026-12-01 05:47:54 (no capacity at 05:42; the second try worked) | confirmed at 06:26:49 (already stopping at 06:23) | **OK:** pre-registered 300-case re-test, tag `qwen7b_confirm`, git `4eddc4f`; the model run finished at 06:20. Results were copied before shutdown. Every temporary SSH rule was removed (checked; the 5 original rules remain) | stopped (checked) | at most $0.65 |
| 7 (`STORAGE=nvme`, `DATA=p5_rollouts`, `JOB_MAX=100m MAX_MIN=120`) | 2026-12-01 13:40:02 | confirmed at 14:42:14 (already stopping at 14:39) | **OK: Phase 5 training rollouts** (7B on p5_train, p5_dev and p5_cal; not p5_test), tag `qwen7b_p5`, git `a250252`. Results were copied before shutdown and checked for completeness without looking at outcomes. The temporary SSH rule was removed (checked; the 5 original rules remain) | stopped (checked) | at most $1.04 |
| 8 (`STORAGE=nvme`, `DATA=p5_test`, `JOB_MAX=70m MAX_MIN=90`) | 2026-12-01 15:32:18 (four attempts from 15:11 to 15:27 had no capacity; the fifth worked) | confirmed at 16:04:34 (already stopping at 15:59) | **OK: one-time Phase 5 final test**, tag `qwen7b_p5`, git `abf5654` (matches the freeze, `c779106`); finished at 15:57. The raw results were committed before they were read (`4da91d0`). The temporary SSH rule was removed (checked; the 5 original rules remain) | stopped (checked) | at most $0.54 |
| 9 (Phase 6, session 1 of at most 3; `DATA=p6_prep`, `JOB_MAX=60m MAX_MIN=90`) | 2026-12-01 18:31:12 (the first two attempts had no capacity) | confirmed at 19:38:49 | **OK:** p6_cal calibration and the technical p6_dev check, tag `qwen7b_p6`, git `c7da7b9`. Temporary SSH rule removed (checked; the 5 original rules remain) | stopped (checked) | at most $1.13 |
| 10 (Phase 6, session 2 of at most 3; `DATA=p6_test`, `JOB_MAX=220m MAX_MIN=240`) | 2026-12-01 19:41:43 | about 22:22 (the job finished at 22:11:25 and the instance shut itself down at 22:21:26, from its own log); the AWS sign-in had expired at about 22:05, so the stop was confirmed at 00:33 | **OK: one-time H3 test**, git `103b9d3`. The results were copied from the main disk on 2 December, 00:40 to 00:50 UTC (approved; about $0.17, ran no model). The SSH rules were removed (checked) | stopped (checked) | about $2.69 |
| 11 (H3b, session 1 of 2; `DATA=p6b_prep`, `JOB_MAX=75m MAX_MIN=95`) | 2026-12-02 04:50:20 | 2026-12-02 05:19:31 (checked) | **OK: H3b prep** (author's go on 2 December). B6 note limit **512** tokens by the plan's rule (dev truncation 6.7% at 512; 25% at 384). Dev check: 12 cases, 12.2 s per case, 1/12 notes at the limit, no unparsed or invalid challenger outputs, peak GPU 15.4 GB. SSH rule removed (checked) | stopped (checked) | about $0.49 |
| 12 (H3b, session 2 of 2; `DATA=p6b_test`, `JOB_MAX=150m MAX_MIN=170`) | 2026-12-02 05:49:43 | 2026-12-02 07:38:16 (checked) | **OK: one-time H3b test** (author's go on 2 December), git `880ace8`, note limit 512. 405 cases x 7 methods = 2,835 rows; the job ran 05:53:20 to 07:32:07. SSH rule removed (checked) | stopped (checked) | about $1.82 |
| 13 (feasibility check, `DATA=feas_cert`, `JOB_MAX=60m MAX_MIN=80`; author's go on 6 December) | 2026-12-06 12:11:08 | 2026-12-06 12:34:03 (checked) | **OK: Certify-to-Approve go/no-go check** (`plans/FEASIBILITY_CERT.md`). Result: **NO-GO**. One capacity retry. SSH rule removed (checked) | stopped (checked) | about $0.38 |
| 14 (feasibility check 2, `DATA=feas_re`, `JOB_MAX=180m MAX_MIN=200`; author's go on 6 December) | 2026-12-06 12:50:04 | 2026-12-06 13:32:06 (checked) | **OK: agents read, a program decides** (`plans/FEASIBILITY_READ_EXECUTE.md`), git `8ab55e7`. One capacity retry | stopped (checked) | about $0.70 |
| 15 (checks 3 and 4, `DATA=feas_34`) | 2026-12-06 13:32:53 (first start attempt) | 2026-12-06 13:53 (checked) | **FAILED before the job: my error.** g5 and then g6 had no capacity, so the stopped instance was switched to g6e.xlarge (the author allowed other types), which started at 13:48. The launcher then hit a bash syntax error because I had edited `aws_session.sh` while it was running; its trap stopped the instance. No SSH rule had been added. From now on, scripts are not edited while a session runs | stopped (checked) | logged $0.26 at the g5 rate (about 5 minutes on g6e) |
| 16 (checks 3 and 4, `DATA=feas_34`, g6e.xlarge) | 2026-12-06 13:55:29 | 2026-12-06 14:12:01 (checked) | Check 3 finished. **Check 4 crashed while loading QuALITY** (a JSON line split at a Unicode line separator; my loader bug). SSH rule removed (checked) | stopped (checked) | about $0.51 at the g6e rate |
| 17 (checks 4 and 5, `DATA=feas_45`, g6e.xlarge) | 2026-12-06 14:19:13 | 2026-12-06 15:05:49 (checked) | **OK: checks 4 and 5** finished (job 14:22 to 14:58 UTC; the job log shows the setup step was terminated and restarted three times before the run, cause under investigation). SSH rule removed (checked) | stopped (checked) | about $1.45 at the g6e rate |
| 18 (check 6, `DATA=feas_auc`, g6e.xlarge) | 2026-12-06 15:24:18 | 2026-12-06 16:00:15 (checked) | **OK: check 6** (two-round auction). SSH rule removed (checked) | stopped (checked) | about $1.12 at the g6e rate |
| 19 (MA-ABSP final study, `DATA=mabsp`, g6e.xlarge, `JOB_MAX=420m MAX_MIN=440`) | 2026-12-06 16:18:53 | 2026-12-06 19:46:53 (checked; job log: shut down 19:28:56) | **OK: final study complete** (job 16:22 to 19:18 UTC; 266 policy, 531 QuALITY, 266 + 150 Chain-of-Agents rows; only a harmless multiprocessing cleanup warning after the end). The Mac slept, so the collector could not copy the results; they were fetched from the main disk in session 20. SSH rule removed (checked) | stopped (checked) | about $5.90 (to the job-log shutdown; $6.45 to the check) |
| 20 (fetch backup of session 19, no model run) | 2026-12-06 21:21:28 | 2026-12-06 21:48:41 (checked) | **OK: results fetched** (one capacity retry). SSH rule removed (checked); only the five original SSH rules remain | stopped (checked) | about $0.84 |

**Session 5:** `scripts/remote_job.sh` runs as a systemd service on the instance. When it ends, it saves the results and logs to the main disk
(`~/ma-ra-absp-f884bfb-1796094473-results`), waits up to 10 minutes for them to be collected, then shuts the instance down. The service's
`ExecStopPost` and a separate timer (about 04:38 UTC) are backups; both were checked on the instance. The Mac's IP changed
during the run, so the temporary rule now blocks SSH (the instance passed AWS's health checks at 03:19). If the results are not
collected before it stops, they should still be on the main disk, and getting them needs another approved start.
`scripts/aws_collect.sh` never starts an instance; it confirms the stop, removes the rule and logs the session.

**Session 4:** the process was `Killed` (`results/logs/qwen7b_session4_failed.log`). The likely cause, not confirmed on the instance, is
running out of normal memory: the code loaded about 15 GB there before moving it to the GPU, and a g5.xlarge has 16 GB. The model now loads straight
onto the GPU (using `accelerate`), and the code raises an error if any part of it is elsewhere. On 20 instances with the 1.5B model on the Mac, the
log-probabilities are identical. **The Mac shares memory between CPU and GPU, so this does not prove the memory fix; only a GPU run can.**

The Mac went offline while waiting for the stop to be confirmed. AWS's record shows that the stop request had already worked. `aws_sessions.log`
shows 01:54:48 and $0.66 for this session; both are wrong, because they include time after the stop. `aws_session.sh` now keeps trying for
about 20 minutes until AWS confirms the stop, and uses AWS's recorded stop time when there is one. It was tested with stand-ins: success, a failed
run, an outage that ended, and an outage that did not (which ends with a warning). It is still not protected against the Mac shutting down
completely; the on-instance timer is the backup for that. Estimated total for sessions 1 to 4: $0.56, compute only.

**Session 3 fixes:** the old short name `distilgpt2` fails on a fresh Hugging Face download (reproduced on the Mac). It is now
`distilbert/distilgpt2`, the **same model version** (`2290a62`), so earlier results are unaffected. A rehearsal in a fresh clone then found
a second bug, a missing `data/` folder, before any more paid time (fixed in `86cf6a3`). With 1.5B standing in for 7B and DistilGPT2 downloaded
from scratch, `run_main.sh` then passed on the Mac: all 2,300 rows match `qwen1.5b_v3` exactly (log-probabilities, compression and restored
spans). At that point, loading the 7B model was still untested; it failed in session 4 (below).

**Blocked by disk space, not capacity,** so the g6 fallback does not apply. Nothing on the instance has been deleted, and no AISI files
may be. **Fix (it worked in session 3):** `STORAGE=nvme` puts the code, packages, caches and models on the instance's temporary
disk (AWS lists one 250 GB SSD for g5.xlarge). `scripts/find_nvme.sh` only accepts an instance-store disk that is already mounted, writable
and has at least 60 GB free. It never formats, mounts or deletes anything; if there is no such disk, the session fails and the instance is stopped.
The disk is wiped on stop, so a small copy of the results is also saved to the main disk after a finished run, and copying them to the
Mac is tried 3 times. If the safety timer fires first, anything only on that disk is lost.
The alternative is to enlarge the 200 GB EBS volume, which adds an ongoing charge and cannot be shrunk. **Ask the author before another start.**

**Checked on 2026-12-01 (nothing was started):** every package in `requirements.lock` has a Linux x86-64 wheel for Python 3.12, 3.13 and
3.14 (this does not cover the extra CUDA packages that torch needs on Linux). `aws_session.sh` was run in throwaway clones with stand-ins for
aws, ssh and scp, in 10 cases. In all 7 with a start attempt, it sent a stop and ended stopped (success on each disk, no NVMe disk, and
setup, run, copy and start errors). The other 3 were refused before any start. Both `find_nvme.sh` and most of the Linux setup have since run in session 3.

**Fallback (the author's decision):** if all 12 g5 attempts fail, the first option is to change this same stopped instance to g6.xlarge
(L4, 24 GB) in the same zone, **but only after asking the author**. It has not been changed.

## Open questions for the author
- Sections 3.3 and 4.3 were updated by the author on 2026-12-01 and now cover the differences flagged earlier.
- The .tex citation key is `absp2026` in this repo, without a name in it. The .bib file needs the same key.

## Paper numbers, tables and figures
`python -m maraabsp.experiments.paper_assets` builds `docs/paper/generated/`, the Phase 5 figures and `REPORT.md` from result files.
Use `--check` to confirm that the generated text files match. The paper uses macros for results. The example case is the first
re-test case that meets the fixed rule in `real_case()`.

## Next steps
See `MORNING_REPORT.md` for the results, open decisions and anything that could not be done.
| 21 (MA-ABSP study 2, sentence market, `DATA=mabsp2`, g6e.xlarge, `JOB_MAX=150m MAX_MIN=170`) | 2026-12-07 01:16:45 | 2026-12-07 02:50:59 (checked) | **OK: study 2 complete** (job 01:21 to 02:37 UTC; 1,318 QuALITY and 269 policy rows; only the harmless multiprocessing cleanup warning). One capacity retry. The Mac changed networks twice; the SSH rule followed it and was removed after the stop (checked); only the five original rules remain | stopped (checked) | about $2.92 |
| 22 (MA-ABSP study 3, adaptive second round, `DATA=mabsp3`, g6e.xlarge, `JOB_MAX=300m MAX_MIN=320`) | 2026-12-07 04:22:30 | 2026-12-07 07:53:09 (checked) | **OK: study 3 complete** (job 04:30 to 07:43 UTC; 1,667 + 856 QuALITY and 269 + 266 policy rows). Ten capacity retries before launch. The Mac changed networks once; the SSH rule followed it and was removed after the stop (checked); only the five original rules remain | stopped (checked) | about $6.53 |
| 23 (MA-ABSP study 4 technical check, `DATA=mabsp4dbg`, g6e.xlarge, `JOB_MAX=60m MAX_MIN=80`) | 2026-12-07 08:21:04 | 2026-12-07 08:41:15 (checked) | **OK: technical check passed** (`plans/MA_ABSP_STUDY4.md`, section 6): concatenated QuALITY train articles, 14B decider in bf16; finite log-probabilities, every method within budget, decider inputs up to about 10,600 tokens, about 29 s per 64,000-word item, Chain of Agents about 3 minutes. Not analysed. A first attempt was refused before starting (timer not 20 minutes over the job limit); nothing ran. SSH rule removed after the stop (checked); only the five original rules remain | stopped (checked) | about $0.63 |
| 24 (MA-ABSP study 4, documents too long for the decider, `DATA=mabsp4`, g6e.xlarge, `JOB_MAX=420m MAX_MIN=440`) | 2026-12-07 08:43:04 | 2026-12-07 13:36:19 (checked; the job log shows shutdown at 11:00:38) | **Stopped early at question 166 of 229:** one novel holds a 12,913-word unpunctuated "sentence", so the bidder prompt was over its limit (no silent truncation). 165 rows committed unread (`results/mabsp_study4_crashed/`). The collector hung on an SSH call when the Mac changed networks and the sign-in expired, so the rows were fetched from the main disk in a second short session (13:36 to 13:46, about $0.30). Fix: plan amendment 1 (split sentences over 400 words; affects that novel only). SSH rules removed after both stops (checked); only the five original rules remain | stopped (checked) | about $4.30 for the run (08:43 to about 11:01) plus $0.30 for the fetch; the session log's $9.10 is measured to when it was checked |
| 25 (MA-ABSP study 4 resume after amendment 1, `DATA=mabsp4`, g6e.4xlarge, `JOB_MAX=300m MAX_MIN=320`) | 2026-12-07 14:22:48 | 2026-12-07 15:59:56 (checked) | **Main rows complete (229/229); Chain of Agents stopped at 20/30** (a worker prompt of 12,073 tokens over the 12,000 guard; amendment 2). Six capacity failures across g6e.xlarge, 2xlarge and 4xlarge before launch; the instance type was rotated while stopped and set back to g6e.xlarge afterwards. Rows committed unread; report run: H11, H12, H13 supported. SSH rule removed after the stop (checked); only the five original rules remain | stopped (checked) | about $4.90 (1.6 h at about $3.00/h for g6e.4xlarge; the session log's $3.01 assumes the g6e.xlarge rate) |
| 26 (MA-ABSP study 4, remaining Chain of Agents items under amendment 2, `DATA=mabsp4`, `JOB_MAX=60m MAX_MIN=80`) | 2026-12-07 16:02:58 | 2026-12-07 17:09:51 | **Not started: no capacity.** Twelve start attempts over an hour, rotating g6e.xlarge, 2xlarge and 4xlarge, all refused (InsufficientInstanceCapacity). The instance never ran; type set back to g6e.xlarge. Only the five original SSH rules remain (checked) | stopped (never started) | $0 (the session log's $2.07 counts the waiting time) |
| 27 (MA-ABSP study 4, remaining Chain of Agents items under amendment 2, `DATA=mabsp4`, g6e.2xlarge, `JOB_MAX=60m MAX_MIN=80`) | 2026-12-08 04:01:52 | 2026-12-08 04:43:56 (checked) | **OK: Chain of Agents subset complete (30/30)** (items 21 to 30 ran 04:07 to 04:36 UTC; only the harmless multiprocessing cleanup warning). Six capacity failures before launch (the first wrapper run also stopped once because the session log changed the working tree; nothing started), rotating g6e.xlarge, 2xlarge and 4xlarge; the instance type was set back to g6e.xlarge after the stop (checked). The first 20 rows are unchanged (checked); the new rows were committed unread, then the report and paper were regenerated. SSH rule removed after the stop (checked); only the five original rules remain | stopped (checked) | about $1.57 at the g6e.2xlarge rate, the refused starts cost nothing (the session log counts their waiting time) |
| 28 (study 5 technical check, `DATA=mabsp5dbg`, g6e.2xlarge, `JOB_MAX=90m MAX_MIN=110`) | 2026-12-08 08:46:58 | 2026-12-08 09:01:05 (checked) | **Failed in setup** (about 4 minutes of job time): `tokenizers` 0.20.3 in the LongLLMLingua environment has no package for the instance's Python 3.14 and did not build. Fixed by pinning 0.20.4 (`128f8eb`). Nothing ran on any data. One capacity failure before launch. SSH rule removed after the stop (checked); only the five original rules remain; type set back to g6e.xlarge | stopped (checked) | about $0.53 to the checked stop |
| 29 (study 5 technical check, retry, `DATA=mabsp5dbg`, g6e.4xlarge, `JOB_MAX=90m MAX_MIN=110`) | 2026-12-08 09:06:42 | 2026-12-08 09:30:45 (checked) | **OK: technical check passed** (job 09:10 to 09:23 UTC; findings in `plans/MA_ABSP_STUDY5.md`, section 9). Rows in `results/mabsp_study5_debug/` (QuALITY train, not analysed); the collector looked for a folder named after the session tag, so they were copied by hand from the fetched backup. Two capacity failures before launch. SSH rule removed after the stop (checked); only the five original rules remain; type set back to g6e.xlarge | stopped (checked) | about $1.20 at the g6e.4xlarge rate |
| 30 (study 5 Part A, `DATA=mabsp5a`, g6e.4xlarge, `JOB_MAX=840m MAX_MIN=860`) | 2026-12-08 09:36:43 | 2026-12-08 10:13:03 (checked) | **Not launched:** the Mac lost its network right after the start (SSH "Network is unreachable"); the job was never sent. The session script kept retrying the stop until the network returned, then confirmed it. Two capacity failures before the start. SSH rule removed after the stop (checked); only the five original rules remain; type set back to g6e.xlarge | stopped (checked) | about $1.82 (36 minutes, mostly waiting for the network) |

## Session 31 (8 Dec, evening, UTC+7): post-hoc figures and folder clean-up (no AWS)
- Post-hoc, descriptive figures in `results/posthoc/` (gain over BM25 vs compression factor; study 4 accuracy vs compute).
- At the user's request the paper source (`docs/paper/`) was deleted: the user writes the report in Overleaf. Figures, generated
  numbers and tables moved to `assets/{figures,generated}` and the bibliography to `assets/references.bib`; `check_paper.py` and
  `build_paper.sh` removed; all paths updated; tests pass (106).
- New `scripts/sync_overleaf.sh` copies the figures, tables and bibliography the report needs to `../overleaf/`; the summary there
  is kept up to date after every step. Study 5 Part A still running.

## Session 32 (9 to 12 Dec, UTC+7): Part A fetched; author's decisions; amendment 1; Part A restart
- 9 Dec: the Part A session (8 Dec, g6e.4xlarge, about $43) hit its 14 h limit at 545/594; the Mac was asleep at pickup, so the
  rows were fetched from the stopped instance's disk (about $0.30) and committed unread (073747b).
- **Author's decisions (12 Dec):** write the amendment and run the 49 missing Part A questions; run Part C only if it can finish at
  least 2 days before the report deadline (17 Jan 2027), otherwise skip it and report Part A only; **hard cap $35 for the rest of
  study 5**; don't ask again, log decisions, report when done.
- **Claude's decisions under those rules:**
  - Part C qualifies on time: even at 10 h plus retries it finishes by about 14 Dec.
  - Cap enforcement: Part A restart `JOB_MAX=120m`, `MAX_MIN=140` (worst case about $7). Part C limits per instance type from the
    budget left minus $1 kept back for a fetch (`MAX_MIN` = min(680, budget/rate)); not restarted if a restart could exceed the cap.
  - Amendment 1 (`plans/MA_ABSP_STUDY5.md` section 11, tag `study5-amendment1`, a5fcc4d): a restart compresses only missing questions
    (hashes to `lll_resume.jsonl`, compared with the first session's), the 594-item note, Part C limits.
- 12 Dec: Part A restart launched (stage `mabsp5a`, tag `mabsp_study5`).
- 12 Dec 4:05 to 5:41 pm: Part A restart on g6e.xlarge, result ok, about $2.96 (compute estimate). 594/594 rows, ids unique;
  rows committed unread (edfc031), then the pre-registered report run and committed. Generated result (see
  `results/mabsp_study5/report/REPORT.md`): H14 and H16 supported, H15 not; M1 to M3 no reliable difference. Amendment 1 check:
  all 147 recompressed LongLLMLingua texts identical to the first session's.
- Budget left for Part C: $35 − $2.96 = $32.04; launched with `BUDGET=31` (one more dollar of margin because the session
  cost estimate is computed from the stop check time). g6e.xlarge limits: `MAX_MIN=680`, `JOB_MAX=660m`, worst case about $21.
  Part C launched 12 Dec 5:42 pm (stage `mabsp5c`).
- Overleaf summary section 11 filled from the report by script (no hand-typed numbers); report copied to `overleaf/tables/`.
- The collector's default 200 polls ran out about 3 h into Part C (the job was unaffected); restarted with `POLLS=3000`.
- 12 Dec 5:44 pm to 13 Dec 1:20 am: Part C on g6e.2xlarge (no g6e.xlarge capacity), result ok, about $17.01. Rows committed
  unread (d40176d), report rerun and committed. Instance stopped, type reset to g6e.xlarge, 5 SSH rules.
- **Study 5 spend under the $35 cap: $2.96 + $0.02 + $17.01 = about $20.0 (compute estimates).** Part B not run (unapproved).
- Overleaf summary section 11 updated with Part C by script; study 5 complete.

## Session 33 (13 Dec, UTC+7): exploratory follow-up after study 5
- Draft check of the author's Overleaf PDF against the results: `../overleaf/DRAFT_CHECK_13DEC.md`.
- **Author's decision (13 Dec):** the follow-up work is exploratory, not pre-registered; run the extra experiment; cap $10.
- **Design (Claude), written before any run:** `explore_rr.py`. On study 5's 594 DetectiveQA questions, with study 5's decider,
  prompts, budgets and stored chunk bids: `market_rr` (sentence market, cap 0.5, density = bid x reranker probability of the
  sentence's 100-word passage) and `rerank_all` (bge-reranker-v2-m3 over all passages, no dense pre-filter; a control separating
  the bids from reranking everything). Baselines are read from study 5's rows. Motivation (descriptive, from study 5's rows):
  market and dense_rerank answer different questions correctly (at 2000 words 65 vs 60 questions only one of them gets right),
  so the two signals may combine. **Designed after seeing study 5 on the same questions: any gain is optimistic and is reported
  as exploratory.**
- Run: stage `explore_rr`, tag `explore_rr`, g6e.xlarge or 2xlarge only (4xlarge's budget limit is too short), `BUDGET=10`,
  expected about 2.7 h, about $5 to $6.
- 13 Dec 11:02 am to 1:07 pm: `explore_rr` on g6e.xlarge, result ok, about $3.85; 594 rows committed, report generated
  (`results/explore_rr/REPORT.md`). Outcome: market_rr − dense_rerank −0.4 [−2.7, +1.7], parity, no gain. Descriptive extras added to
  the report: bids_only keeps more gold clues than dense_rerank (clue recall +3.6 [+1.2, +5.9]); the cap costs accuracy at 8000 words.
  Instance stopped, type reset, 5 SSH rules. Overleaf summary section 11b added.
- Decision (Claude): no further runs proposed; the remaining value is in the write-up.
- **Author's decisions (13 Dec, afternoon):** regenerate the overleaf figures and tables from scratch; add study 5 figures and
  tables, a study 5 cost comparison, a real DetectiveQA example and an all-studies table; run study 5 Part B (second model family,
  as registered; cap $25, as proposed) and a gold-evidence oracle (exploratory).
- **Oracle design (Claude, before running):** `explore_rr.py oracle`, same 594 questions, decider, prompts and budgets.
  `gold_clues` = the annotated clue paragraphs only (natural length, at most B); `gold_fill` = clues then the reranker's best
  passages (explore_rr scores) up to B, matched length; `gold_answer` = clues + answer paragraph, reported separately because it may
  state the answer. Cap $8. Then Part B (stage `mabsp5b`) in its own session, cap $25.
- 13 Dec, 1 to 2 pm: overleaf figures/ and tables/ emptied and rebuilt (`sync_overleaf.sh --regen`, which now always empties them
  first). New generated assets: study 5 in `paper_mabsp.py` (macros `\Sfive...`, `tab_mabsp_s5`, `tab_mabsp_s5c`, H14 to H16 and
  M1 to M3 in `tab_mabsp_tests`), `tab_overview` (all studies), H1 fix rates over all errors (`\HoneAll...`, recomputed from the raw
  rows; they match the draft's 63.8 / 64.9 / 61.4), and `paper_study5.py` (fig_s5_budgets, fig_s5_evidence, fig_s5_cost with
  tab_s5_cost, tab_explore_rr, and a real DetectiveQA example chosen by a fixed rule: 118-h6). All tables test-compiled with LaTeX.
  The cost figure shows dense + reranker reaching the market's accuracy at about a third of its compute (descriptive; several
  costs are estimates, stated in the table note).
- 13 Dec 1:37 pm: oracle session launched on g6e.xlarge (cap $8).
- 13 Dec 1:37 to 2:34 pm: oracle on g6e.xlarge, result ok, about $1.78; 594 rows committed (9c10b67), report generated. Outcome:
  gold clues alone 53.0% (below every retriever); gold clues + reranker fill 67.3%, +1.5 [+0.3, +2.8] over dense + reranker;
  clues + answer paragraph 72.9% (reported separately). Reading: on DetectiveQA the decision model, not evidence finding, is the
  main limit. Figure fig_s5_oracle, rows in tab_exploratory; overleaf summary section 11c.
- 13 Dec 2:40 pm: Part B launched (stage `mabsp5b`, cap $25). Spend today so far: $3.85 + $1.78 = $5.63.
- **Author's instruction (13 Dec, ~4 pm):** away from the laptop; plan and run extra AWS experiments without asking.
- **Claude's plan and cap:** one exploratory run, `explore_extra.py` (stage `explore_extra`, launched after Part B finishes because
  there is one instance and the stage scripts must not be edited during a session). (1) 0.5B agents (study 4's small bidder) on
  DetectiveQA: market05, bids_only05, market_rr05, which tests whether the cost gap to dense + reranker closes; (2) hybrid = the 3B
  market at half the budget + the reranker's best passages to the full budget, which tests complementarity. **Cap $12.** No other runs.
- 13 Dec 2:40 to 6:22 pm: Part B on g6e.4xlarge (xlarge and 2xlarge had no capacity), job finished; the Mac slept through the pickup
  window (collector gap 4:32 to 5:28 pm), so result=not_collected, about $11.14. Rows fetched with `aws_fetch_backup.sh` (about
  $0.30-0.60); the fetched copies of every existing study 5 file were byte-identical to the committed ones. 594 Part B rows committed
  unread (23655fc). Part B spend about $11.5 of its $25 cap.
- explore_extra stage added (no session running) and launched (cap $12).
- 13 Dec: the backup fetch for Part B ran 6:52 to 8:23 pm (about $2.84, longer than expected). explore_extra first launch (8:29 pm):
  the SSO token expired right after the instance started, so setup could not continue; the instance sat idle until the author signed
  in again and the cleanup stopped it at 10:31 pm (result=failed, about $3.76, no rows). Relaunched with the rest of the $12 cap ($8).
- 13 Dec 10:42 pm: explore_extra relaunched on g6e.xlarge (cap $8, safety timer 225 min). Part B report generated (registered
  analysis, unchanged code): **H17 supported**, market − BM25 +7.0 [+4.8, +9.3] with Mistral-Nemo + Phi-3.5; market − dense + reranker
  −1.1 [−3.6, +1.4]. Added to tab_mabsp_s5 (Part B block), tab_results (H17), macros \SfiveB...; overleaf section 11d.
- 13 Dec 10:38 pm to 14 Dec 1:59 am: explore_extra on g6e.xlarge, result ok, about $6.22; 594 rows committed before analysis. Outcome
  (exploratory): hybrid 67.5%, +3.5 [+1.5, +5.6] over the market, +1.7 [−0.2, +3.6] over dense + reranker (+3.7 [+0.8, +6.7] at 2,000
  words), equal to the gold-fill oracle (67.3%); 0.5B agents with reranker relevance 65.1% (−0.2 vs 3B, ties dense + reranker); 0.5B
  with BM25 relevance −3.8. Rows added to tab_exploratory; overleaf section 11e. Total explore_extra spend $9.98 of the $12 cap.
  All AWS work for now is done; instance stopped, SSH rules back to 5.
- **Author's approval (14 Dec):** confirmatory test of the hybrid on fresh data, run on AWS, hard cap $8. No DetectiveQA questions are
  left unused, so the held-out set is study 4's 229 InfiniteBench questions, where neither the hybrid nor the reranker has ever run.
  Plan `plans/HYBRID_CONFIRM.md` (H18: hybrid − dense + reranker > 0, pooled, one-sided cluster bootstrap, p < 0.05), tagged
  `hybrid-registered` before any row; code `confirm_hybrid.py` (stage `confirm_hybrid`), tests pass. Power stated in the plan: an
  effect as small as DetectiveQA's +1.7 would probably not be detected.
- 14 Dec 1:06 to 2:53 pm: H18 run on g6e.2xlarge (xlarge had no capacity for about 20 min; each failed start about $0.02), result ok,
  about $4.00; 229 rows committed unread, then the registered report: **H18 not supported**, hybrid − dense + reranker +0.7
  [−2.5, +3.8], p = 0.33. Hybrid 78.9%, dense + reranker 78.2%, study 4 market 78.2%; hybrid − plain dense +4.5 [+1.6, +7.4],
  − BM25 +7.3 [+3.4, +11.5]. Re-run market agrees with study 4 on 96.4% of decisions. H18 added to tab_results and macros
  (\HybridHeighteen...); overleaf 11f; 11e marked "not confirmed"; NEW_RUNS section 5. Instance stopped, SSH rules at 5.
- 22 Dec: README pushed (Part B, exploratory runs, H18). fig_s5_cost now includes the 0.5B-agent market with reranker relevance and
  the hybrid (exploratory points; compute 0.55x the 3B market, 1.8x dense + reranker). DRAFT_CHECK gained sections F (Part B, H18,
  exploratory runs, cost) and G (six strengthening points, scorecard 11 of 16, suggested final claim).
- 22 Dec: read-only audit (`../overleaf/AUDIT_22DEC.md`), then by the author's request:
  - **Post-hoc diagnostics** (`market_diagnostics.py`, CPU, no model; public data downloaded at the pinned revision and SHA-256 checked):
    LP optimality gap on the novels, mean 97.6% (InfiniteBench) and 99.2% (DetectiveQA); unselectable sentences 0.05% / 0.005% (0 gold
    clue sentences); Proposition 2's bound is non-vacuous in 12% / 55% of novels. Not pre-registered.
  - **Demo** `scripts/demo_market.py`: deterministic (saved bids and decisions; allocation recomputed and checked against the saved run)
    and an optional live small-model mode (not run). The saved bids are rounded to 6 decimals and 63% round to 0, so the example rule
    now also requires rounding safety. The paper's example moves from 118-h6 to 142-h3 (`paper_study5.pick_example`), and its
    recomputed selection matches the saved run at all budgets.
  - Scorecard macros `\ScoreSupported` (11), `\ScoreTotal` (16), `\ScoreAllRegistered` (19). README quick start for markers.
    DRAFT_CHECK section H supersedes items 30–32, 34 and 36. 118 tests pass.
- 22 Dec: lecturer package built with `NAMED=1 bash scripts/make_submission.sh` -> `../ma-ra-absp-lecturer-59f5916/` and `.zip`
  (445 files, 16 MB zip): no git history, AWS identifiers removed, identity and credential checks passed, AUTHORS.md with attribution.
  Verified inside the package: 118 tests pass; `benchmark.build` regenerates data byte-identically; `paper_assets --check` passes;
  the deterministic demo matches the saved run. Live demo mode assessed, not run: Qwen2.5-0.5B is cached (953 MB), Qwen2.5-1.5B would
  download about 3 GB; 16 GB RAM, MPS available; 142-h3 needs 170 bid prompts (about 102k tokens), so expect minutes, and under a
  minute with --max-chunks 40.
- 22 Dec: **post-hoc ABSP baseline on the novels** (author approved AWS, cap $8). The lecturer's guidance asks for the original
  method under identical conditions; studies 4 and 5 had no ABSP arm. `baseline_absp.py` (stage `baseline_absp`) runs the original
  ABSP (published scoring, DistilGPT2, unchanged) at 2,000 / 4,000 / 8,000 words on study 4's 229 InfiniteBench and study 5 Part A's
  594 DetectiveQA questions with the same 14B decider and prompt; other methods come from those rows. Not pre-registered: reported
  as a post-hoc baseline with descriptive CIs. Expected about 1.5 h, about $3 to $4. Local check: scoring a 66,847-word novel
  took 13 s on the laptop CPU. Tests pass.
- 22 Dec 7:00 to 8:13 pm: `baseline_absp` on g6e.xlarge (g6e xlarge/2xlarge/4xlarge had no capacity for 55 min; failed starts are
  free), result ok, about $2.39. Instance stopped, type g6e.xlarge, SSH rules at 5. 823 rows committed unread (b43b78b), then the
  report: market − ABSP +27.1 [+21.4, +33.0] on InfiniteBench and +18.4 [+14.9, +22.0] on DetectiveQA (post-hoc, descriptive);
  ABSP is about as accurate as middle truncation on InfiniteBench (+0.1) and below it on DetectiveQA; ABSP clue recall 1.4 / 3.5 /
  10.8% vs market 21.6 / 29.3 / 36.3%. New table `tab_absp_novels`, macros `\AbspNovel...`; DRAFT_CHECK item 49. Today's AWS spend:
  $2.39.
- 23 Dec: **forest plot** `fig_absp_comparison.py` -> `results/paper5/fig_absp_comparison.{pdf,png,json}` (vector, embedded fonts,
  6.8 x 2.9 in): MA-ABSP − original ABSP (post-hoc), − BM25 (H12, H14), − dense + reranker (H15; InfiniteBench descriptive) on both
  novel benchmarks. **Correction:** the InfiniteBench market − dense + reranker interval is [−3.6, +3.5], not the audit's
  [−3.5, +3.6] (that was the reverse difference); now a generated macro `\SfourMarketMinusRerank` so --check covers it. Notes
  corrected (AUDIT, DRAFT_CHECK items 43 and 50). 122 tests pass; paper_assets --check OK (619 numbers).
- 23 Dec: small strengthening with no
  new runs: `clue_strata.py` (post-hoc, descriptive, saved study 5 rows): market − dense + reranker −3.3 (2–4 clues), −3.1 (5–7),
  +2.0 (8+); top − bottom +5.3 [−0.5, +11.0], not reliable, a lead for a registered follow-up. Macros `\ClueStrata...`; DRAFT_CHECK
  item 51 (compression-ratio caveat, IV-A wording, V-C interval, typos). 123 tests pass; --check OK (634 numbers).
- 23 Dec: **registered H19** (`plans/H19_MISTRAL_INFBENCH.md`, tag `h19-registered`, before any row): market − BM25 on study 4's 229
  InfiniteBench questions with the Mistral-Nemo decider (market re-run from study 4's stored 3B bids), one-sided cluster bootstrap,
  p < 0.05. Code `confirm_mistral_inf.py` (stage `h19_mistral`), tests pass. Cap $5 (author approved).
- 23 Dec 10:47 to 11:26 am: H19 on g6e.16xlarge (no g6e capacity in other sizes; two aborted launch attempts, the second started
  the instance for about 6 min with no job, both logged), result ok, about $6.09 (+ about $0.9 for the aborted start). Instance
  stopped, type reset to g6e.xlarge, SSH rules at 5. 229 rows committed unread (b4a4a0d), then the registered report: **H19
  SUPPORTED**, market − BM25 +6.7 [+2.6, +11.0], p = 0.0003 (market 68.9%, BM25 62.2%). Scorecard 12 of 17 (macros); H19 row in
  tab_results; DRAFT_CHECK item 52. 125 tests pass; --check OK (639 numbers).
- 28 Dec: registered H20/H21 (`plans/H20_ABSP_MISTRAL.md`, tag `h20-registered`, before any row): market vs the original ABSP with
  the Mistral-Nemo decider, on DetectiveQA (H20, both arms new) and InfiniteBench (H21, ABSP arm new, market arm from H19). Holm over
  the two. Approved by the user ("run any experiments you need but on aws"); cost cap USD 40 by the instance's shutdown timer.
  Code `confirm_absp_mistral.py`, stage `h20_absp_mistral`, tests added.
- 28 Dec 9:16 to 10:58 am: H20/H21 on g6e.2xlarge (capacity rotation), job rc=0, about $3.78, plus $0.34 to fetch the results after
  the instance had shut itself down. Instance stopped, type reset to g6e.xlarge, SSH rules at 5. 823 rows committed unread (a13c983),
  then the registered report: **H20 SUPPORTED** (DetectiveQA, market − ABSP +18.4 [+15.1, +21.8]) and **H21 SUPPORTED**
  (InfiniteBench, +32.0 [+26.5, +37.4]), both p < 0.0001, Holm. Scorecard 14 of 19; rows in tab_results; DRAFT_CHECK item 53.
