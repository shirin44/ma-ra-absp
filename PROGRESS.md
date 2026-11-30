# PROGRESS

> ## H1 IS UNTESTABLE WITH THE 1.5B MODEL (neither supported nor rejected)
> Even with the full policy, Qwen2.5-1.5B escalates 50/50 pilot instances under the cost-sensitive rule.
> B0 accuracy is 0.18 against a majority-class rate of 0.50, which fails the criterion fixed before the run.
> **Phase 5 has not been started, as the plan requires.** e_comp = 0 here does not show that ABSP is safe.
> See `results/pilot_report.md`.
>
> **Proposed changes, in order:** (1) run the same pilot, data and criteria with Qwen2.5-7B on AWS;
> (2) if B0 still fails, simplify the task (fewer clauses per policy) and fix new criteria before any new run;
> (3) add a control that restores a non-critical *constraint* span (see "Findings", 3).
> Harder instances or lower retention would not help while the model fails with the full context.

## Status
| Phase | Status |
|---|---|
| 1 Setup | Done |
| 2 Benchmark | Done; labels are reproduced by f* in the tests |
| 3 Core components | Built and tested (24 tests pass). The extractor is weak (see below) |
| 4 Pilot | Run with the 1.5B model: untestable. **The 7B run is pending** (AWS sign-in, then Shirin's go) |
| 5 Controller | **Not started** (blocked by the H1 check). `acquisition/` and `agents/` are empty |

Hardware: Apple M1 Pro, 16 GB unified memory, MPS, no NVIDIA GPU. Python 3.12 venv. 7B at fp16 does not fit, so it needs AWS.
The project is its own git repo at `~/Desktop/ma-ra-absp`, with no remote. `~/Desktop/ABSP` was only read.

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

## Extractor audit trail
- `dev` phrasings: source of the lexical cues. `test` phrasings: seen and unedited; no longer generated (reproduce at 98f7c77).
- `dev2` phrasings (with their own distractors): used for development, on train and dev families only.
- The extractors and rho_min were frozen in `b98d70e`. `test2` phrasings and distractors were written **after** that, and
  evaluated **once** (`0026491`). Nothing has been tuned on them since. Don't tune on them.
- **rho_min:** my rule was fixed before the dev2 results: the largest value with at least 0.80 recall on critical spans. It chose 0.2
  for both extractors (for the lexical one, only as the fallback). Because Shirin asked for rho_min to be **raised**, I limited
  the choice to values above 0.3 **after seeing dev2**. That gave 0.4 by the fallback; neither extractor reaches 0.80 there on dev2.
- **Limitation:** one author (Claude) wrote the benchmark, every phrase set and the extractors. This reduces
  circularity but doesn't remove it. The train, dev and calibration families still use `dev` phrasings, so
  Phase 5 training would see a better lexical extractor than the test data does. Fix this before Phase 5.

## Decisions needing review
1. **The "minimally sufficient" definition (Section 3.3) is degenerate in this benchmark.** Read literally,
   f*(C|E) = f*(C) makes the set just {rule} when y = A and empty when y = I, because an omitted clause simply isn't
   there. `gold_minimal` follows the paper. I added `gold_certifying` (the smallest set that fixes the label whatever
   the omitted clauses say). Should the paper use that definition instead?
2. **Edge direction (Sections 3.5 and 4.3).** I used exception -> the clause it modifies, and threshold -> its operator
   clause. Because closure is one-way, keeping a rule does **not** bring back its exception, and Section 4.7's check won't
   flag a missing exception. Adding rule -> exception edges would fix both, but that changes the method.
3. **Budget overruns:** your answer said not to expand budgets silently. Section 4.4 raises the budget and flags it, so I
   followed it and report every overrun. Is that right, or should B_0 be a hard limit?
4. **rho_min = 0.4** lowers critical recall (finding 6). `eta = 1.0` is a default and has not been tuned.
5. The H1 criteria and the 50% threshold for an "omitted" span are my choices. The criteria were fixed before the pilot.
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
- **No instance has been looked up, started or launched, and nothing has been written to S3.** The SSO session has expired, so
  step 1 (find the g5.xlarge and report its ID and state) still needs to be done. Instance ID: **not known yet**.
- The scripts pass a syntax check, and `aws_session.sh` refuses to start without `--go`. **Not tested:** Linux setup,
  SSH, and starting or stopping a real instance.
- The pilot's results are small enough for git (about 1.4 MB for 1.5B), so this step doesn't need S3. Create a new
  location only for large outputs, and never use the AISI bucket.
- Each session adds start and stop times, final state, result and estimated cost to `results/logs/aws_sessions.log`.
  Copy those lines, and the command used, into this table:

| Instance | Start (UTC) | Stop (UTC) | Command | Final state | Estimated cost |
|---|---|---|---|---|---|
| none yet | | | | | |

## Open questions for Shirin
- Decisions 1 to 3 above, before Phase 5.
- Please run `aws sso login --profile AISI`, then tell me it's done.

## Next steps
1. Find the instance and report its state; start it only after Shirin says go.
2. Run the 7B smoke test and pilot, using the same data and criteria.
3. Start Phase 5 only if H1 is supported. Before that, settle decisions 1 to 3 and vary the training phrasings.
