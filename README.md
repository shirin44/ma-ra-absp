# MA-RA-ABSP

Experimental code for the COSC3009 (Intelligent Decision Making) A3 report "Cut to the Clause: Question-Aware Multi-Agent Evidence Selection for
Long-Document Decisions". For status, decisions and known problems, see [PROGRESS.md](PROGRESS.md).

The project has two parts:
1. **Compression changes decisions (H1, final):** on a synthetic policy benchmark, ABSP compression causes wrong decisions, and
   restoring the critical clauses fixes most of them (`PREREGISTRATION.md`, Phase 5 and 6 plans).
2. **MA-ABSP, the proposed method:** agents each read one sentence-aligned chunk of approximately 400 words and submit one scalar relevance bid; a clearing rule buys whole
   sentences under a word budget, with a cap per agent, so no agent reads the whole document. Tested in five pre-registered
   studies (`plans/MA_ABSP_STUDY*.md`) and three registered checks (`plans/HYBRID_CONFIRM.md`, H18; `plans/H19_MISTRAL_INFBENCH.md`, H19; `plans/H20_ABSP_MISTRAL.md`, H20 and H21); all are final. The theory is in
   `docs/theory_sentence_market.md`. Registered primary hypotheses supported: 14 of 19 (H1, H4–H21; H2, H3 and H3b tested earlier
   methods and were not supported).

**Rules for results:** raw rows are committed before they are read; each report is generated only from the raw rows by its
`*_report.py`; numbers are never typed by hand. The paper is written by the author in Overleaf, outside this repo:
`scripts/sync_overleaf.sh` copies the figures, tables and bibliography it needs to `../overleaf/`.

## Quick start for markers (laptop, no AWS, no GPU)

Every number in the report can be regenerated from the saved raw results on a laptop CPU. Nothing below needs AWS, a GPU or an API key.

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.lock && .venv/bin/pip install -e . --no-deps
.venv/bin/python -m pytest -q -m "not model"                        # about 30 s; expected: "128 passed, 1 deselected"
.venv/bin/python -m maraabsp.benchmark.build                        # about 6 s; regenerates data/*.jsonl byte-identically (deterministic)
.venv/bin/python -m maraabsp.experiments.paper_assets --check       # expected: "OK: 24 generated files match the result files (649 numbers)"
.venv/bin/python scripts/demo_market.py                             # about 5 s after a one-off 1 MB download; see below
```

| What | Command | Expected output | Runs a model? |
|---|---|---|---|
| Unit tests (fake models) | `.venv/bin/python -m pytest -q -m "not model"` | all pass | no |
| Every paper number and table from the saved results | `.venv/bin/python -m maraabsp.experiments.paper_assets --check` after `maraabsp.benchmark.build` (drop `--check` to rewrite `assets/generated/`) | `OK: 24 generated files match ...` | no |
| A study's statistics from its raw rows | e.g. `.venv/bin/python -m maraabsp.experiments.mabsp5_report`, `... confirm_hybrid report`, `... explore_rr oracle_report` | `REPORT.md` and `summary.json` identical to the committed ones (seeded bootstrap) | no |
| **MA-ABSP demo, deterministic** | `.venv/bin/python scripts/demo_market.py [--budget 2000\|4000\|8000]` | steps 1–7 for DetectiveQA question 142-h3: chunks, saved 3B bids, BM25 relevance, densities, allocation (budget respected, caps), `Check against the saved study 5 run: ... MATCH`, selected evidence, the **saved** 14B decisions (market D correct; BM25, LongLLMLingua, question-only wrong) | **no**: saved bids and saved decisions; the allocation is recomputed |
| MA-ABSP demo, live (optional, illustrative) | `.venv/bin/python scripts/demo_market.py --live --max-chunks 40` | the same steps with Qwen2.5-0.5B bids and a Qwen2.5-1.5B decision computed now | **yes**, small models (about 1 GB + 3 GB download on first use; minutes on a laptop CPU). Not the paper's models; results differ |
| Policy example for RQ1 (replay) | `.venv/bin/python -m maraabsp.benchmark.build` once, then `.venv/bin/python scripts/demo.py --part 1` | saved 7B decisions for one compressed policy case | no |
| Post-hoc market diagnostics (CPU) | see "Other analyses" in "MA-ABSP studies" below | `results/market_diagnostics/REPORT.md` | no |

The deterministic demo downloads three public DetectiveQA files (novel 142 and its annotations) at the pinned revision, checks them
against `data/detectiveqa_manifest.json` and caches them in `data/demo_cache/` (not in git). Offline, it prints the saved results only.
The example is chosen by a fixed rule (in the script's docstring) that also requires every bought sentence to have a non-zero saved
bid: bids were saved rounded to 6 decimals, and only then is the recomputed selection exactly the one the decision model saw.

## Install

Requires Python 3.11+ (developed on 3.12, Apple M1 Pro, MPS).

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.lock   # exact versions used
.venv/bin/pip install -e . --no-deps
```

Models are open-weight and download from Hugging Face on first use. No API keys are needed.
They are distilgpt2, all-MiniLM-L6-v2 and Qwen2.5-1.5B-Instruct (about 3.1 GB) for the local steps. The GPU studies also use
Qwen2.5-0.5B/3B/7B/14B-Instruct, Qwen2.5-7B-Instruct-1M, a dense retriever with bge-reranker-v2-m3, and (study 5 only) the official
LongLLMLingua package in a separate environment (`scripts/setup_lll.sh`, `requirements_lll.lock`). Exact model revisions are pinned
in each study's code.

## Reproduce

Run everything from the repo root. Seeds and settings are in `configs/default.yaml`.

| Step | Command | Output |
|---|---|---|
| Tests | `.venv/bin/python -m pytest -q` (add `-m "not model"` to skip the test that needs distilgpt2) | |
| Benchmark | `.venv/bin/python -m maraabsp.benchmark.build` | `data/{pilot,main,extractor_dev,extractor_test}.jsonl` (not in git) |
| Extractor on dev2 (**also re-selects and overwrites the frozen rho_min**) | `.venv/bin/python -m maraabsp.experiments.eval_extractor --data extractor_dev --tag dev2 --select` | `results/extractor/dev2.{md,json}`, `frozen.json` |
| Extractor on held-out test2 (don't tune on it) | `.venv/bin/python -m maraabsp.experiments.eval_extractor --data extractor_test --tag test2` | `results/extractor/test2.{md,json}` |
| Pilot (H1), 1.5B | `.venv/bin/python -m maraabsp.experiments.pilot --model dev --tag NAME` (use a new name; finished runs are never overwritten) | `results/pilot/NAME/{raw,calibration}.jsonl`, `meta.json` |
| Pilot tables | `.venv/bin/python -m maraabsp.experiments.pilot_report --tag qwen1.5b` | `results/pilot/qwen1.5b/{tables.md,summary.json}` |
| H1 figure (re-test data only) | `.venv/bin/python -m maraabsp.experiments.h1_figure_data --tag qwen7b_confirm --out assets/figures/h1_retest.csv`, then `.venv/bin/python assets/figures/make_h1_figure.py assets/figures/h1_retest.csv assets/figures/fig_h1_retest` | `assets/figures/h1_retest*.csv`, `fig_h1_retest.{pdf,png}` |
| Phase 5 training rollouts (7B, GPU) | `bash scripts/run_main.sh qwen7b_p5 p5_rollouts` | `results/phase5/qwen7b_p5/` |
| Phase 5 fit, then **commit `frozen/`** | `.venv/bin/python -m maraabsp.experiments.phase5 fit --tag qwen7b_p5` | `results/phase5/qwen7b_p5/frozen/` |
| Phase 5 test (7B, GPU; **runs once** and refuses unless the models are committed) | `bash scripts/run_main.sh qwen7b_p5 p5_test` | `eval_test.jsonl`, `report_test/` with tables and frontier plots |
| Paper numbers, tables, Phase 5 figures and report | `.venv/bin/python -m maraabsp.experiments.paper_assets` (add `--check` to compare the text files without writing) | `assets/generated/`, `assets/figures/fig_{frontier,risk_coverage}.*`, `results/phase5/qwen7b_p5/REPORT.md` |
| 7B pilot (needs a GPU) | `bash scripts/run_main.sh qwen7b` | `results/pilot/qwen7b/`, `results/logs/qwen7b.log` |

Oracle results in the pilot tables use gold labels: they are a diagnostic upper bound, not a method. The two placebos restore
length-matched spans: `placebo` picks non-gold spans, and `placebo_constraint` picks constraint clauses that are not critical.

`results/pilot_report.md` covers the first 1.5B run only (see PROGRESS.md for v2 and v3). It is the hand-written interpretation followed by a copy of `results/pilot/qwen1.5b/tables.md`.

Build the benchmark before running the experiments. Model outputs are cached in `results/cache/`
(not in git), keyed by model, device, label tokens and prompt. Delete that folder to run every model call again.
A cached row keeps the latency measured when it was first computed.

## MA-ABSP studies

Each study has a registered plan; its runner writes raw rows only (and resumes after a restart); its report reads only the raw
rows. The GPU runners are started on AWS through the stages in `scripts/run_main.sh` (next section).

| Study | Plan | Data | Stage (AWS) | Runner | Report | Output |
|---|---|---|---|---|---|---|
| 1: word market vs ABSP | `plans/MA_ABSP_STUDY.md` | policy benchmark, QuALITY | `mabsp` | `mabsp_study` | `mabsp_report` | `results/mabsp_study/` |
| 2: whole-sentence market | `plans/MA_ABSP_STUDY2.md` | policy benchmark, QuALITY | `mabsp2` | `mabsp_study2` | `mabsp2_report` | `results/mabsp_study2/` |
| 3: adaptive second round | `plans/MA_ABSP_STUDY3.md` | tune / test splits | `mabsp3` | `mabsp_study3` | `mabsp3_report` | `results/mabsp_study3/` |
| 4: documents longer than the decider's context | `plans/MA_ABSP_STUDY4.md` | InfiniteBench En.MC (SHA-256 checked) | `mabsp4` | `mabsp_study4` | `mabsp4_report` | `results/mabsp_study4/` |
| 5: stronger baselines, gold evidence; Part B: second model family (Mistral-Nemo + Phi-3.5, H17) | `plans/MA_ABSP_STUDY5.md` (amendment 1 in section 11) | DetectiveQA, 594 questions (`data/detectiveqa_manifest.json`) | `mabsp5a`, `mabsp5b`, `mabsp5c` | `mabsp_study5 run --part a\|b\|c` | `mabsp5_report` | `results/mabsp_study5/` |

| H18: hybrid selector on fresh data | `plans/HYBRID_CONFIRM.md` (tag `hybrid-registered`) | InfiniteBench En.MC (study 4's 229 questions and stored bids) | `confirm_hybrid` | `confirm_hybrid run` | `confirm_hybrid report` | `results/confirm_hybrid/` |

Runners and reports are modules: `.venv/bin/python -m maraabsp.experiments.<name>`. Each report writes `report/REPORT.md` and
`report/summary.json` (studies 1 and 2 also figures). Debug and technical-check runs write to `*_debug/` and are not analysed.

Other analyses (post-hoc and descriptive, not pre-registered):

| Analysis | Command | Output |
|---|---|---|
| Market vs the optimum of its LP relaxation | `.venv/bin/python -m maraabsp.experiments.market_gap` | `results/market_gap/summary.json` |
| Gain over BM25 vs compression factor; study 4 accuracy vs compute | `.venv/bin/python -m maraabsp.experiments.posthoc_compression` | `results/posthoc/` |
| Exploratory, DetectiveQA: market with reranker relevance; reranker over all passages | stage `explore_rr`; `explore_rr run`, `explore_rr report` | `results/explore_rr/` |
| Exploratory, DetectiveQA: gold-evidence oracle (clues, clues + reranker fill, clues + answer) | stage `explore_oracle`; `explore_rr oracle`, `explore_rr oracle_report` | `results/explore_oracle/` |
| Registered H20/H21: market vs original ABSP on both novel benchmarks with a Mistral-Nemo decider | `... confirm_absp_mistral run` (AWS stage `h20_absp_mistral`, about 1 h 40 min), then `... confirm_absp_mistral report` (CPU) | `results/h20_absp_mistral/`: H20 +18.4 [+15.1, +21.8], H21 +32.0 [+26.5, +37.4], both supported |
| Registered H19: market vs BM25 on InfiniteBench with a Mistral-Nemo decider | `... confirm_mistral_inf run` (AWS stage `h19_mistral`, about 40 min), then `... confirm_mistral_inf report` (CPU) | `results/h19_mistral/`: +6.7 [+2.6, +11.0], p = 0.0003, supported |
| Post-hoc baseline: the original ABSP on InfiniteBench and DetectiveQA (same questions, 14B decider, budgets; DistilGPT2 scoring unchanged) | `.venv/bin/python -m maraabsp.experiments.baseline_absp run` (AWS stage `baseline_absp`, about 1 h on g6e.xlarge, about $2.39), then `... baseline_absp report` (CPU) | `results/baseline_absp/`: market − ABSP +27.1 [+21.4, +33.0] (InfiniteBench), +18.4 [+14.9, +22.0] (DetectiveQA) |
| Forest plot: MA-ABSP − original ABSP (post-hoc), BM25, dense + reranker on the novels (CPU, from committed summaries and rows) | `.venv/bin/python -m maraabsp.experiments.fig_absp_comparison` | `results/paper5/fig_absp_comparison.{pdf,png,json}` (copied to `../overleaf/figures/` by `sync_overleaf.sh`) |
| Post-hoc, descriptive: market vs dense + reranker by number of gold clues (DetectiveQA, saved rows, CPU) | `.venv/bin/python -m maraabsp.experiments.clue_strata` | `results/clue_strata/` |
| Post-hoc diagnostics: unselectable sentences and the LP optimality gap on InfiniteBench and DetectiveQA (CPU, no model) | `.venv/bin/python -m maraabsp.experiments.market_diagnostics --inf PATH/longbook_choice_eng.jsonl --dqa-cache DIR` (InfiniteBench file: 186 MB, SHA-256 checked; DetectiveQA files are downloaded into DIR); about 5 min | `results/market_diagnostics/` |
| Exploratory, DetectiveQA: 0.5B agents; hybrid (market at half the budget + reranker fill) | stage `explore_extra`; `explore_extra run`, `explore_extra report` | `results/explore_extra/` |
| Study 5 paper figures, cost chart, exploratory table, real example | `.venv/bin/python -m maraabsp.experiments.paper_study5` | `results/paper5/` |
| Feasibility checks before study 1 | stages `feas_q`, `feas_auc` | `results/feasibility_*/` |

Then refresh the paper assets and copy them to Overleaf:
```bash
.venv/bin/python -m maraabsp.experiments.paper_assets   # numbers.json/.tex and tables for studies 1 to 5 and H18–H21
bash scripts/sync_overleaf.sh [--regen]                 # 6 figures, 8 tables, reports, references.bib -> ../overleaf/
```

## Paper, presentation and demo

| Task | Command |
|---|---|
| Fill or check the numbers in the slide outline and overview | `.venv/bin/python scripts/build_presentation.py [--check]` |
| Recompute the structural diagnostics (no decision model) | `.venv/bin/python -m maraabsp.experiments.phase5_diagnostics` |
| Final MA-ABSP demo (see `docs/presentation/demo_guide.md`) | `.venv/bin/python scripts/demo_market.py [--budget 2000\|4000\|8000]` |
| Anonymous submission copy (no git history; AWS details and working notes removed; fails if an identifying string remains) | `bash scripts/make_submission.sh` |

Result numbers come from `assets/generated/` (numbers.json, numbers.tex, tab_*.tex); never type them by hand. The paper itself is written outside this repo. The 20-slide Canva deck is maintained outside this repo; `docs/presentation/` mirrors its final content. `assets/references_named.bib` matches the non-anonymous Overleaf course report; `assets/references.bib` is the complete anonymized-reference variant for anonymous exports.

## Running on AWS

The early phases used a `g5.xlarge` (A10G, 24 GB). The MA-ABSP studies use one instance in `us-east-1` whose type is switched
between `g6e.xlarge`, `g6e.2xlarge` and `g6e.4xlarge` (L40S, 48 GB) depending on capacity; the type is reset to `g6e.xlarge`
after each session. **Starting it costs money (about $1.9 to $3/hour), so get the author's go-ahead and agree a budget first.**
Set `RATE` to the type's hourly price so the logged cost estimate is right. See PROGRESS.md for past sessions and their costs.
Your current IP must be allowed in the instance's security group. The device is chosen automatically (cuda, then mps, then cpu), but the 7B run refuses to start without CUDA.

1. **Sign in on the Mac:** `aws sso login --profile AISI`. Never use or store access keys.
2. **Find the instance** (read-only):
   ```bash
   aws ec2 describe-instances --profile AISI --region us-east-1 \
     --filters Name=instance-type,Values=g5.xlarge,g6e.xlarge,g6e.2xlarge,g6e.4xlarge \
     --query 'Reservations[].Instances[].[InstanceId,State.Name,ImageId,KeyName]' --output table
   ```
3. **Commit your changes.** Only the current commit is sent, as a git bundle over SSH. No GitHub remote is needed.
4. **After the go-ahead,** start a session:
   ```bash
   AWS_PROFILE=AISI STORAGE=nvme scripts/aws_session.sh INSTANCE_ID --go qwen7b
   ```
   `STORAGE=nvme` uses the instance's temporary SSD, because its main disk is nearly full (10 GB free on 2026-11-30). That disk
   must already be mounted, and it is **wiped whenever the instance stops**. The default, `STORAGE=home`, uses the main disk.

   It only continues if the instance is `stopped` and set to *stop* (not terminate) on shutdown. It then:
   - starts the instance (retrying every 5 minutes, up to 12 times, only if AWS has no capacity), looks up its new public IP, and sets a shutdown timer on it (`MAX_MIN`, 120 minutes by default)
   - launches `scripts/remote_job.sh` on the instance as a service, which runs `scripts/setup_aws.sh` and `scripts/run_main.sh`.
     **Once it prints `LAUNCHED`, you can turn the Mac off.** If the launch fails, the script stops the instance.
   - when the job ends, even with an error, the service shuts the instance down. Results are saved to its main disk first, and it
     waits up to 10 minutes for them to be collected. The timer is a backup.

   Set `SG=<security group>` and `SSH_CIDR=<your IP>/32` to add a temporary SSH rule. Then collect the results:
   ```bash
   AWS_PROFILE=AISI scripts/aws_collect.sh
   ```
   This never starts an instance. It copies the results, confirms that the instance has stopped, and removes the rule. If the
   instance stopped before the results were copied, they should still be on its main disk. Getting them needs another start, so ask first.
   **Pre-registered re-test (300 cases, see PREREGISTRATION.md):** set `DATA=confirm` and use the tag `qwen7b_confirm`:
   ```bash
   AWS_PROFILE=AISI STORAGE=nvme DATA=confirm scripts/aws_session.sh INSTANCE_ID --go qwen7b_confirm
   ```
   **Phase 5:** use `DATA=p5_rollouts` or `DATA=p5_test` with the tag `qwen7b_p5`. Training is longer, so add `JOB_MAX=100m MAX_MIN=120`
   (`MAX_MIN` must be at least 20 minutes more than `JOB_MAX`).
   **MA-ABSP studies:** use the stage as `DATA` (for example `DATA=mabsp5a`) and the study's tag, with `JOB_MAX` and `MAX_MIN`
   sized to the run and the budget. Runs resume: commit the rows collected so far and start again to finish the missing items.

   If the instance stopped before the results were copied (for example the Mac was asleep during the 10-minute pickup window),
   fetch them from its main disk with `scripts/aws_fetch_backup.sh` (after the go-ahead: it starts the instance, sets a 20-minute
   timer, copies, and always stops it). `aws_collect.sh` polls `POLLS` times (default 200, every 30 s); for runs longer than about
   1.5 h set `POLLS` higher, or simply run it again.

5. **Record the session:** copy its line from `results/logs/aws_sessions.log` into PROGRESS.md, then commit the results. The
   cost there is an estimate (compute only, at `RATE` dollars per hour, from the stop check time, so it may be slightly high;
not from a bill).

**S3:** this step doesn't need it, and the scripts don't use it. For large outputs later, use a new location for this
project, **never** `s3://aisi-vnfairness-research-use1`. Instance roles are blocked, so using S3 from the instance needs
`aws configure sso` there.

`run_main.sh` runs one stage: the H1 pilot or re-test, Phase 5 and 6, the feasibility checks, or an MA-ABSP study (stages listed
at its top). Don't edit `aws_session.sh`, `run_main.sh` or `remote_job.sh` while a session is running.

## Layout

- `benchmark/`: policy templates, the executable rule `f*` (`rules.py`), and the generator
- `compression/`: ABSP (two scorings), the random baseline, dependency-aware selection (greedy and ILP),
  the evidence state shared by every method (`evidence.py`), and LLMLingua-2 and Chain of Agents for long documents
  (`baselines_long.py`)
- `extraction/`: the rule-based (lexical) and semantic extractors, and their precision/recall evaluation
- `decision/`: the local decision model, temperature scaling, the loss matrix and the decision rule
- `metrics/`: error metrics and cost accounting
- `experiments/`: the runners and reports listed above. The clearing rule and the per-agent cap (`clear`, `MAX_SHARE`) are in
  `feasibility_auction2.py`; BM25 and question chunking in `feasibility_quality.py`; the study 5 baselines (dense retrieval,
  reranking, LongLLMLingua inputs) in `mabsp_study5.py`
- `acquisition/`: the controller (Algorithm 1), costs, training rollouts and utility model (see PHASE5_PLAN.md)
- `agents/`: Decide-Challenge and Chain of Agents (B6), Phase 6. P3 (selective workers inside the controller) was not built

Outside `src/`: `plans/` (registered plans), `results/` (raw rows, logs and reports; `results/logs/aws_sessions.log` lists every
AWS session), `assets/` (generated numbers, tables, figures and `references.bib`), `docs/` (theory note and presentation
material), `scripts/` (AWS, LongLLMLingua, Overleaf sync, presentation, demo, submission copy).

## How the benchmark works

- **Labels.** Each check is True, False or unknown. Any False gives D; otherwise any unknown gives I; otherwise A.
- **`gold_minimal`**: the smallest set that fixes the label whatever the omitted clauses say (called `gold_certifying` in the first pilot's files).
- **`gold_minimal_literal`**: Section 3.3 as first written, f*(C|E) = f*(C). It is just the rule when y = A and empty when y = I.
- **`gold_critical`**: spans whose removal, on its own, changes the label when omitted clauses are simply missing.
  This can be empty, for example when two clauses each independently justify a denial.
- **Splits** are by policy family: train (3), dev (1), calibration (1) and test (3). The pilot uses only
  train and dev families.
- **Phrasing.** `dev` is used by the train, dev and calibration families, and is where the lexical cues came from. `test` was
  the first test set; it has been seen and is kept unedited. `dev2` was used to develop the semantic extractor. `test2` is the
  current test set, written after the extractors were frozen. `dev` and `test` share distractor sentences; `dev2` and
  `test2` have their own. The same author wrote everything, so this reduces circularity but doesn't remove it.
- **Categories.** The base rule clause is labelled `rule`, in addition to the taxonomy in the brief.
