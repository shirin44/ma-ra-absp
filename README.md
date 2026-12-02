# MA-RA-ABSP

Experimental code for "When Is More Context Worth It? Risk-Sensitive Evidence Acquisition for
Compressed LLM Decision Making". For status, decisions and known problems, see [PROGRESS.md](PROGRESS.md).

## Install

Requires Python 3.11+ (developed on 3.12, Apple M1 Pro, MPS).

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.lock   # exact versions used
.venv/bin/pip install -e . --no-deps
```

Models are open-weight and download from Hugging Face on first use. No API keys are needed.
They are distilgpt2, all-MiniLM-L6-v2 and Qwen2.5-1.5B-Instruct (about 3.1 GB).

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
| H1 figure (re-test data only) | `.venv/bin/python -m maraabsp.experiments.h1_figure_data --tag qwen7b_confirm --out docs/paper/figures/h1_retest.csv`, then `.venv/bin/python docs/paper/figures/make_h1_figure.py docs/paper/figures/h1_retest.csv docs/paper/figures/fig_h1_retest` | `docs/paper/figures/h1_retest*.csv`, `fig_h1_retest.{pdf,png}` |
| Phase 5 training rollouts (7B, GPU) | `bash scripts/run_main.sh qwen7b_p5 p5_rollouts` | `results/phase5/qwen7b_p5/` |
| Phase 5 fit, then **commit `frozen/`** | `.venv/bin/python -m maraabsp.experiments.phase5 fit --tag qwen7b_p5` | `results/phase5/qwen7b_p5/frozen/` |
| Phase 5 test (7B, GPU; **runs once** and refuses unless the models are committed) | `bash scripts/run_main.sh qwen7b_p5 p5_test` | `eval_test.jsonl`, `report_test/` with tables and frontier plots |
| Paper numbers, tables, Phase 5 figures and report | `.venv/bin/python -m maraabsp.experiments.paper_assets` (add `--check` to compare the text files without writing) | `docs/paper/generated/`, `docs/paper/figures/fig_{frontier,risk_coverage}.*`, `results/phase5/qwen7b_p5/REPORT.md` |
| 7B pilot (needs a GPU) | `bash scripts/run_main.sh qwen7b` | `results/pilot/qwen7b/`, `results/logs/qwen7b.log` |

Oracle results in the pilot tables use gold labels: they are a diagnostic upper bound, not a method. The two placebos restore
length-matched spans: `placebo` picks non-gold spans, and `placebo_constraint` picks constraint clauses that are not critical.

`results/pilot_report.md` covers the first 1.5B run only (see PROGRESS.md for v2 and v3). It is the hand-written interpretation followed by a copy of `results/pilot/qwen1.5b/tables.md`.

Build the benchmark before running the experiments. Model outputs are cached in `results/cache/`
(not in git), keyed by model, device, label tokens and prompt. Delete that folder to run every model call again.
A cached row keeps the latency measured when it was first computed.

## Paper, presentation and demo

| Task | Command |
|---|---|
| Check the paper's numbers, references and citations, then build `docs/paper/main.pdf` (needs `brew install tectonic`) | `bash scripts/build_paper.sh` |
| Run only the paper check (writes `results/paper_check.md`) | `.venv/bin/python scripts/check_paper.py` |
| Fill or check the numbers in the slide outline and overview | `.venv/bin/python scripts/build_presentation.py [--check]` |
| Recompute the structural diagnostics (no decision model) | `.venv/bin/python -m maraabsp.experiments.phase5_diagnostics` |
| Local demo (see `docs/presentation/demo_guide.md`) | `.venv/bin/python scripts/demo.py [--part 1 or 2]` |
| Anonymous submission copy (no git history; AWS details and working notes removed; fails if an identifying string remains) | `bash scripts/make_submission.sh` |

Result numbers in the paper come from `docs/paper/generated/`; don't type them by hand. The checker allows other typed numbers
only if they are listed with a reason in `scripts/check_paper.py`.

## Running on AWS

The target is the existing `g5.xlarge` (A10G, 24 GB) in `us-east-1`, with Qwen2.5-7B-Instruct at fp16.
**Starting it costs money (about $1/hour), so get the author's go-ahead first.** See PROGRESS.md for past sessions.
Your current IP must be allowed in the instance's security group. The device is chosen automatically (cuda, then mps, then cpu), but the 7B run refuses to start without CUDA.

1. **Sign in on the Mac:** `aws sso login --profile AISI`. Never use or store access keys.
2. **Find the instance** (read-only):
   ```bash
   aws ec2 describe-instances --profile AISI --region us-east-1 \
     --filters Name=instance-type,Values=g5.xlarge \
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

5. **Record the session:** copy its line from `results/logs/aws_sessions.log` into PROGRESS.md, then commit the results. The
   cost there is an estimate (compute only, at an assumed $1.006/hour; set `RATE` to change it).

**S3:** this step doesn't need it, and the scripts don't use it. For large outputs later, use a new location for this
project, **never** `s3://aisi-vnfairness-research-use1`. Instance roles are blocked, so using S3 from the instance needs
`aws configure sso` there.

`run_main.sh` runs the H1 pilot, the H1 re-test, Phase 5 training rollouts or the one-time Phase 5 test.

## Layout

- `benchmark/`: policy templates, the executable rule `f*` (`rules.py`), and the generator
- `compression/`: ABSP (two scorings), the random baseline, dependency-aware selection (greedy and ILP),
  and the evidence state shared by every method (`evidence.py`)
- `extraction/`: the rule-based (lexical) and semantic extractors, and their precision/recall evaluation
- `decision/`: the local decision model, temperature scaling, the loss matrix and the decision rule
- `metrics/`: error metrics and cost accounting
- `experiments/`: the runners listed above
- `acquisition/`: the controller (Algorithm 1), costs, training rollouts and utility model (see PHASE5_PLAN.md)
- `agents/`: Decide-Challenge and Chain of Agents (B6), Phase 6. P3 (selective workers inside the controller) was not built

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
