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
| Benchmark | `.venv/bin/python -m maraabsp.benchmark.build` | `data/pilot.jsonl`, `data/main.jsonl` (not in git) |
| Extractor evaluation, greedy vs ILP | `.venv/bin/python -m maraabsp.experiments.eval_extractor` | `results/extractor_eval.{md,json}` |
| Pilot (H1) | `.venv/bin/python -m maraabsp.experiments.pilot` | `results/pilot_{raw,calibration}.jsonl`, `results/pilot_meta.json` |
| Pilot tables | `.venv/bin/python -m maraabsp.experiments.pilot_report` | `results/pilot_tables.md`, `results/pilot_summary.json` |

Build the benchmark before running the experiments. Model outputs are cached in `results/cache/`
(not in git), keyed by model, device, label tokens and prompt. Delete that folder to run every model call again.
A cached row keeps the latency measured when it was first computed.

## Layout

- `benchmark/`: policy templates, the executable rule `f*` (`rules.py`), and the generator
- `compression/`: ABSP (two scorings), the random baseline, dependency-aware selection (greedy and ILP),
  and the evidence state shared by every method (`evidence.py`)
- `extraction/`: the rule-based extractor and its precision/recall evaluation
- `decision/`: the local decision model, temperature scaling, the loss matrix and the decision rule
- `metrics/`: error metrics and cost accounting
- `experiments/`: the runners listed above
- `acquisition/`, `agents/`: empty placeholders (Phase 5)

## How the benchmark works

- **Labels.** Each check is True, False or unknown. Any False gives D; otherwise any unknown gives I; otherwise A.
- **`gold_minimal`**: the smallest set of spans that guarantees the label whatever the omitted clauses say.
- **`gold_critical`**: spans whose removal, on its own, changes the label when omitted clauses are simply missing.
  This can be empty, for example when two clauses each independently justify a denial.
- **Splits** are by policy family: train (3), dev (1), calibration (1) and test (3). The pilot uses only
  train and dev families.
- **Phrasing.** The test families use a separate set of phrasings (`PHRASES["test"]`). The extractor's cue
  words were written from `PHRASES["dev"]` only. The same author wrote both sets, so this reduces
  circularity but doesn't remove it. The neutral distractor sentences are shared by all splits.
- **Categories.** The base rule clause is labelled `rule`, in addition to the taxonomy in the brief.
