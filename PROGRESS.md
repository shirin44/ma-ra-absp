# PROGRESS

## Hardware (detected 2026-11-30)
Apple M1 Pro, 10 cores, 16 GB unified memory, MPS available, no NVIDIA GPU, ~126 GB free disk.
Python 3.12 venv (uv not installed). No pdflatex.
- Dev model: Qwen2.5-1.5B-Instruct (about 3 GB, fp16 on MPS).
- **Main-model (7B) run: PENDING.** fp16 needs about 15 GB of weights, so it does not fit. Not downloaded.

## Phase 1 - setup: done
- Lives at `~/Desktop/ma-ra-absp` (moved there at Shirin's request). It is its own git repo, with no remote.
- `~/Desktop/ABSP` was only read. Its existing uncommitted changes are untouched.
- Default PuLP had no available solver here, so `highspy` (HiGHS) was added.

## Decisions needing review
1. **The paper sections are missing.** `docs/paper/03_problem_formulation.tex` and `04_proposed_method.tex`
   were not found by filename search in Desktop, Documents and Downloads, or by Spotlight. The code follows the
   definitions in the task prompt. Anything the prompt does not define (exact e_comp and e_comp-UA, Section 4.7
   features, Algorithm 1 details) is **my interpretation, not checked against the paper**. Nothing was
   written in docs/paper.
2. **The ABSP path was left as a placeholder.** I used `~/Desktop/ABSP/ABSP_thesis.ipynb`. Its scoring
   **differs from the prompt's formula**: the notebook uses an unnormalised column sum with distilgpt2 and
   480-token windows; the prompt divides by (T-j+1) and defaults to gpt2. Both scorings are implemented.
   The prompt's formula is primary (`absp_normalized`); the notebook's is also run (`absp_column_sum`).
   Please confirm which one the paper should call "original ABSP".
3. **H1 pass criteria** (`configs/default.yaml: h1_criteria`) are my choice, fixed before the pilot.

## Open questions for Shirin
- Can you copy the two .tex files into `docs/paper/`?
- Which ABSP scoring is the original (item 2)?
