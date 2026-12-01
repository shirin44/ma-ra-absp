# Morning report (2 December 2026)

## Final test: H2 is NOT supported (H1 is supported)
The test ran once on 404 held-out cases, using the frozen code and models. **P2 met one of the three conditions** (r = 0.2):
1. **Met:** lower loss than always escalating (-0.134 [-0.197, -0.054]).
2. **Not met:** not clearly better than P1 at 50% coverage (-0.002 [-0.017, 0.010]).
3. **Not met:** not clearly better than relevance acquisition at 50% coverage (-0.022 [-0.078, 0.010]).

P2 acquired evidence in 9.9% of cases and decided 21.3% itself. It used **451 more tokens** per request than full context in view (a), and **173 more** in view (b)
(added after the re-test token table was seen). **ABSP alone does save tokens in (b)** (224 vs 453), but has a higher loss (0.839 vs 0.757).
The no-edges version had a lower observed loss than P2 (0.691 vs 0.733; not tested). Full report: `results/phase5/qwen7b_p5/REPORT.md`.

## AWS
**The instance is stopped, and the temporary SSH rule is gone** (last checked 16:28 UTC, 1 December). Your five original rules are unchanged. After the test, nothing else was started.
The test cost at most $0.54, and all eight sessions about **$3.24** (compute-only estimates). The log adds up to $3.75 because it overcounts session 4 by $0.51.

## What's ready
- **Paper:** `docs/paper/main.pdf` (22 pages, 176-word abstract) has a new abstract, introduction, related work, discussion, conclusion and appendix. Results is complete, and the Sections 3–4 to-dos are resolved. LaTeX reports no errors, undefined references or overfull lines. I checked the page layout on rendered page images.
- **Numbers:** results come from raw data by script. `scripts/check_paper.py` passes and caught all 4 planted mistakes. Figures use serif fonts; results plots have 95% intervals.
- **Presentation:** `docs/presentation/` has the slide outline, one-page overview and demo guide. The demo took 14 seconds. Its live part uses 1.5B and is **not a result**.

## Your decisions
1. **Format:** is there a required template or page limit? I used a generic two-column layout, and 22 pages may be too long.
2. **AI use:** Limitations says an AI assistant built the benchmark and extractors. Please check that wording and your course's AI disclosure rules.
3. **Anonymity:** the ABSP reference hides its title and authors. Is that allowed? Submit a clean copy without Git history, AWS logs or AWS IDs. Older commits still contain your name, and your GitHub username is visible.
4. **Related work:** I couldn't find `02_related_work.tex` or an introduction, so I wrote both from scratch. If you have your own, send them and I'll merge them.
5. **Please review:** Section 4 no longer says Chain of Agents was a baseline (it was never run). Figure 3 marks worker agents "not implemented".
6. **Example case:** Table 5's rule was fixed, but written **after** the results were known. The oracle restores the base rule as well as the exception, so the case doesn't isolate the exception. The paper says both.

## What I couldn't do
- **Air Canada case:** the official decision was blocked, so I left it out. The email-deletion incident is mentioned only as the reported motivation for Wang et al.'s study. I checked that study's numbers.
- **Citations:** I corrected `zhang2026compaction` to `wang2026compaction`. I couldn't confirm publication venues for Self-RAG, τ-bench or the abstention survey's final version, so I cite their arXiv versions. For Chow and the knapsack book, I checked the publication records, not the full texts.
- **Not tested:** the soft link on its own, longer policies, agents and the opposing-constraints check. The paper says so.
