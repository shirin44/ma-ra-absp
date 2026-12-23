# Read-only audit of MA-ABSP against the committed results (22 Dec 2026)

**Scope:** repository `ma-ra-absp` at HEAD `d55af9b` (same as `origin/main`, working tree clean); the local Overleaf folder; and the draft
`~/Downloads/IDM_A3.pdf` (24 pages, created 14 Dec 2026 15:58 +07, downloaded 22 Dec). I can't open the online Overleaf project, so
statements about it are based on that PDF and your description.

**Nothing was run on AWS and no model was run.** No result, plan or hypothesis was changed. The only file written is this one.
Numbers come from `results/*/summary.json` or `REPORT.md`, or were recomputed on CPU from the committed raw rows with the repo's own
bootstrap (`explore_rr.boot_diff`, seed 20261213, 10,000 resamples, clustered by novel, article or policy case).

---

## 0. Summary

| Status | Items |
|---|---|
| VERIFIED | All registered verdicts H1–H18 (with H2, H3 and H3b) and M1–M3. Every plan was committed before its raw rows. Raw rows are untouched or append-only. All 462 numbers in the draft match the results, except configuration constants and references. The formulas match the code. 114 tests pass on CPU. |
| NEEDS REPORT UPDATE | H18 and the InfiniteBench strong-retriever comparison are missing from the draft. The scorecard should be 11 of 16. Five claims need narrower wording (section 4). "Tie" should be worded as "no reliable difference". Proposition 2's bound is likely weak or vacuous for realistic inputs (section 9). |
| NEEDS ASSET SYNC | `tab_results.tex` (H18 row), `numbers.tex` (not in Overleaf), `fig_s5_cost.pdf` (0.5B and hybrid points), and the Part B block of `tab_mabsp_s5.tex`. |
| NEEDS CODE FIX | None for correctness. Optional: a live CPU demo of the market (section 7). |
| NOT REQUIRED | New experiments. The anonymous package for the RMIT submission (section 8). |

---

## 1. Experimental inventory

**Notation:**
- **Commit** is the commit that added the raw rows. A second hash means rows were appended later; the first commit's file is an exact prefix of the final one.
- **Support rule:** studies 2–5 use a one-sided paired cluster bootstrap with Holm correction within each study. Study 1 is supported if the lower bound of the 95% CI is above 0, with no correction. Phases 4–6 used their own multi-condition rules.
- **p values:** the reports store raw p values. The Holm-adjusted p values below were computed by me from those. p = 0 means p < 0.0001 at 10,000 resamples.

### Registered tests

| Test | Data (n) | Models (decider / agents) | Budgets | Comparison | Estimate, pp [95% CI] | Holm p | Status | Evidence (path, commit) |
|---|---|---|---|---|---|---|---|---|
| H1 | 300 synthetic policy cases (re-test) | Qwen2.5-7B | r = 0.2 / 0.4 / 0.6 | ABSP compression errors 43.3 / 32.3 / 27.7%; gold-clause repair 64.3 / 66.3 / 64.1% of matched errors vs placebo 16.3 / 14.7 / 9.0% | as stated | multi-condition | **Supported** | `results/pilot/qwen7b_confirm/` (`bb20808`); `tab_h1.tex` |
| H2 | 404 policy cases, one-time test | Qwen2.5-7B, learned controller | r = 0.2 / 0.4 | controller vs P1 / relevance acquisition | not clearly better | 3 conditions | **Not supported** | `results/phase5/qwen7b_p5/REPORT.md` (`4da91d0`) |
| H3, H3b | policy test sets | Qwen2.5-7B, Decide-Challenge | — | DC vs baselines | — | 3 conditions | **Not supported** (both) | `results/phase6/qwen7b_p6/report/REPORT.md` (`70ca203`); `results/phase6b/qwen7b_p6b/report/REPORT.md` (`2def201`) |
| H4 | QuALITY, 531 q. / 31 articles | 7B / 3B | 10 / 20 / 30% | word market − ABSP | +6.5 [+3.1, +10.0] | CI rule | **Supported** | `results/mabsp_study/` (`3e0ca29`) |
| H5 | 266 policies | 7B / 3B | 10 / 20 / 30% | word market − ABSP, critical clauses kept | +9.4 [+4.4, +14.4] | CI rule | **Supported** | same |
| H6 | QuALITY 531 | 7B / 3B | 10 vs 30% | gain at 10% − gain at 30% | +4.9 [−0.2, +10.5] | CI rule | **Not supported** | same |
| Credit | QuALITY 531 | 7B / 3B | pooled | word market − question-aware ABSP | +3.6 [+1.3, +6.2] | CI rule | supported (a registered side condition, not an H) | same |
| H7 | QuALITY, 1,318 q. | 7B / 3B | 10 / 20 / 30% | sentence market (BM25) − BM25 sentences | +2.8 [+1.4, +4.1] | <0.0001 | **Supported** | `results/mabsp_study2/` (`4491a16`) |
| H8 | QuALITY 1,318 | 7B / 3B | same | bid × question-ABSP sentence market − the same scorer without bids | +4.7 [+3.0, +6.4] | <0.0001 | **Supported** | same |
| H9 | QuALITY test, 1,667 q. | 7B / 3B | same | adaptive − one round | +0.0 [+0.0, +0.0] | 1.0 | **Not supported**. Degenerate: the tuned τ = 0, so a second round never triggered and the two arms are identical | `results/mabsp_study3/` (`72ef98e`) |
| H10 | same | same | same | adaptive − adaptive without re-bids | +0.0 [+0.0, +0.0] | 1.0 | **Not supported** (same reason) | same |
| H11 | InfiniteBench En.MC, 229 q. / 58 novels | Qwen2.5-14B / 3B | 2k / 4k / 8k words | market − middle truncation | +26.9 [+21.0, +32.8] | <0.0001 | **Supported** | `results/mabsp_study4/main.jsonl` (`6b66660`, then `89dfe84`) |
| H12 | same | same | same | market − BM25 | +6.6 [+2.6, +10.7] | 0.0018 | **Supported** | same |
| H13 | same | same | same | market − dense (bge-base) | +3.8 [+0.9, +6.9] | 0.0053 | **Supported** | same |
| H14 | DetectiveQA, 594 q. / 62 novels | 14B / 3B | 2k / 4k / 8k | market − BM25 | +6.2 [+3.5, +9.1] | <0.0001 | **Supported** | `results/mabsp_study5/main_a.jsonl` (`073747b`, then `edfc031`) |
| H15 | same | same | same | market − dense + bge-reranker-v2-m3 | −1.9 [−4.3, +0.7] | 0.928 | **Not supported** | same |
| H16 | same | same | same | market − LongLLMLingua | +9.3 [+5.9, +12.8] | <0.0001 | **Supported** | same |
| M1 | same | same | same | market − 3B model as passage reranker (two-sided) | −0.8 [−3.3, +1.8] | 0.54 | no reliable difference | same |
| M2 | same | same | same | market − chunk bids only (two-sided) | −1.9 [−4.3, +0.6] | 0.40 | no reliable difference | same |
| M3 | same | same | same | market − no cap (two-sided) | −1.1 [−2.6, +0.4] | 0.40 | no reliable difference | same |
| H17 | DetectiveQA 594 | Mistral-Nemo-12B / Phi-3.5-mini | 2k / 4k / 8k | market − BM25 | +7.0 [+4.8, +9.3] | <0.0001 (single test) | **Supported** | `results/mabsp_study5/main_b.jsonl` (`23655fc`) |
| H18 | InfiniteBench 229 / 58 novels (fresh for this method) | 14B / stored 3B bids | 2k / 4k / 8k | hybrid − dense + reranker | +0.7 [−2.5, +3.8] | p = 0.33 (single test) | **Not supported** | `results/confirm_hybrid/main.jsonl` (`6955ce6`); plan tag `hybrid-registered` (`9f13010`) |

**Registration order:** each plan's commit is an ancestor of its rows' commit.

| Plan | Rows | Ancestor? |
|---|---|---|
| `83a5a00` | study 1, `3e0ca29` | yes |
| `3a9669c` | study 2, `4491a16` | yes |
| `2217f09` | study 3, `72ef98e` | yes |
| `fa6e486` | study 4, `6b66660` | yes |
| tag `study5-registered` | `073747b`, `23655fc` | yes |
| tag `study5-amendment1` | `edfc031` | yes |
| tag `hybrid-registered` | `6955ce6` | yes |

### Secondary and descriptive comparisons (registered as descriptive, no claims)

| What | Estimate [95% CI] | Evidence |
|---|---|---|
| Part B: market − dense + reranker | −1.1 [−3.6, +1.4] | `mabsp_study5/report/summary.json` `b.secondary` |
| Part C: Chain of Agents with 14B, study 4 subset, 30 q. | CoA 50.0, market 81.1; diff +31.1 [+14.4, +48.9] | `c_coa_s4.jsonl` (`d40176d`) |
| Part C: Chain of Agents with 14B, DetectiveQA, 62 q. (one per novel) | CoA 56.5, market 77.4; diff +21.0 [+8.1, +33.9] | `c_coa_dqa.jsonl` (`d40176d`) |
| Part C: 7B-1M full read vs the same model on the market's evidence, 594 q. | 62.8 vs 58.0; −4.8 [−8.1, −1.6] | `c_long.jsonl` (`d40176d`) |
| Part C: no cap on study 4 questions (exploratory) | +2.3 [+0.1, +4.7] | `c_nocap_s4.jsonl` |
| Study 4: 0.5B − 3B market | −1.6 [−4.6, +1.5] | `mabsp_study4/report/summary.json` |
| Study 4: chunk bids only − market | +2.5 [−0.4, +5.4] | same |
| Study 2, policies: sentence market − full document | +7.3 [+3.4, +11.4] (59.4 vs 52.0) | `mabsp_study2/report/summary.json` `secondary` |
| Study 2, QuALITY: sentence market − full document | −8.5 [−10.5, −6.5] | same |
| Study 2, policies: market − BM25, accuracy | −1.2 [−3.3, +0.8] | same |
| Study 2, policies: market − BM25, critical clauses kept | −1.2 [−2.7, −0.0] | same |
| Study 1: Chain of Agents with 3B workers | QuALITY 54.7 (150 q.) vs market 60.0; **policies 51.5 vs market 33.5 (266)** | `mabsp_study/report/summary.json` `chain_of_agents` |

### Exploratory runs (designed after study 5; same 594 DetectiveQA questions; 14B decider)

| Run | Accuracy (pooled) | Key differences [95% CI] | Evidence |
|---|---|---|---|
| `explore_rr` | market with reranker relevance 65.3; reranker over all passages 65.8 | market_rr − dense + reranker −0.4 [−2.7, +1.7] | `results/explore_rr/` (`ae32665`) |
| `explore_oracle` | gold clues 53.0; gold + reranker fill 67.3; gold + answer paragraph 72.9; question only 35.0 | see section 5 | `results/explore_oracle/` (`9c10b67`) |
| `explore_extra` | hybrid 67.5; market with 0.5B agents and reranker relevance 65.1; 0.5B with BM25 relevance 60.1 | hybrid − dense + reranker +1.7 [−0.2, +3.6]; 0.5B − 3B (reranker relevance) −0.2 [−2.6, +2.2]; 0.5B − 3B (BM25) −3.8 [−6.1, −1.6] | `results/explore_extra/` (`fcc7868`) |

---

## 2. H18 and the InfiniteBench strong-retriever comparison

H18 is **verified as reported**: +0.7 pp [−2.5, +3.8], one-sided p = 0.33, **not supported**.

| Item | Value |
|---|---|
| Data | 229 InfiniteBench En.MC questions on 58 novels (the study 4 set; SHA-256-checked file) |
| Hybrid | market at half the budget, using stored 3B bids, BM25 relevance and cap 0.5; then bge-reranker-v2-m3 passages fill to the budget |
| Comparator | bge-base dense top 200, reranked by bge-reranker-v2-m3 |
| Decider | Qwen2.5-14B |
| Budgets | 2k / 4k / 8k, pooled |
| Registration | `plans/HYBRID_CONFIRM.md`, tag `hybrid-registered`, committed before any row |
| Pre-stated power | an effect of +1.7 would probably not be detected (expected CI half-width about 3 pp) |

**Permitted conclusion:** "On a benchmark it was not designed on, the hybrid showed no reliable advantage over dense retrieval with
reranking. The data are compatible with effects from about −2.5 to +3.8 pp." Not permitted: "the hybrid is equivalent", "the hybrid is
worse", or "combining agents and reranking is best".

**InfiniteBench strong-retriever comparison (new; descriptive, not registered):**

| Comparison | Estimate [95% CI] |
|---|---|
| Original study 4 market − dense + reranker | +0.0 [−3.6, +3.5] (both 78.2%; corrected 23 Dec, the first version gave the reverse difference's interval) |
| Re-run market − dense + reranker | −0.3 [−3.9, +3.2] |
| Chunk bids only − dense + reranker | +2.5 [−1.2, +6.2] |
| Hybrid − plain dense | +4.5 [+1.6, +7.4] |
| Hybrid − BM25 | +7.3 [+3.4, +11.5] |

The re-run market reproduces study 4's decisions in 96.4% of cases; bids were stored rounded to 4 decimals. The "original" row and
the "chunk bids only" row were computed by me, pairing study 4's rows with this run's dense + reranker rows.

**Conclusion:** on both novel benchmarks the market shows no reliable difference from dense retrieval with reranking. This is not
an equivalence claim (section 4.9). The draft's "the market beat dense retrieval on InfiniteBench" (H13) refers to **plain** dense
retrieval only.

---

## 3. Scorecard

The draft's "11 of 15" is **correct under its own definition**: H1 plus H4–H17, with Credit, H2, H3 and M1–M3 left out. That gives
15 tests, of which 11 are supported (H1, H4, H5, H7, H8, H11–H14, H16, H17).

**After H18: 11 of 16 supported.** The five not supported are H6, H9, H10, H15 and H18.

How the other tests should be categorised:
- **H2** (learned acquisition controller, phase 5) and **H3 / H3b** (Decide-Challenge, phase 6) were registered and **not supported**. They test earlier methods, not the market. The draft may leave them out of "primary market hypotheses", but it must **say so explicitly**, for example: "H2 and H3 tested earlier acquisition methods and were not supported (appendix)." Counting every registered H test gives **11 of 19**: H1, H2, H3, H3b and H4–H18. Use 11/16 with the stated exclusion, or report both counts.
- **M1–M3** are two-sided tests of difference, registered as mechanism checks, and correctly excluded. "No reliable difference" ≠ "no difference" (section 4.9).
- **Credit** (study 1) is a registered side condition, supported. It is excluded from the draft's count.
- **Correction to my own DRAFT_CHECK item 32:** it says "11 of 16 (H4–H18 plus credit)". That set leaves out H1 and is different from the draft's, even though the count coincides. Use the definition in this section.
- **H9 and H10:** note in the paper that they are degenerate (τ = 0 was chosen on the tune split, so the second round never triggered). They are not evidence that re-bidding fails.

---

## 4. Specific claims: verification and overstatements

| # | Claim | Verdict | Precise permitted wording / issue |
|---|---|---|---|
| 4.1 | Comparisons with the original ABSP | VERIFIED | Word market − ABSP +6.5 on QuALITY (H4). Sentence market − ABSP +11.9 [+9.5, +14.2] on QuALITY and +31.0 on policies (study 2, secondary). |
| 4.2 | **H5 bridge** ("the market keeps decision-critical evidence") | **OVERSTATED if generalised** | H5 compares the **word** market with **ABSP** only: +9.4 critical clauses kept. Against BM25, the final sentence market kept slightly **fewer** critical clauses on policies (−1.2 [−2.7, −0.0]). Its policy accuracy also tied BM25 (59.4 vs 60.6). Permitted: "the market keeps more critical clauses than the compressor that caused the RQ1 errors." My DRAFT_CHECK items 30 and 36 must be read this way. |
| 4.3 | **Chain of Agents** | VERIFIED, needs scoping | With 14B workers: +31.1 (30 q.) and +21.0 (62 q.); both are subsets. With 3B workers on policies (study 1), **CoA beat the word market**: 51.5 vs 33.5. So "beats Chain of Agents" holds **on long novels with 14B workers**, not in general. DRAFT_CHECK item 36's "beats … Chain of Agents across three benchmarks" is **overstated**. |
| 4.4 | Selection vs the full document | VERIFIED with nuance | Policies: +7.3 [+3.4, +11.4] over full context (7B; secondary). QuALITY: −8.5. DetectiveQA (7B-1M): −4.8. Token reduction against the 88,706-token full read is 97% / 94% / 88% at 2k / 4k / 8k words (mean 2,676 / 5,269 / 10,508 tokens). "Over 90% fewer" holds on average but **not at 8,000 words**: say "88–97% fewer tokens". |
| 4.5 | **Clue recall** | VERIFIED, needs precision | Market 29.1 vs BM25 15.4 (+13.6 [+11.4, +15.8]). Market vs dense + reranker: **−3.7 [−5.6, −1.8]** (the market keeps fewer). **Chunk bids only** vs dense + reranker: +3.6 [+1.2, +5.9]. Hybrid: +2.7 [+1.4, +4.0] (exploratory). So "agents find more evidence" holds for the **bids** (chunk-level), not for the **full market**. The draft's wording here is correct. DRAFT_CHECK item 36's "keeps more decision-critical evidence" is **overstated** for DetectiveQA. |
| 4.6 | **Weaker model and budget** | **OVERSTATED in DRAFT_CHECK item 34** | Part B market at 2k − 8k: **+7.1 [+4.0, +10.2]**. But dense + reranker at 2k − 8k: **+0.2 [−3.5, +3.9]**. With Qwen 14B the market showed no budget effect (−0.7 [−3.3, +2.2]). So it is a **market-specific** decline with this model, not "tight budgets help weaker models". The draft's own sentence ("this model-specific result shows that a larger evidence budget does not invariably help") is acceptable. Better: "for the market with Mistral-Nemo". |
| 4.7 | Oracle | see section 5 | — |
| 4.8 | 0.5B agents | VERIFIED | DetectiveQA, reranker relevance: −0.2 [−2.6, +2.2] vs 3B (exploratory). With BM25: −3.8 [−6.1, −1.6]. InfiniteBench (study 4, registered as secondary): −1.6 [−4.6, +1.5]. "No established loss" is fine; "no loss" is not. Compute: about 0.55× the 3B market and 1.8× dense + reranker, on the parameter × token proxy (estimated costs). |
| 4.9 | **"Tie" / "matches"** | **NEEDS WORDING** | No equivalence test (TOST) was registered. H15, Part B's secondary result, H18, M1–M3 and the InfiniteBench comparison show **failure to establish a difference**. Their CIs still allow differences of 3–4 pp either way (for example H15 allows −4.3). Use "no reliable difference" or "did not establish superiority", not "equivalent" or "as good as". A post-hoc TOST with a stated margin could be computed on CPU from the existing rows; label it post hoc if used. |
| 4.10 | Draft line: "On InfiniteBench, using 0.5B bidders reduced the estimated compute requirements without establishing a reliable accuracy decrease" | VERIFIED | Study 4 secondary: −1.6 [−4.6, +1.5]. |
| 4.11 | Draft: Chain of Agents "36.7 / +44.4" (3B workers) | VERIFIED, but superseded | Present the 14B result as the fair comparison. The draft does this. |

---

## 5. Oracle: what it supports

The **+1.5 pp** is **gold clues + reranker fill − dense retrieval + reranker** (the study 5 comparator): +1.5 [+0.3, +2.8].

**Controls (recomputed):**

| Comparison | Estimate [95% CI] | Note |
|---|---|---|
| gold_fill − rerank_all | +1.5 [+0.4, +2.6] | rerank_all uses the same fill source without the guaranteed clues, so it is the cleanest control |
| gold_fill − bids_only | +1.5 [−1.2, +4.1] | the CI includes 0 |
| gold_clues alone − dense + reranker | −12.7 [−17.4, −8.1] | gold clues average about 316 words at the 2k budget, so they are much shorter than the other inputs. This is a length confound as well as a lack of context. |

**Permitted:**
1. "Gold clue paragraphs alone were not sufficient (53.0%); they lack surrounding context or length."
2. "Guaranteeing every annotated clue added only about 1.5 pp over the best selectors at the same budget. So on DetectiveQA the selectors are close to the ceiling this oracle can measure."

**Not permitted:**
- "Reasoning is the bottleneck" (no reasoning manipulation was done).
- "Evidence selection doesn't matter".
- Using the clues + answer paragraph condition (72.9%) as an upper bound for selection, because the paragraph may state the answer.

The draft's oracle paragraph is **correct**. It names "the best selector", which should be "dense retrieval with reranking" to be precise.

---

## 6. Overleaf-ready folder (local: `~/Desktop/IDM-A3/overleaf/`)

All files were regenerated on 22 Dec 2026, 11:15 +07, after H18 (14 Dec) and the cost-figure update (22 Dec), unless noted. They
are current with every committed result.

| File | Size | Status vs the online draft (14 Dec PDF) |
|---|---|---|
| `figures/fig_market.pdf` | 34 KB | method overview. The draft's Fig. 1 may be its own drawing; compare. |
| `figures/fig_h1_retest.pdf` | 72 KB | matches the draft's Fig. 2 (H1 re-test) |
| `figures/fig_s5_budgets.pdf` | 23 KB | not in the draft; optional |
| `figures/fig_s5_evidence.pdf` | 21 KB | clue recall; not in the draft; recommended |
| `figures/fig_s5_oracle.pdf` | 23 KB | exploratory; optional |
| `figures/fig_s5_cost.pdf` | 30 KB | **includes the 0.5B-agent point (6) and the hybrid (10)**, updated 22 Dec; **replace** any older copy |
| `tables/numbers.tex` | 21 KB | **missing from Overleaf**: upload, then `\input{tables/numbers.tex}` in the preamble (needs `amsmath` for `\ensuremath`) |
| `tables/tab_results.tex` | 3 KB | **includes H17 and H18**: upload and use as the main results table (it replaces the draft's Table III; add the H1 row and the H2/H3 note in text) |
| `tables/tab_h1.tex` | 0.6 KB | matched-subset H1 table |
| `tables/tab_mabsp_s4.tex` | 0.5 KB | study 4 by budget |
| `tables/tab_mabsp_s5.tex` | 1.3 KB | **includes the Part B block**; upload or replace |
| `tables/tab_mabsp_s5c.tex` | 0.7 KB | Part C |
| `tables/tab_exploratory.tex` | 1.1 KB | exploratory rows, including the hybrid and 0.5B |
| `tables/tab_example_s5.tex` | 0.8 KB | optional real example |
| `FIGURES_AND_TABLES.md` | 22 Dec 11:15 | list of the above |
| `DRAFT_CHECK_13DEC.md` | 22 Dec 11:15 | items 1–36. **Corrections from this audit:** items 30, 32, 34 and 36 (sections 3 and 4) and item 31 (88–97%) |
| `MA-RA-ABSP_overleaf_summary.md` | 14 Dec 14:55 | includes H18 (11f). Section 9 doesn't yet mention the 22 Dec cost-figure change (minor). |
| `NEW_RUNS_13-14DEC.md` | 14 Dec 14:55 | includes H18 |
| `reports/*.md` | 22 Dec | full generated reports, including `confirm_hybrid_report.md` |
| `references.bib` | 22 Dec | 19 verified entries. DetectiveQA, bge-reranker-v2-m3, Mistral-Nemo and Phi-3.5 still need verified entries if cited (the draft cites DetectiveQA as an arXiv paper; verify it). |

**To upload or replace in the online project:** `numbers.tex`, `tab_results.tex`, `tab_mabsp_s5.tex`, `fig_s5_cost.pdf`. Recommended
additionally: `fig_s5_evidence.pdf` and `tab_exploratory.tex`. The draft's five inline tables can stay inline, but their numbers
should then be replaced with macros so they can't drift from the results.

---

## 7. Demonstrating without AWS

| Option | What it is | Status |
|---|---|---|
| **Tests** | `.venv/bin/python -m pytest -q -m "not model"`: 114 pass on CPU in about 30 s, using fake models | Verified 22 Dec |
| **Regenerate every paper number from cached results** | `.venv/bin/python -m maraabsp.experiments.paper_assets --check` ("23 generated files match the result files, 584 numbers"); `python -m maraabsp.experiments.confirm_hybrid report` and `explore_rr oracle_report` recompute bootstraps from raw rows in seconds | Verified. This is a **cached-output** demonstration: it shows the statistics are reproducible, not the inference. |
| **`scripts/demo.py --part 1`** | replays saved 7B decisions for one H1 policy case | cached output. Needs `data/confirm.jsonl`, which is not in git; build it with `python -m maraabsp.benchmark.build`. It demonstrates RQ1, **not the market**. |
| **`scripts/demo.py --part 2`** | live controller with Qwen2.5-1.5B on CPU/MPS | live inference, but of the phase 5 controller (H2), not the market |
| **Live market demo** | **does not exist.** A CPU demo is feasible: Qwen2.5-0.5B bidders plus a 1.5B decider on one short QuALITY article; models are downloaded from Hugging Face, no keys needed | optional new script (about 40 lines). The paper's 14B results can't be reproduced live on a laptop. Label any such demo "illustrative, small models". |

Install (`README.md` "Install"): Python 3.11+, `pip install -r requirements.lock`, `pip install -e . --no-deps`. Data access:
- QuALITY: downloaded by the code.
- InfiniteBench and DetectiveQA: downloaded from Hugging Face at pinned revisions or SHA-256.
- policy benchmark: generated by `benchmark.build`.
- `data/` is not in git, except the DetectiveQA manifest.

---

## 8. Repository state and the anonymous package

| Check | Result |
|---|---|
| HEAD vs `origin/main` | identical (`d55af9b`); working tree clean |
| Raw-result integrity | every raw file was committed once, or appended without changes to earlier rows (checked by exact-prefix comparison for `mabsp_study4/main.jsonl`, `coa.jsonl` and `mabsp_study5/main_a.jsonl`). No raw file is modified in the working tree. |
| Identity check (`.identity_patterns`) on tracked files | clean |
| Anonymous package | **Not required for the RMIT submission** as far as the repo shows: the draft itself carries the authors' names and the university. Your 1 Dec instruction was "the submission should be anonymous later", which matters for a **future paper**. If the code is shared with the lecturer, `scripts/make_submission.sh` (a history-free copy with AWS identifiers removed) is still advisable, because the git history contains AWS account details and the project profile name. Please check the assignment brief. Nothing was removed. |

---

## 9. Formulation vs implementation

| Element | Draft (Sections III.A–D) | Code | Match? |
|---|---|---|---|
| Bid | b_c = p(YES) / (p(YES) + p(NO)) ∈ [0, 1] | `feasibility_auction2.p_yes`: softmax over the two label log-probs | ✓ (no normalisation across chunks, as in the draft) |
| Relevance | r_i = BM25(s_i; q, O), k1 = 1.5, b = 0.75, document-wide statistics | `mabsp_study.bm25_scores`: a sentence is a document; IDF log(1 + (N − df + 0.5)/(df + 0.5)) ≥ 0; query = question + options as a **set** of lower-cased alphanumeric tokens (query term frequency ignored, no stemming or stop words) | ✓. Unstated details: set-valued query, no stemming |
| Density / value | d_i = b_c r_i; v_i = d_i w_i | same (`normalise=False` everywhere) | ✓ |
| Capacity | K_c = 0.5 Σ w_i | `cap * words(c)`, cap = 0.5 | ✓ |
| Allocation | decreasing d_i; take if it fits B and K_c, else skip; restore order | `mabsp_study2.sentence_market`: ties broken by index; keeps scanning after a skip | ✓ |
| Chunks | "approximately 400 words, sentence-aligned" | at most 400 words, except that one sentence over 400 words forms its own chunk (studies 1–3; studies 4–5 split such sentences) | ✓ |
| Prop. 1 (fractional optimum, polymatroid, Edmonds) | stated, with d ≥ 0 | d ≥ 0 holds (bids ∈ [0, 1], BM25 ≥ 0, reranker scores passed through a sigmoid in `market_rr`) | ✓ proof sound |
| "Single clearing price" | the draft correctly says the whole-sentence market is governed by greedy capacity, not a single price | `price` returned = density of the last sentence bought (descriptive only) | ✓ |
| Prop. 2 bound (1 − s/κ), κ = min(B, min_c K_c) | stated as meaningful when s < κ | **In practice the bound is likely weak or vacuous (not measured).** κ takes the minimum over all chunks, and a document's last chunk can be arbitrarily short, so one small chunk makes κ small and s/κ ≥ 1 is possible. Even with full chunks, K_c ≈ 200 words against long novel sentences (split pieces up to 400 words) makes s/κ large. Also, **a sentence longer than half its chunk can never be selected** (w_i > K_c). | **Flag:** keep the proposition (it is correct), but say the guarantee is weak or vacuous for realistic inputs, and rely on the **measured** gap: 99.3% of the LP optimum on average (5th percentile 97.7%, minimum 80.9%). That gap is measured on **study 3's QuALITY** only (`results/market_gap/summary.json`), not on novels. A per-chunk bound (excluding small chunks) would be the right refinement. |
| "No agent sees other chunks' text" | stated with document-wide BM25 statistics | true for bids; relevance uses document-wide IDF (the draft says so) | ✓ |

The numerical checks of both propositions (`tests/test_market_theory.py`, 400 random instances) pass.

**Can't be verified without extra work:** the share of DetectiveQA / InfiniteBench sentences with w_i > K_c, and the LP gap on novels.
Both are **CPU-only** computations (download the public data, run BM25 and the LP with the stored bids; no model inference, no AWS).
If you want a number instead of the qualitative caveat, I can run them.

---

## 10. Prioritised checklist

**NEEDS REPORT UPDATE (in priority order)**
1. Add **H18** (registered, not supported: +0.7 [−2.5, +3.8]) and change the scorecard to **11 of 16**, saying explicitly that H2/H3/H3b (earlier methods, not supported) and M1–M3 (mechanism checks) are counted separately.
2. Present the DetectiveQA hybrid as "not confirmed on a second benchmark". Remove "the highest observed selector score" or qualify it.
3. Add the InfiniteBench strong-retriever result: the market shows no reliable difference from dense + reranker (+0.0 [−3.6, +3.5]; corrected 23 Dec). Make clear that H13 is against **plain** dense retrieval.
4. Replace "tie", "matches" and "equivalent" with "no reliable difference" or "did not establish superiority" throughout (H15, Part B, H18, M1–M3).
5. Scope claims: Chain of Agents (novels, 14B workers); H5 (vs ABSP only); clue recall (bids, not the full market); Part B budget effect (the market with Mistral, not "weaker models"); token reduction 88–97%.
6. Proposition 2: add the caveat that the bound can be weak or vacuous for realistic inputs (κ is a minimum over chunks), and cite the measured 99.3% gap, which is on QuALITY.
7. Oracle: name the comparator (dense + reranker) and add the length confound for gold clues alone.
8. Note that H9/H10 are degenerate (τ = 0).
9. References: verify DetectiveQA, bge-reranker-v2-m3, Mistral-Nemo and Phi-3.5 before citing.

**NEEDS ASSET SYNCHRONISATION**
10. Upload `tables/numbers.tex`, `tables/tab_results.tex`, `tables/tab_mabsp_s5.tex` and `figures/fig_s5_cost.pdf` (replace any older copy). Optional: `fig_s5_evidence.pdf` and `tab_exploratory.tex`.

**NEEDS CODE FIX**
11. None for correctness. Optional: `scripts/demo_market.py`, a live CPU illustration with small models.

**NOT REQUIRED**
12. New experiments. Everything above is answered by committed rows.
13. The anonymous package for the RMIT report (named report); keep it for a future paper.
14. Changes to registered hypotheses or raw results.

---

## Compact authoritative result sheet

| Claim | Number | Source |
|---|---|---|
| Compression errors (ABSP, r = 0.2 / 0.4 / 0.6) | 43.3 / 32.3 / 27.7% | `tab_h1.tex` |
| Gold-clause repair (matched) vs placebo | 64.3 / 66.3 / 64.1 vs 16.3 / 14.7 / 9.0% | `tab_h1.tex` |
| Sentence market − BM25: QuALITY / InfiniteBench / DetectiveQA (Qwen) / DetectiveQA (Mistral + Phi) | +2.8 / +6.6 / +6.2 / +7.0 | H7, H12, H14, H17 |
| Market − middle truncation (InfiniteBench) | +26.9 [+21.0, +32.8] | H11 |
| Market − plain dense (InfiniteBench) | +3.8 [+0.9, +6.9] | H13 |
| Market − dense + reranker: DetectiveQA (Qwen) / DetectiveQA (Mistral) / InfiniteBench | −1.9 [−4.3, +0.7] / −1.1 [−3.6, +1.4] / +0.0 [−3.5, +3.6] | H15; Part B secondary; computed here |
| Market − LongLLMLingua (DetectiveQA) | +9.3 [+5.9, +12.8] | H16 |
| Market − Chain of Agents with 14B (30 / 62 q.) | +31.1 / +21.0 | Part C |
| Hybrid − dense + reranker: DetectiveQA (exploratory) / InfiniteBench (registered) | +1.7 [−0.2, +3.6] / +0.7 [−2.5, +3.8] | `explore_extra`; H18 |
| Mechanism M1 / M2 / M3 | −0.8 / −1.9 / −1.1 (no reliable difference) | study 5 |
| Clue recall: market / bids only / dense + reranker / BM25 | 29.1 / 36.3 / 32.8 / 15.4% | study 5 |
| Scorecard | 11 of 16 (H1, H4–H18); H2, H3, H3b not supported, reported separately | section 3 |
