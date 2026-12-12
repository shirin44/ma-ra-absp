# MA-ABSP study 5: what the market adds, against stronger baselines, on new data (pre-registration)

**Status:** written on 8 December 2026, after studies 1 to 4 were complete. **Scope approved by the author on 8 December 2026: the
technical check, Part A and Part C.** Part B (second model family) is not approved and does not run unless the author approves it later.
**Registered** in the commit tagged `study5-registered`, made on 8 December 2026 after the technical check passed (section 9) and before any
model was run on DetectiveQA. Nothing below changes after this commit except through dated amendments.
**What was looked at in the new data:** only format and size (file list, field names, question and novel counts, words per novel, the label
distribution, one annotation record and the first lines of one novel). No method or model has been applied to it.

## 1. Why: the objections a reviewer will raise
Studies 1 to 4 support the market against ABSP, BM25, truncation and dense retrieval. Four objections remain:
1. **"It is LLM reranking, not a market."** In study 4 (secondary), whole chunks ranked by bid alone scored +2.5 [−0.4, +5.4] over the market.
   What do the per-chunk cap and the bid × relevance price add over sorting by an LLM's relevance judgement?
2. **Baselines.** Dense retrieval used bge-base with no reranker; LongLLMLingua, the closest question-aware compressor, was cited
   but not run; Chain of Agents used 3B workers, and on study 4's subset it barely beat the decider with no text at all.
3. **Generality.** Every model is a Qwen2.5 model; QuALITY and ∞Bench are the only real benchmarks.
4. **No evidence measure on real data.** "Critical clauses kept" exists only for the synthetic policies.

## 2. Data (never used before)
- **DetectiveQA, English** (Xu et al., 2024, arXiv 2409.02465; Apache-2.0). Hugging Face `Phospheneser/DetectiveQA`. The commit and the
  SHA-256 of every file are recorded at registration. The files are fetched at run time and are not stored in the repository.
  - 600 four-option questions on 62 detective novels: 154 written by annotators (23 novels) and 446 written with AI assistance and checked by
    annotators (62 novels).
  - Novels: 47,870 to 143,737 words (median 66,775). Paragraphs are numbered `[n]` in the text; the numbers are removed before any method
    sees the text.
  - **Gold evidence:** every question lists its clue paragraphs (`clue_position`, with `-1` meaning none) and the paragraph that reveals
    the answer (`answer_position`).
- **Items** (`build_items` in `src/maraabsp/experiments/mabsp_study5.py`): every question whose `answer` is one of A to D and whose four
  options are non-empty; option text is used as given, with leading and trailing spaces stripped. Excluded and counted:
  - a record whose `novel_id` differs from its file name (one file, `human_anno/149.json`, repeats novel 117's questions with other
    names: 5 questions);
  - a repeated question on the same novel, after the first (4 questions; annotator-written files come first).
  - Expected from the format check: 591 questions. Clue positions outside the novel are dropped (1 position).
- **Text:** the `[n]` numbers are removed; each paragraph is split into sentences as in studies 1 to 4 (with amendment 1's split of
  sentences over 400 words), so every sentence belongs to one paragraph.
- **Cluster:** the novel.
- **Memorisation:** most novels are by famous authors, and the English text is a translation (names are changed, e.g. "Polo"). The
  `none` method measures what the decider knows without text, and every primary difference is also reported on the questions `none`
  gets wrong (as in study 4).

## 3. Models
| Role | Family A (main) | Family B (generality, Part B) |
|---|---|---|
| Decider | Qwen2.5-14B-Instruct, bf16 | Mistral-Nemo-Instruct-2407 (12B, Apache-2.0) |
| Bidders | Qwen2.5-3B-Instruct | Phi-3.5-mini-instruct (3.8B, MIT) |
| Dense retriever | BAAI/bge-base-en-v1.5 (as in study 4) | the same |
| Reranker | BAAI/bge-reranker-v2-m3 (Apache-2.0) | the same |
| LongLLMLingua | `llmlingua` 0.2.2 (MIT), with Qwen2.5-3B-Instruct as its scoring model, for parity with the bidders. It runs in its own environment (`requirements_lll.lock`, transformers 4.46.3), because the package passes legacy cache tuples that transformers 4.57 and later refuse (tested 8 Dec) | not run |

All are open-weight and ungated (checked on Hugging Face, 8 Dec); the new models are pinned to their Hugging Face commits in the code.
The decider prompt is unchanged from studies 1 to 4.
- **Family B details:** the system instruction is placed at the start of the user turn (one rule for both models). Mistral-Nemo's
  tokenizer is loaded with `fix_mistral_regex=True`, as transformers advises. In all three new models the four letters and YES/NO
  are single tokens (checked).

## 4. Methods (Part A, family A)
**Budgets B:** 2,000, 4,000 and 8,000 words (about 1.4% to 17% of a novel). Evidence is shown in source order.

| Name | What it does | Objection |
|---|---|---|
| `market` (**the method**) | study 2's sentence market, unchanged (400-word chunks, 3B bids, density = bid × BM25, each chunk capped at 50%) | |
| `bids_only` | whole 400-word chunks in decreasing bid, until B (as in study 4) | 1 |
| `market_nocap` | `market` without the per-chunk cap | 1 |
| `llm_rerank` | the same 3B model and the same bid prompt applied to every sentence-aligned passage of about 100 words; passages in decreasing P(YES) until B. This is an LLM pointwise reranker with no price and no BM25 | 1 |
| `bm25` | top BM25 sentences until B (as in studies 1 to 4) | |
| `dense` | bge-base, 100-word passages, until B (as in study 4) | 2 |
| `dense_rerank` | bge-base top 200 passages, reranked by bge-reranker-v2-m3, until B: the standard retrieve-then-rerank pipeline | 2 |
| `longllmlingua` | LongLLMLingua's question-aware coarse-to-fine compression (`scripts/longllmlingua_compress.py`); documents = the 400-word chunks; the question = question + options. Settings from the package README's LongLLMLingua example (`rank_method="longllmlingua"`, `condition_in_question="after_condition"`, `dynamic_context_compression_ratio=0.3`, `condition_compare=True`, `context_budget="+100"`), except `reorder_context="original"`, so that, as for every method, evidence stays in source order. Target tokens = B × the novel's tokens per word; any output over B words is cut to B (counted) | 2 |
| `trunc_middle` | first B/2 and last B/2 words | |
| `none` | question and options only | |

## 5. Tests (paired cluster bootstrap by novel, 10,000 resamples, seed 20261210; accuracy pooled over the three budgets)
**Primary family P (Holm, α = 0.05, one-sided):**
- **H14:** `market` − `bm25` > 0: replicates H7/H12 on a new benchmark.
- **H15:** `market` − `dense_rerank` > 0: beats a standard retrieve-and-rerank pipeline.
- **H16:** `market` − `longllmlingua` > 0: beats the closest question-aware compressor.

**Mechanism family M (Holm, α = 0.05, two-sided; each outcome has a stated reading):**
- **M1:** `market` − `llm_rerank`.
  - Market better: combining a chunk-level bid with sentence relevance beats the same LLM judging finer passages.
  - No difference: the market matches a reranker at lower cost (in the technical check, bidding read about 0.6× the tokens of reranking every passage).
  - Reranker better: the agents' value lies in their relevance judgement, not the price.
- **M2:** `market` − `bids_only`: does pricing sentences inside a chunk matter? This replicates study 4's secondary result as a test.
- **M3:** `market` − `market_nocap`: does the cap, the market's only constraint beyond the budget, matter?

**Evidence (secondary, no claims, but every extractive method is reported):**
- **Clue recall:** the share of a question's valid clue paragraphs with at least half their words in the evidence (`clue_cover`); averaged over budgets per question, over questions with at least one clue.
  - Extractive methods only; LongLLMLingua is token-level and is excluded.
- **Answer-paragraph kept:** whether the paragraph that reveals the answer is in the evidence.
- `market` − `bm25` and `market` − `dense_rerank` on clue recall.
- Accuracy by clue recall: none, part or all of the clues kept.

**Other secondary:** results per budget, human-written vs AI-assisted questions, results on the questions `none` gets wrong, and costs (tokens per role and the parameters × tokens proxy).

**Power:** with 62 novels and 600 questions, a pooled difference of about 4 points is the smallest that can be detected reliably. This is stated now, so a non-significant result is not read as "no effect".

## 6. Part B: a second model family (generality)
- On the same items and budgets, family B runs `market`, `bm25`, `dense_rerank` and `none`.
- **H17** (its own family, α = 0.05, one-sided): `market` − `bm25` > 0 with Mistral-Nemo deciding and Phi-3.5-mini bidding.
- Secondary: `market` − `dense_rerank` with family B.

## 7. Part C: baseline corrections and cost reference (no claims)
- **Fair Chain of Agents:** Qwen2.5-14B as both workers and manager, the same model throughout as in its paper, with 6,000-word chunks and 256-token notes. It runs on:
  - study 4's 30-question subset (the same IDs), reported next to study 4's 3B-worker result; study 4's registered results are unchanged.
  - DetectiveQA: the first question of each novel (62).
- **Reading everything:** Qwen2.5-7B-Instruct-1M reads the whole novel (DetectiveQA, all questions; each novel's text is cached once and reused for its questions). The same 7B-1M model also reads `market` and `bm25` evidence at each budget, so the comparison uses the same decider. This gives the accuracy–compute frontier.
- **Study 4 cap ablation, post hoc:** `market_nocap` on study 4's stored bids (decider only), labelled exploratory because study 4's results
  are known. The stored bids are rounded to 4 decimals, so the capped market is re-run from them (`market_r`), and its agreement with
  study 4's stored `market` decisions is reported as a reproduction check.
- **How the 7B-1M model reads a whole novel:** the full prompt is tokenized once; the tokens before the question (less a margin of 8) are
  prefilled in 16,384-token steps and cached once per novel, then each question's remaining tokens are run on that cache, which is
  cropped back afterwards. On a small model this gave log-probabilities identical to a direct read (checked 8 Dec).

## 8. What would count as success
- **H14 to H16 supported:** the market beats lexical retrieval, a standard reranking pipeline and the closest compressor on a third benchmark.
- **M1:** whichever way it goes, the paper can say exactly what the agents contribute. A "no difference" result is still a cost argument.
- **H17 supported:** the result is not specific to Qwen.
- Every outcome is reported, including failures.

## 9. Run rules and estimated cost
- **Debug session first** (stage `mabsp5dbg`, technical check only, about 45 minutes, about $1.50):
  - It uses two QuALITY train articles concatenated, which were already used.
  - It checks the LongLLMLingua settings, Phi-3.5 and Mistral-Nemo YES/letter log-probabilities, the 7B-1M cached prefill, memory and speed.
  - It never touches DetectiveQA, and its rows are not analysed.
- **Main sessions (resumable; a restart skips finished items):**

| Stage | Work | Estimate (g6e.xlarge, $1.861/h) |
|---|---|---|
| `mabsp5a` | Part A, 600 questions, 10 methods × 3 budgets (study 4 measured 44 s per question with 6 methods; here about 70 s) | about 12 h, about $22 |
| `mabsp5b` | Part B, family B | about 4 h, about $8 |
| `mabsp5c` | Chain of Agents 14B (30 + 62 questions), 7B-1M full reading, study 4 no-cap ablation | about 6 h, about $11 |
| **Total** | | **about 22 h of GPU time, about $43** (about $50 if only g6e.2xlarge is available) |

- **Technical check: passed** (session 29, 8 Dec, 09:10 to 09:23 UTC, g6e.4xlarge, about $1.20; rows in `results/mabsp_study5_debug/`, not
  analysed). Session 28 had failed in setup (no `tokenizers` 0.20.3 package for Python 3.14), fixed by pinning 0.20.4. The check found:
  - the decision models' top next tokens are the answer letters, and the bidders' are YES/NO, for both families;
  - LongLLMLingua's output is close to its target (e.g. 2,591 tokens for 2,000 words); 2 of 6 outputs were over B words and were cut;
  - every method stays within its budget, and decision prompts are at most about 10,600 tokens (the guard is 16,000);
  - about 77 s per question for Part A (27 s LongLLMLingua, 50 s the rest), so about 12.6 h for 591 questions;
  - the 7B-1M reader prefilled about 86,000 tokens once per novel and answered a second question in 4 s;
  - Chain of Agents with 14B: 8 of 11 notes reached the 256-token note limit. The limit stays at 256, as in study 4, so that only the
    model changes; the share of capped notes is reported.
- **Session tag:** each session uses the results folder's name as its tag (`mabsp_study5`), which the collector needs.
- **Stages and limits:** `mabsp5dbg` (`JOB_MAX=90m`), `mabsp5a` (`JOB_MAX=840m`, `MAX_MIN=860`), `mabsp5b` (`JOB_MAX=330m`), `mabsp5c` (`JOB_MAX=480m`, `MAX_MIN=500`); each
  resumes after a restart. Part C needs Part A's committed rows.
- **Analysis code:** `src/maraabsp/experiments/mabsp5_report.py`, written and tested before any DetectiveQA row exists.
- **Order of work:** raw rows are committed before any report script runs. `mabsp5a` is reported first, because its tests do not depend on B or C.

## 10. Decisions for the author before registration
1. **Budget:** about $43 in total. Part A alone is about $22.
2. **Scope:** run Part A only, or A + C (the Chain of Agents fix is the one a reviewer will ask about), or everything?
3. **Second family:** Mistral-Nemo-12B + Phi-3.5-mini are ungated alternatives. Llama-3.1 and Gemma-2 need an accepted license and a token on Hugging Face, which the rules exclude.

## 11. Amendments (dated; written before any Part A row was read)

### Amendment 1 (12 Dec 2026, UTC+7): finishing Part A, the item count, and Part C's limits
Approved by the author on 12 Dec 2026 ("write the amendment, then run the 49 missing Part A questions"). No Part A row had been read
when this was written: the rows were committed unread (commit 073747b), and only their `id` fields were used to find the missing questions.

**What happened.** The Part A session (8 Dec, g6e.4xlarge) reached its 14 h limit (`JOB_MAX=840m`, rc 124) after 545 of 594 questions.
LongLLMLingua compressed all 594 questions first (4 h 40 min, about 28 s each); the questions then took about 61 s each, against the
50 s measured in the technical check. The Mac was asleep when the instance finished, so the results were fetched from its main disk
afterwards (about $0.30). The 49 missing questions are the last in the run order: all from the AI-assisted annotations (`a`), on
novels 151, 198, 203, 209, 219, 241 and 252. Every one of those novels also has finished questions.

**Change 1: restart compresses only the missing questions** (`lll_todo` in `mabsp_study5.py`, tested). A restart passes LongLLMLingua
only the questions without a Part A row, and writes their hashes to `lll_resume.jsonl`; `lll.jsonl` (the first session's 1,782
hashes, one per question and budget) is left unchanged. Each compression depends only on its question, its novel's chunks and the
budget (the tokens-per-word ratio is computed from the whole novel), so this changes no input; it saves about 4.5 h of recompression.
The compressed texts themselves were on the instance's temporary disk and are gone.

**Reproducibility check (descriptive, added to `mabsp5_report.py`):** the report states how many of the 147 recompressed
(question, budget) texts have the same SHA-256 as in the first session. If some differ (GPU arithmetic is not always bit-exact), the
restart's texts are the ones the decider read for those questions, and the number that differ is reported; no test changes.

**Note: 594 questions, not 591.** The code applies the rules of section 2 exactly: 600 questions in the files, 5 excluded because
`human_anno/149.json`'s `novel_id` differs from its file name, and 1 repeated question (`128-a1`). The "expected 591" in section 2
double-counted 3 questions of `149.json` that repeat novel 117's questions (they were counted both as wrong `novel_id` and as repeats).
No rule changes; all 594 items are analysed.

**Change 2: run limits and the cost cap.** The author set a hard cap of **$35 for the rest of study 5** (after the $48 spent up to
12 Dec), and asked that Part C run only if it can finish at least 2 days before the report deadline (17 Jan 2027).
- Part A restart: `JOB_MAX=120m`, `MAX_MIN=140` (worst case about $7 on g6e.4xlarge).
- Part C, re-estimated from measured speeds and real novel lengths: Chain of Agents 14B about 1,450 worker calls (3.6 to 6 h),
  7B-1M reading 2 to 3 h, the study 4 no-cap decisions about 0.5 h: **7 to 10 h**, not the 6 h in section 9. Its limits are set per
  instance type so that the worst case stays within what is left of the cap, keeping $1 back for a fetch: `MAX_MIN` =
  min(680, budget left / hourly rate), `JOB_MAX` = `MAX_MIN` − 20.
- If Part C stops at its limit before finishing, it is **not** restarted when that would exceed the cap: the report covers the rows that
  exist, and states which parts are incomplete. Part C makes no claims (section 7).
- Part B stays unapproved.
