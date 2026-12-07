# MA-ABSP study 4: documents too long for the decider (pre-registered)

Written on 7 December 2026, after studies 1 to 3 were complete, and **before any model was run on the data named here**.
Only the data's format and size were looked at (field names, number of rows, words per novel). No method has been applied to it.

## 1. Why
In studies 1 to 3 the whole QuALITY article (about 5,000 tokens) fits in the decider's context, and the full article was the most
accurate option (77.2 in study 2, 73.2 in study 3). The sentence market (MA-ABSP-S) beat BM25 there (+2.8 and +1.3), but compression
was not needed.

The market's design targets a different setting: a document **far longer than the decider can read**, and a decider far more expensive than the
bidders. There, every agent reads one part, no agent reads everything, and one price allocates a small budget across hundreds of parts.
With hundreds of chunks, lexical matches spread across the whole book (character names recur everywhere). The agents' bids act as
a chunk-level filter that BM25 alone does not have.

**Question:** when the document is about 7 to 280 times longer than the evidence budget, does the sentence market beat the standard ways
of fitting a long document into a short context?

## 2. Data (never used before)
- **InfiniteBench (∞Bench) En.MC** (`longbook_choice_eng.jsonl`, Zhang et al., ACL 2024; Apache-2.0)
  - Hugging Face `xinrongzhang2022/InfiniteBench`, commit `90f0394333616266d9fe85824ceaf505093cbaa5`, SHA-256 `d2e646822a3d40dc329e57894d81cf9c527503e963ba06567c3eaaccf78f87fe` (equal to the file's Hugging Face LFS oid; checked).
  - 229 multiple-choice questions (four options) about long novels, averaging 184K tokens.
  - Character names in the novels are replaced (visible in the data).
- **Items:**
  - Every row whose `answer` is exactly one of its `options` is used.
  - Rows that fail this are excluded and counted.
  - The gold label is the index of the answer in `options`.
- **Cluster:** the novel, identified by the SHA-256 of `context`.
- **Format check (no model run):** 229 rows, none excluded, 58 novels; 55,395 to 560,303 words per novel (median 115,720) with the study's sentence splitter.

The file is fetched at run time and checked against the SHA-256 above. It is not stored in the repository.

## 3. Models
| Role | Model | Notes |
|---|---|---|
| Decider | Qwen2.5-14B-Instruct, bf16 | larger than in studies 1 to 3: the setting is an expensive decider |
| Bidders (main) | Qwen2.5-3B-Instruct | as in studies 2 and 3 |
| Bidders (cheap) | Qwen2.5-0.5B-Instruct | cost variant |
| Dense retriever | BAAI/bge-base-en-v1.5 (MIT) | query instruction `Represent this sentence for searching relevant passages: `, from its model card |

The decider prompt is unchanged from studies 1 to 3: the QuALITY answer prompt, answering one letter, with option log-probabilities.

## 4. Methods
**Evidence budgets B:** 2,000, 4,000 and 8,000 words (about 0.4% to 14% of a novel). Every method's evidence is rendered in source order.

| Name | What it does |
|---|---|
| `market` (**the method**, MA-ABSP-S) | Study 2's sentence market, unchanged: 400-word chunk agents (3B) bid P(YES); sentence density = bid × BM25(question + options); greedy clearing with each chunk capped at 50% of its words |
| `market_05b` | the same with 0.5B bidders |
| `trunc_middle` | the first B/2 and the last B/2 words; the truncation ∞Bench uses for inputs over a model's context (`truncate_input(..., manner="middle")` in its code) |
| `bm25` | the top sentences by BM25(question + options) until B (as in studies 1 to 3) |
| `dense` | standard dense retrieval: sentence-aligned passages of about 100 words, ranked by bge cosine similarity to the question and options, until B |
| `bids_only` | ablation: whole 400-word chunks in decreasing 3B bid, until B |
| `none` | the question and options with no text: measures how much the decider knows the novel from memory |
| `chain_of_agents` | Chain of Agents (Zhang et al., NeurIPS 2024), study 1's implementation, with 3B workers, 6,000-word chunks and 256-token notes. No budget: the decider reads the last note. **Subset only** (see 6) |

## 5. Tests (paired cluster bootstrap by novel, 10,000 resamples, seed 20261209; accuracy pooled over the three budgets)
**Primary family, Holm at α = 0.05, one-sided bootstrap p:**
- **H11:** `market` − `trunc_middle` > 0. The market beats the standard truncation.
- **H12:** `market` − `bm25` > 0. The agents' bids add to lexical retrieval when the document is very long.
- **H13:** `market` − `dense` > 0. The market beats standard dense retrieval.

**Power:** with 58 novels, the smallest reliably detectable pooled difference is roughly 5 points. Smaller real effects may not
reach significance. This is stated now, so that a non-significant result is not read as evidence of no effect.

**Secondary (no claims):**
- `market_05b` − `market` and `market_05b` − `bm25` (cheap bidders)
- `bids_only` − `market` (does sentence scoring inside a chunk matter?)
- `none` (memorisation level). The differences are also reported on the questions that `none` gets wrong.
- per-budget results
- results by novel length (thirds)
- `chain_of_agents` against `market` on its subset
- **costs:**
  - tokens read by bidders and by the decider
  - a compute proxy (parameters × tokens read) for each method, compared with a 14B decider reading the whole novel

## 6. Run rules
- **Debug session first (technical check only, stage `mabsp4dbg`):**
  - It uses already-used QuALITY train articles, concatenated to about 60,000 words, and never touches ∞Bench questions.
  - It checks memory, speed and finite log-probabilities.
  - Its rows are written to `results/mabsp_study4_debug` and are not analysed.
- **Main session:** stage `mabsp4` (`JOB_MAX=420m`, `MAX_MIN=440`).
  - **Order:** all questions with the main methods (one row per question, saved as it finishes), then `chain_of_agents` on the subset.
  - **The subset:** the first question (in file order) of each novel, in the order of the novels' SHA-256, **at most 30**. No new subset item starts after 380 minutes from the start of the run (`COA_DEADLINE_MIN`), so its size is whatever finishes by then. Both limits are fixed now and recorded in the meta.
  - A restart skips finished items.
- **Order of work:** the raw rows are committed before `python -m maraabsp.experiments.mabsp4_report` is run.
- **Estimated cost:**
  - main methods: about 65 s per question, so about 4 hours
  - `chain_of_agents`: about 4.5 minutes per question, about 2 hours
  - in total about 7 hours on g6e.xlarge, about $13, plus about $1.50 for the debug session

## 7. What would count as success
- **H11 and H12 supported:** the multi-agent market is the best way tested to fit a novel into a small decider budget, beyond lexical retrieval.
- **H11 supported but not H12:** compression by selection works, but the agents add nothing over BM25 at this length. This is reported as such.

## 8. Amendment 1 (2026-12-07, before any study 4 row was read)
- **What happened:** session 24 stopped at question 166 of 229. That novel's text contains a "sentence" of 12,913 words (unpunctuated text that the sentence splitter could not divide), so a 400-word chunk could not be formed and the 3B bidder's prompt was 12,299 tokens, over its limit. The code refuses to truncate silently, so the run stopped. The 165 finished rows were committed unread (`results/mabsp_study4_crashed/`, with the log).
- **Change:** a sentence longer than one chunk (400 words) is split into consecutive pieces of at most 400 words (`split_long`, tested). Only the sentence splitter's output changes, for every method alike.
- **Which questions it affects:** only the four questions of that one novel; it is the only novel with a sentence over 400 words. For the 165 finished questions the inputs are identical (checked: same sentences and chunks), so those rows stand, and the run resumes from question 166 under the rule in section 6 ("a restart skips finished items"). The meta file records the code version of the resumed part.
- **Chain of Agents subset:** unchanged (the same planned IDs; the affected novel is in it). The 380-minute limit counts from the start of the resumed run; at about 4.5 minutes per item it does not bind.
- **Nothing else changes:** data, models, methods, budgets, hypotheses and tests are as pre-registered.

## 9. Amendment 2 (2026-12-07, after the main rows were analysed; concerns only the secondary Chain of Agents subset)
- **What happened:** the resumed run finished all 229 questions, then stopped at Chain of Agents item 21 of 30: one 6,000-word worker prompt was 12,073 tokens, over the 12,000-token guard on the 3B and 0.5B models. The guard only refuses over-long prompts; it does not change any output. All rows were committed unread (session 25).
- **Change:** the guard on the 3B and 0.5B models is raised to 16,000 tokens (both models accept 32,768). No finished row changes, because every finished prompt was under 12,000 tokens.
- **What runs:** only the remaining Chain of Agents items (21 to 30 of the planned IDs, in the planned order); the main rows are complete and are skipped. H11 to H13 do not involve Chain of Agents, and their analysis (already run) is unaffected.
- **Why it is not a deadline stop:** section 6 sets the subset's size by the 380-minute limit, which was not reached (the subset stopped at about 85 minutes). Completing the planned 30 keeps to that rule.
