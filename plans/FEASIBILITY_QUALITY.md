# Feasibility check 4: multi-agent ABSP on long documents (QuALITY) (written 2026-12-06, before any code or run)

A different direction, kept as a backup to the policy work. **Exploratory screening, not evidence.** No result from checks 2 or 3 had been seen.
Seen: an exploratory re-analysis of the H1 re-test rows (`results/explore/`), where agreement between compressors on a substantive answer
predicted whether compression kept the full-context decision (AUROC 0.82 to 0.84 at r = 0.4 to 0.6). But short policies are too short for
compression to save anything.

## Question
On long real documents, can agents that each read one part of the document, and share one word budget, keep the evidence for a decision
better than ABSP alone? And can their agreement tell when the compressed decision matches the full-document one?

## Data
QuALITY v1.0.1 (htmlstripped; articles of about 5,000 words; 4-option questions; source articles CC BY or Project Gutenberg or OANC licences;
downloaded at run time and checked by SHA-256). **Eval:** dev-split articles in file order, all of their questions, until at least 160
questions. **Sanity cases:** the first 10 questions of the train split (only to check that the code runs).

## Methods (budget: 20% of the article's words; decider Qwen2.5-7B-Instruct picks A, B, C or D by next-token probability)
- **Full article** (reference).
- **ABSP:** the published method (DistilGPT2, normalised scores, 480-token windows, query-agnostic).
- **Question-aware ABSP (single agent):** the same proxy, but each word is scored by the attention it receives from the question and options
  placed after its window.
- **Budget auction (multi-agent):** the article is split into chunks of about 400 words at sentence boundaries. One agent per chunk (Qwen2.5-3B)
  bids the probability that its chunk helps answer the question. Chunks are served in bid order; each gets up to half its words, chosen by
  question-aware ABSP, until the budget is used.
- **Extractive Chain of Agents (multi-agent):** the same chunks are read in order by 3B agents. Each sees the question, the options and the
  sentences chosen so far, and lists up to 5 numbered sentences from its chunk. Chosen sentences are kept, verbatim, until the budget is used.
- **BM25 sentence retrieval** (the question and options as the query) up to the budget (a simple strong baseline).

## Measures and screening criteria (eval questions)
Accuracy; agreement with the full-article answer; decider tokens; small-model tokens.
- **Q1:** the better multi-agent method is at least 10 points more accurate than ABSP.
- **Q2:** it is no more than 2 points less accurate than BM25.
- **Q3:** agreement between the two multi-agent methods predicts agreement with the full-article answer with AUROC of at least 0.75.
A direction is worth a plan only if Q1 and Q2 hold. Q3 tells us whether the "certified compression" idea is worth pursuing.

## Amendment 1 (2026-12-06, before any QuALITY result)
The first run (session 16) crashed while loading the data: `splitlines()` split JSON lines at a Unicode line separator inside an article. The loader now splits on newlines only. Nothing else changed.
