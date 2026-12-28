# Check of the Overleaf draft (IDM_A3.pdf, 9 pages, downloaded 13 Dec 2026; sections F and G added 22 Dec; section H supersedes items 30, 31, 32, 34 and 36)

Method: every number in the draft (178, references excluded) was matched by script against the generated results
(`assets/generated/`, every study's `REPORT.md` / `summary.json`, this folder's summary). All matched except the two noted
below. Claims were then read against the reports, including study 5, which the draft does not yet include.

**Verdict:** the studies 1 to 4 numbers are correct. The draft is now **out of date on its claims**: study 5 (final) tests
several things the draft calls untested or future work, and some of its results go against the draft's wording.

## A. Must change: claims that study 5 contradicts or changes

1. **"Four pre-registered evaluations" / "four further studies" / "All four studies are complete"** (research statement,
   introduction, contributions, VI.F, discussion, conclusion). There are now **five** MA-ABSP studies. Add study 5 to
   every one of these places.
2. **"Outperformed retrieval baselines on novels"** (research statement, abstract, conclusion). On DetectiveQA (594
   questions) the market **did not** beat dense retrieval with a cross-encoder reranker (H15: −1.9 [−4.3, +0.7], not
   supported). Plain dense retrieval also scored higher (65.5 against 63.9). It did beat BM25 (H14 +6.2 [+3.5, +9.1]) and
   LongLLMLingua (H16 +9.3 [+5.9, +12.8]). Narrow the claim: it beats lexical retrieval and prompt compression, and it
   matches but doesn't beat strong dense retrieval with reranking.
3. **Chain of Agents: 81.1 against 36.7, +44.4** (VI.E, discussion). A reviewer will say CoA was given weaker workers.
   Study 5 Part C reran it with the 14B model throughout: CoA rose to 50.0. The market still leads by +31.1 [+14.4, +48.9]
   (30 questions), and by +21.0 [+8.1, +33.9] on 62 DetectiveQA questions. Report both, and present the 14B result as the
   fair comparison.
4. **"Chunk bids alone scored slightly above… motivates future study"** and **"Future work: a planned bids-only method"**
   (discussion). This is now tested: market − bids only (M2) is −1.9 [−4.3, +0.6], no reliable difference. Market − the
   same 3B model as a plain reranker (M1) is −0.8 [−3.3, +1.8], also no difference. State this as a finding: the clearing
   step adds no measurable accuracy over the agents' scores. The supported contribution is agent-scored, whole-sentence
   selection under a budget, which no single model has to read whole.
5. **The cap** (Fig. 2, Algorithm 1, V.C "keeps one chunk from taking the whole budget", the closing remark on
   Proposition 2). There is no evidence the cap helps. M3 (market − no cap) is −1.1 [−2.6, +0.4], no difference. On
   study 4's questions, removing the cap was slightly better: +2.3 [+0.1, +4.7], exploratory. Keep the cap as part of the
   method and the theory, but present it as a design choice, not a benefit.
6. **"Future work should test … additional retrieval configurations"** (discussion) and **"the dense-retrieval comparison uses
   one retriever configuration"** (limitations). Study 5 added a cross-encoder reranker (bge-reranker-v2-m3) and
   LongLLMLingua. Update both sentences. **Update 14 Dec:** Part B has now run (item 25), so "other model families" is no longer future work.
7. **Full-context comparison on long documents:** missing. In study 5 Part C, Qwen2.5-7B-Instruct-1M reading the whole novel
   scored 62.8, against 58.0 reading the market's evidence: −4.8 [−8.1, −1.6]. It read about 88,700 tokens per question,
   against a budget of 2,000 to 8,000 words. This belongs with the cost discussion: the market is a much cheaper
   approximation to reading everything, not a better one. The draft already says "full context remains more accurate on
   QuALITY"; extend that to novels.
8. **New result to add:** the share of gold evidence kept. DetectiveQA has gold clue paragraphs. Clue recall was market
   29.1% against BM25 15.4% (+13.6 [+11.5, +15.8]) and dense with reranker 32.8% (−3.7 [−5.6, −1.8]). This is the first
   measurement on real data of whether decision-critical evidence survives, and it links directly to RQ1.

All study 5 numbers: `reports/study5_report.md` and section 11 of `MA-RA-ABSP_overleaf_summary.md`.

## B. Must fix: inconsistencies inside the draft

9. **H1 fix rates use two denominators.** The text, abstract and Table I give oracle 63.8 / 64.9 / 61.4 and non-gold
   placebo 16.2 / 14.4 / 8.4, computed over **all** compression errors (130 / 97 / 83). I recomputed these from the raw
   rows and they are correct. But **Fig. 3b** and the generated `tables/tab_h1.tex` use the **matched** subset
   (129 / 95 / 78): oracle 64.3 / 66.3 / 64.1, placebo 16.3 / 14.7 / 9.0. **Table I** mixes the two in one table: placebo
   on all errors, same-size placebo on the matched subset. A reader will see 63.8 in the text and 64 in the figure. Pick one
   (I suggest the matched subset, so all three repair rates share one denominator) and use it everywhere. Also, the
   all-errors numbers are not in `numbers.tex`, so they were typed by hand.
10. **Study 2: "+4.7 over the same question-aware scorer without agent bids… isolates the contribution of chunk-agent bids."**
    That +4.7 (H8) is for the **bid × question-aware-ABSP** variant, not the final bid × BM25 method described in the
    sentence before. For the final method, the same scorer without bids is BM25 sentences: +2.8 (H7). Say which variant
    the +4.7 belongs to.
11. **Budget definition** (IV): "B = ⌊rn⌋, evaluated at r = 10%, 20%, 30%" covers studies 1 to 3 only. Studies 4 and 5 use
    fixed budgets of 2,000 / 4,000 / 8,000 words. Also fix the typo "and30%".
12. **IV.C: "The registered QuALITY evaluation covers 531 questions from 31 unseen articles."** That is study 1 only;
    studies 2 and 3 used 1,318 and 1,667 questions. Say "study 1" or list all of them.
13. **Who authored the benchmark:** IV.B says it "was authored by one researcher", while the limitations say it "was
    developed with assistance from an AI system". Both can be true, but say it once, consistently.
14. **Appendix IX.B** describes the word market ("bidders … propose words", a two-round variant) as "the reported one-round
    market". Label it as study 1's design, since the final method trades sentences.
15. **V intro: "(Section VI shows this directly)"**, about attention measuring centrality rather than decision value. No
    result in VI shows this directly. The closest is study 1's critical clauses kept (ABSP 14.8% against 30.5%). Point to
    that, or remove the reference.

## C. References

16. **[11] Active RAG, [12] Adaptive-RAG and [13] Self-RAG are not in the verified bibliography** (`references.bib`, 19
    entries). Check them before submitting, or drop them.
17. **[2] doesn't match the verified entry.** The draft gives "Lost in compaction: Evaluating side-constraint loss under
    context compaction", by Z. Wang, Y. Zhang, D. Lee and Y. Yang. The bib has "Lost in Context Compaction: When LLM
    Systems Drop Side Constraints", by Wang, Zhang, Lee, **Baracaldo** and Yang. Use the bib entry.
18. **[1]:** the bib has the EMNLP 2026 Industry Track version (pp. 3870–3887); the draft cites the arXiv preprint. Prefer the
    published version.
19. **[15] C-Pack:** the draft cites the 2023 arXiv version with a different title. The bib has the SIGIR 2024 paper. Also
    say the dense retriever is bge-base-en-v1.5.
20. **Missing citations:** Qwen2.5 Technical Report (`qwen2024technical`, already in the bib; most models are Qwen2.5; Part B also used Mistral-Nemo-Instruct-2407 and Phi-3.5-mini-instruct, which need verified citations too),
    and "Lost in the Middle" (`liu2024lost`, in the bib; relevant to the middle-truncation baseline). Study 5 also needs
    **DetectiveQA** and **bge-reranker-v2-m3**. Neither is in the bib yet, and both must be verified before citing.

## D. Optional (strengthens the paper)

21. (Superseded 14 Dec.) The post-hoc figures were dropped from `figures/` when it was trimmed to six; `fig_s5_cost` now covers the cost
    point. They can be regenerated from `posthoc_compression` if you want them in an appendix.
22. Add a study 5 amendment paragraph to the appendix: 594 not 591 questions; Part A was restarted for 49 questions; the
    LongLLMLingua compressions were byte-identical on the restart. Also update IX.F (chronology) with study 5.
23. Research question 2 says "over ABSP and simple retrieval". With study 5 it can become "over compression, retrieval and
    multi-agent baselines", with the honest qualifier from item 2.

## E. Added after the exploratory run (13 Dec, afternoon)

24. The market with reranker scores reached parity with dense retrieval + reranking, not a win (summary section 11b). If you
    report it, label it exploratory. Two descriptive findings from it are worth a sentence each: the agents' bids keep the most
    gold clues, and the cap costs accuracy at large budgets (this supports item 5).

## F. Added 22 Dec: results the 13 Dec draft predates

Numbers below are pulled from the result files by script; each has a macro in `tables/numbers.tex` where named.

25. **Study 5 Part B: second model family (registered, H17 supported).** With a Mistral-Nemo 12B decider and Phi-3.5-mini agents,
    market 55.3% against BM25 48.3%: H17 = +7.0 [+4.8, +9.3] (`\SfiveBHseventeen`). Against dense + reranker it ties:
    -1.1 [-3.6, +1.4] (`\SfiveBRerank`). Delete every sentence that says Part B was not run or that all models are
    Qwen (limitations, item 6, item 20). Rows: Part B block in `tab_mabsp_s5`; H17 row in `tab_results`.
26. **H18: registered hybrid check on fresh data (not supported).** On study 4's 229 InfiniteBench questions the hybrid scored
    78.9% against dense + reranker 78.2%: H18 = +0.7 [-2.5, +3.8] (`\HybridHeighteen`).
    Study 4's market scored 78.2% there, so **the market ties dense + reranker on both novel benchmarks**. Add H18 to
    the results table (it is in `tab_results`) and present the hybrid as "promising on DetectiveQA, not confirmed on a second benchmark".
27. **Exploratory subsection (label all of it exploratory; designed after study 5 on the same questions).** `tab_exploratory`, `fig_s5_oracle`.
    - Market with reranker relevance 65.3% vs dense + reranker 65.8%: parity.
    - Gold-evidence oracle: clues alone 53.0% (the clue sentences lack context); clues + reranker fill 67.3%, only
      +1.5 [+0.3, +2.8] over dense + reranker, so the selectors are close to the measurable ceiling. Clues + answer paragraph
      (72.9%) only separately: it may state the answer. Safe wording: "selectors are near the ceiling we can measure", not
      "reasoning is the only bottleneck".
    - Hybrid 67.5% on DetectiveQA (+1.7 [-0.2, +3.6] vs dense + reranker), then item 26.
    - 0.5B agents: with reranker relevance 65.1% (-0.2 [-2.6, +2.2] vs 3B agents); with BM25 relevance
      60.1% (-3.8 [-6.1, -1.6] vs the 3B market).
28. **Cost (updated `fig_s5_cost`, 22 Dec).** The figure now includes the 0.5B-agent market (point 6) and the hybrid (point 10). On the
    compute proxy, the 0.5B-agent market with reranker relevance needs about 0.55× the 3B market's compute at slightly higher accuracy;
    dense + reranker needs about 0.30×, so it stays the cheapest strong method (0.5B market ≈ 1.8× dense + reranker). Wording: smaller
    agents narrow the gap but do not close it. The cross-encoder and dense costs are estimates (figure footnote).

## G. Added 22 Dec: six points that strengthen the paper (all from registered results)

29. **Chain of Agents is the multi-agent baseline: put Part C in the main results** (item 3 has the numbers). It is the strongest result
    against another multi-agent method.
30. **Bridge RQ1 to the method with H5:** the word market kept +9.4 [+4.4, +14.4] points more critical clauses than ABSP (`\SoneHfive`),
    the compressor that caused the RQ1 errors. Claim "keeps more decision-critical clauses", not "prevents the errors".
31. **Selection can beat reading everything:** on the policies, the decider scored 52.0% with the full document and 59.4% with the market's
    selection (`\StwoAccPFull`, `\StwoAccPMarket`). On DetectiveQA the 7B-1M model reading the whole novel was only 4.8 points above the
    same model on the market's 2,000–8,000 words (item 7): over 90% fewer words for about 5 points.
32. **Scorecard sentence:** 11 of the 16 registered tests are supported (H4–H18 plus the credit test; not supported: H6, H9, H10, H15, H18).
    Stating this up front, with the failures listed, makes the paper read as rigorous.
33. **Clue recall (evidence-level):** the agents' bids alone keep the most gold clues of any method (36.3% vs 32.8% for dense + reranker;
    `\SfiveClueBids`, `\SfiveClueRerank`). Even where accuracy ties, the agents find more annotated evidence; with item 27's oracle, this
    explains why accuracy stops improving (the decision model, not the evidence, limits it).
34. **Tight budgets help the weaker model:** in Part B the market scored 59.1% at 2,000 words and 52.0% at 8,000.
    Budgeted selection matters more for smaller-context models.
35. **InfiniteBench vs middle truncation** (H11, `\SfourHeleven`): +26.9 [+21.0, +32.8]. The clearest evidence that naive compression
    loses the answer; use it next to RQ1.
36. **Suggested final claim** (every part backed by a registered test): agent-scored, question-aware selection keeps more
    decision-critical evidence and beats lexical retrieval, LongLLMLingua and Chain of Agents across three benchmarks and two model
    families; it matches dense retrieval with a cross-encoder reranker on both novel benchmarks, and neither the full market nor a
    market + reranker hybrid reliably exceeds it. Exploratory runs and the acquisition-controller / Decide-Challenge results go in a
    separate subsection or appendix.

## H. 22 Dec, after the audit (`AUDIT_22DEC.md`): corrections and new items

**These supersede the items named. Where H and an earlier item disagree, follow H.**

37. **Supersedes item 32 (scorecard).** Use **11 of 16** registered primary hypotheses supported: H1 and H4–H18
    (macros `\ScoreSupported`, `\ScoreTotal`). The five not supported are H6, H9, H10, H15 and H18. Say explicitly that H2, H3 and H3b tested
    earlier methods and were not supported, and that M1–M3 are mechanism checks. Both are reported separately. Counting every registered
    H test gives 11 of 19 (`\ScoreAllRegistered`). The draft's "11 of 15" was correct before H18.
38. **Supersedes item 30 (H5 bridge).** H5 compares the word market with **ABSP** only. Against BM25 the final sentence market kept slightly
    fewer critical clauses on policies (−1.2 [−2.7, −0.0]). Permitted: "keeps more critical clauses than the compressor that caused the RQ1
    errors". Not permitted: "keeps more decision-critical evidence" in general.
39. **Supersedes item 31 (token savings).** Against the 88,706-token full read, the market's evidence is 97% / 94% / 88% fewer tokens at
    2,000 / 4,000 / 8,000 words. Say "88–97% fewer", not "over 90%". On policies the market beat the full document by +7.3 [+3.4, +11.4]
    (secondary). On QuALITY it was −8.5.
40. **Supersedes item 34 (budget effect).** With Mistral-Nemo only the **market** declined with more text (2,000 − 8,000 words: +7.1
    [+4.0, +10.2]). Dense + reranker did not (+0.2 [−3.5, +3.9]), and the Qwen market did not either (−0.7). Say "for the market with
    Mistral-Nemo", not "tight budgets help weaker models". The draft's current sentence ("model-specific; a larger budget does not
    invariably help") is acceptable.
41. **Supersedes item 36 (final claim).** Corrected version: "Agent-scored, question-aware sentence selection beat lexical retrieval on
    three benchmarks and two model families, LongLLMLingua on DetectiveQA, and Chain of Agents with 14B workers on two novel subsets. It
    showed no reliable difference from dense retrieval with a cross-encoder reranker on both novel benchmarks, and neither the full market
    nor a market + reranker hybrid established an advantage over it."
    - Chain of Agents is **novels with 14B workers only**. With 3B workers on policies, CoA beat the word market: 51.5 vs 33.5.
    - "Keeps more evidence" applies to the **chunk bids** (clue recall +3.6 [+1.2, +5.9] vs dense + reranker), **not the full market**
      (−3.7 [−5.6, −1.8]).
42. **Wording throughout:** "tie", "matches" and "equivalent" become "no reliable difference" or "did not establish superiority". No
    equivalence test was registered, and the CIs still allow 3–4 point differences (for example H15 allows −4.3).
43. **InfiniteBench strong retriever (new, descriptive):** the study 4 market − dense + reranker = +0.0 [−3.6, +3.5] (both 78.2%; **corrected 23 Dec**: the earlier [−3.5, +3.6] was the reverse difference; macro `\SfourMarketMinusRerank`). H13's
    win is against **plain** dense retrieval only. Report H18 (+0.7 [−2.5, +3.8], not supported) beside it.
44. **Oracle:** the +1.5 is against dense + reranker. Against the reranker over all passages (the same fill source, the cleanest
    control) it is also +1.5 [+0.4, +2.6]. Gold clues alone (53.0%) are also much **shorter** (about 316 words at the 2k budget), so that
    result is confounded with length. Never write "reasoning is the bottleneck".
45. **H9 and H10 are degenerate:** the tuned threshold τ = 0 means a second round never triggered, so both arms are identical (+0.0).
    Say so; it is not evidence that re-bidding fails.
46. **Proposition 2 (new numbers, post-hoc diagnostics, `results/market_diagnostics/REPORT.md`):**
    - **Optimality gap:** the market reaches on average **97.6%** of the LP optimum on InfiniteBench
      (5th percentile 92.0%, minimum 69.4%) and **99.2%** on DetectiveQA
      (5th percentile 98.1%, minimum 91.1%). QuALITY: 99.3%.
    - **The bound itself is rarely informative:** s < κ in only 12% of InfiniteBench and
      55% of DetectiveQA novels with all chunks. Excluding each novel's last chunk, the figures are
      36% / 90%, and the median bound is
      0.00 / 0.61.
    - **Unselectable sentences** (longer than half their chunk): 0.05% of sentences
      (0.67% of words) on InfiniteBench; 0.005%
      (0.09% of words) on DetectiveQA; **0 of 15,361 gold clue sentences**.
    - Suggested use: keep Proposition 2, add "the worst-case bound is often vacuous for real novels, but the measured gap is small", and
      cite these numbers as post-hoc diagnostics.
47. **The real example changed (`tab_example_s5.tex`): it is now question 142-h3, not 118-h6.** Bids were saved rounded to 6 decimals,
    and 63% round to 0. For 118-h6 only 2 of 151 chunks have a non-zero saved bid, so the "kept by the market" share was recomputed from
    rounded bids and may not show what the model saw. The fixed rule now also requires every bought sentence to have a non-zero saved
    bid. 142-h3 passes, and its recomputed selection matches the saved run at all three budgets (words, clue and answer paragraphs). If
    the draft uses 118-h6, replace it. Note that the market's evidence for 142-h3 also contains the answer paragraph.
48. **Bid distribution (new descriptive fact):** the 3B agents are very cautious. 63% of saved chunk bids round to 0 at 6 decimals, and
    only 3.9% exceed 0.5. Worth one sentence in the method or limitations: the ranking relies on small probability differences.

49. **NEW (22 Dec evening): the original ABSP on the novel benchmarks (post-hoc baseline, `tab_absp_novels.tex`, macros
    `\AbspNovel...`).** This closes the gap the lecturer's guidance points at ("compare the original and modified approaches under the
    same backbone, data and protocol"): studies 4 and 5 had no ABSP arm. Same questions, 14B decider, prompt and budgets; ABSP's
    published DistilGPT2 scoring unchanged; about $2.39 on AWS.
    - InfiniteBench (229 questions): ABSP 51.1%, market 78.2%;
      **market − ABSP +27.1 [+21.4, +33.0]**. ABSP ≈ middle truncation (+0.1 [-4.8, +4.9]).
    - DetectiveQA (594 questions): ABSP 45.6%, market 63.9%;
      **market − ABSP +18.4 [+14.9, +22.0]**. ABSP is below middle truncation (+6.3 [+2.2, +10.4] for truncation).
    - Clue recall (DetectiveQA, 2k/4k/8k): ABSP 1.4 / 3.5 / 10.8% vs market 21.6 / 29.3 / 36.3%;
      market − ABSP +23.8 [+21.2, +26.4] points.
    - Suggested use: the "original vs modified" comparison in the evaluation section, labelled **post-hoc (added after studies 4–5,
      not pre-registered)**. It does not enter the 11/16 scorecard. It strengthens the storyline: ABSP's question-blind, word-level
      selection is the limitation (RQ1 on policies), and on real long documents it is no better than keeping the start and end, while
      question-aware distributed selection adds 18–27 points. Every strong retriever also beats ABSP by a similar margin, so the claim is
      "question-aware selection fixes ABSP's limitation", not "the market alone does".

50. **23 Dec: correction and new figure.**
    - **Fix in the draft (Section V-C):** "difference 0.0 [−3.5, 3.6]" → **0.0 [−3.6, 3.5]**. The audit's interval was computed as
      dense + reranker − market and not sign-flipped. Same point estimate, same conclusion. Use `\SfourMarketMinusRerank`,
      `\SfourMarketMinusRerankLo`, `\SfourMarketMinusRerankHi`.
    - **New figure `figures/fig_absp_comparison.pdf`** (forest plot, Section V-F): MA-ABSP − original ABSP (post-hoc), − BM25 and −
      dense + reranker on both novel benchmarks, generated by `fig_absp_comparison.py` from committed summaries and rows. It can
      replace the ABSP rows' prose and make the "fixes ABSP, ties strong retrieval" story visible in one picture. The caption must keep
      ABSP post-hoc and outside the scorecard, and must not call the reranker comparisons equivalence.

51. **23 Dec: small, safe strengthening for submission (no new runs).**
    - **Compression-ratio caveat (Section V-F, one sentence).** The novel budgets keep only 1.7 / 3.5 / 6.9% of the median InfiniteBench
      novel and 3.2 / 6.4 / 12.7% of the median DetectiveQA novel, far below ABSP's intended ratios (0.2–0.6 in RQ1). Say the comparison
      tests ABSP in the long-document regime that motivates MA-ABSP, i.e. outside its intended operating range.
    - **Section IV-A:** replace "original ABSP-inspired compression" with "our implementation of the published ABSP scoring". Mention
      that the post-hoc novel comparison (V-F) uses the same matched conditions.
    - **Section V-C:** interval 0.0 [−3.6, 3.5] (item 50).
    - **Optional, one or two sentences in the discussion or future work (post-hoc, descriptive; `reports/clue_strata_report.md`, macros
      `\ClueStrata...`):** split by the number of gold clue paragraphs, the market's difference from dense + reranker went from −3.3
      [−6.9, +0.6] (2–4 clues, n = 203) and −3.1 [−6.5, +0.3] (5–7) to +2.0 [−2.8, +6.7] (8 or more, n = 152). Top minus bottom third:
      +5.3 [−0.5, +11.0]. **No interval excludes zero:** write it as "a trend consistent with the design motivation, which a registered
      test should examine", never as an effect.
    - Typos: "the market exceeded BM25" capitalisation (V-D); consistent CI sign style; Table VII splitting a sentence.

52. **23 Dec: registered H19, SUPPORTED. The scorecard is now 12 of 17** (macros `\ScoreSupported`, `\ScoreTotal`; 12 of 20 counting
    H2, H3 and H3b, `\ScoreAllRegistered`). This supersedes "11 of 16" everywhere: overview, abstract, Section V-G, Table VII,
    discussion and conclusion.
    - **What it tested:** with a decider from another model family (Mistral-Nemo 12B), does the sentence market still beat BM25 on
      study 4's 229 InfiniteBench questions? Plan `plans/H19_MISTRAL_INFBENCH.md`, tagged `h19-registered` before any row. One test,
      one-sided cluster bootstrap. Same questions, budgets and prompt as study 4; the market is re-run from study 4's stored 3B bids.
    - **Result:** market − BM25 = **+6.7 [+2.6, +11.0]** points, p = 0.0003 (macro `\HNineteen`). Market
      68.9% vs BM25 62.2%. Per budget: +9.2 [+3.6, +14.7] / +7.0 [+1.3, +12.6] / +3.9 [-0.9, +8.7] at 2k / 4k / 8k.
    - **Suggested use:** "the gain over lexical retrieval replicated with a second decider family on both novel benchmarks (H17 on
      DetectiveQA, H19 on InfiniteBench)". Add H19 to Table VII as a new row: "Second-family check | H19 | –", or merge it into the
      Study 5B row. Update the total to 12 / 5.
    - **Limitation to state:** the bids are still Qwen 3B, so this is a second-family **decider**, not a fully second-family
      pipeline (H17 had Phi agents too).
    - **Descriptive note:** with Mistral, the market's accuracy falls with budget (73.4 / 68.6 / 64.6%),
      as on DetectiveQA with Mistral, and Mistral is below Qwen overall. This is consistent with the "selector- and model-specific"
      budget note already in the draft.

53. **28 Dec: registered H20 and H21, both SUPPORTED. The scorecard is now 14 of 19** (`\ScoreSupported`, `\ScoreTotal`; 14 of 22 with
    H2, H3, H3b, `\ScoreAllRegistered`). This supersedes "12 of 17" and "12 of 20" everywhere (overview, abstract, V-G, Table VII,
    conclusion).
    - **What they tested:** market vs the **original ABSP** with a second-family decider (Mistral-Nemo 12B), same questions and budgets.
      Plan `plans/H20_ABSP_MISTRAL.md`, tag `h20-registered` before any row; Holm over the two tests.
    - **H20 (DetectiveQA, 594 q., both arms new):** +18.4 [+15.1, +21.8] points, p < 0.0001 (`\HTwenty`). Market 55.3% vs ABSP 36.9%.
    - **H21 (InfiniteBench, 229 q.):** +32.0 [+26.5, +37.4] points, p < 0.0001 (`\HTwentyOne`). Market 68.9% vs ABSP 36.8%.
      Disclose: H21's market arm is H19's rows (already read); only the ABSP arm is new. The plan states this in advance.
    - **What changes in the paper:** Section V-C is no longer only post-hoc. Keep the Qwen comparison (+27.1 / +18.4) as the
      post-hoc result, and add: "registered replications with a Mistral-Nemo decider confirmed the gain over original ABSP on both
      novel benchmarks (H20, H21)". RQ2 becomes 5/5 (H4, H5, H8, H20, H21) plus Credit. Table VII: add a row "ABSP check (Mistral) |
      H20, H21 | –"; total 14 / 5.
    - **Limitation to state:** the bids are still Qwen 3B (second-family decider, not a fully second-family pipeline), and the
      budgets keep 1.7–12.7% of a median novel, far below ABSP's 20–60% operating range (already in V-C).
    - **Cost and protocol:** about USD 4.1 in total (cap USD 40 in the plan, enforced by the shutdown timer); no deviation from the plan.
    - Also: line 279 "125 passing CPU tests" is now 128.
