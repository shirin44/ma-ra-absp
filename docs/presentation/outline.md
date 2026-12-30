# Presentation outline

<!-- GENERATED from docs/presentation/templates/outline.md by scripts/build_presentation.py. Edit the template. -->

The final twenty-slide IDM A3 deck: **Cut to the Clause: Question-Aware Multi-Agent Evidence Selection for Long-Document Decisions**. The deck is maintained in Canva. This outline mirrors its content and uses generated result macros.

| Slide | Section | Content and evidence |
|---|---|---|
| 1 | Research statement | Title, group, course and supervisor. |
| 2 | Project overview | ABSP drops decision-critical evidence; MA-ABSP selects source sentences within a shared word budget. |
| 3 | Introduction | Illustrative emergency-medical-expense exception: $750 claim, $500 authorization threshold. |
| 4 | Research questions | RQ1 compression errors; RQ2 question-aware multi-agent selection vs ABSP; RQ3 standard selectors; RQ4 gains over BM25 with another model family. |
| 5 | Original method | DistilGPT2 attention scoring, question-independent word ranking and compression; useful for reuse across questions. |
| 6 | Related work | Compression, retrieval, multi-agent coordination, market allocation, knapsack and submodular optimization. |
| 7 | Architecture | Agents submit one normalized YES/NO score per chunk; BM25 provides sentence relevance; greedy allocation under shared and chunk caps. |
| 8 | Formal guarantees | Fractional optimum and conditional whole-sentence bound; the bound requires the longest sentence to be shorter than the smallest capacity. Relevance objective does not guarantee accuracy. |
| 9 | Experimental design by research question | RQ1 compares full and compressed policies and matched restoration controls. RQ2 compares market variants with original and question-aware ABSP. RQ3 compares standard selectors and the hybrid. RQ4 repeats BM25 tests with Mistral. Matched questions, budgets and deciders; H17 changes both families; H19–H21 use stored Qwen bids. |
| 10 | RQ1 | H1: 300 synthetic policy cases; ABSP error rates 43.3%, 32.3%, 27.7%. H1 supported. Gold restoration repairs approximately two thirds of matched errors; diagnostic only. |
| 11 | RQ2 | Two-round word market: H4 +6.5 pp on QuALITY; H5 +9.4 pp critical policy clauses retained; Credit +3.6 pp on QuALITY. ABSP-relevance sentence market: H8 +4.7 pp. H20/H21 on slide 12 complete the five supported RQ2 primary tests. |
| 12 | RQ2 novels | Qwen market 78.2% InfiniteBench and 63.9% DetectiveQA. Original-ABSP Qwen gains +27.1 and +18.4 pp are post-hoc. Registered Mistral replications: H20 DetectiveQA +18.4 [+15.1, +21.8] pp; H21 InfiniteBench +32.0 [+26.5, +37.4] pp. Both supported (Holm); H21 reuses H19 market predictions. BM25 and dense reranking are included for context; RQ3 follows. |
| 13 | RQ3 | QuALITY market 68.7% vs BM25 65.9% (H7 +2.8 pp); synthetic policies market 59.4% vs BM25 60.6%. Original-ABSP comparison in Study Two is secondary. H12/H14 supported; H15 not supported. InfiniteBench dense reranking is descriptive. H11 truncation +26.9 pp, H13 plain dense +3.8 pp (InfiniteBench), H16 LongLLMLingua +9.3 pp (DetectiveQA). H18 hybrid vs dense reranking: +0.7 [-2.5, +3.8] pp, unsupported. |
| 14 | RQ4 | H17 DetectiveQA +7.0 pp vs BM25 (Mistral + Phi); H19 InfiniteBench +6.7 pp vs BM25 (Mistral + stored Qwen). Both supported. |
| 15 | Demo | Deterministic saved-run replay: `python scripts/demo_market.py`; DetectiveQA case `142-h3`, correct market answer D. The quoted clue paragraph is fully retained by the market and omitted by BM25. It also retains the answer paragraph. |
| 16 | Accuracy and compute | Same long-context decider, full read 62.8% vs selected evidence 58.0% (-4.8 pp). The compute figure includes different deciders and a subset comparison. Chain of Agents gains: +31.1 pp on 30 InfiniteBench questions and +21.0 pp on 62 DetectiveQA questions. Lower decider input does not establish lower total compute; proxy does not measure runtime. |
| 17 | Repeat bidding | The tuned QuALITY trigger never fired (H9/H10 unsupported). Forced rebidding +0.3 pp; interval includes zero. Use one round. |
| 18 | Mechanism | 14/19 primary hypotheses supported (14/22 numbered H tests overall). H6, H9, H10, H15 and H18 unsupported. M1 -0.8, M2 -1.9, M3 -1.1 pp; no reliable differences. Mean 99.3% of fractional optimum on QuALITY, plus diagnostics on both novel benchmarks. Earlier H2/H3/H3b reported separately. |
| 19 | Conclusion | Compression errors; supported multi-agent selection comparisons; H20/H21 confirm original-ABSP improvement with another decider; BM25 gains but not reliable dense-reranking superiority. Repeat bidding and clearing added no reliable accuracy gain. 14 of 19 primary hypotheses supported. |
| 20 | References | Use the same references and order as the live report (named course bibliography). |

**Demo:** use `python scripts/demo_market.py` on slide 15. It reconstructs the allocation from saved bids and displays saved decisions. See `demo_guide.md`.
