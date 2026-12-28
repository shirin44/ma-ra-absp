# Presentation outline

<!-- GENERATED from docs/presentation/templates/outline.md by scripts/build_presentation.py. Edit the template. -->

The final twenty-slide IDM A3 deck: **Cut to the Clause: Question-Aware Multi-Agent Evidence Selection for Long-Document Decisions**. The deck is maintained in Canva. This outline mirrors its content and uses generated result macros.

| Slide | Section | Content and evidence |
|---|---|---|
| 1 | Research statement | Title, group, course and supervisor. |
| 2 | Project overview | ABSP drops decision-critical evidence; MA-ABSP selects source sentences within a shared word budget. |
| 3 | Introduction | Illustrative emergency-medical-expense exception: $750 claim, $500 authorization threshold. |
| 4 | Research questions | RQ1 compression errors; RQ2 question-aware bidding vs ABSP; RQ3 standard selectors; RQ4 gains over BM25 with another model family. Grouping is retrospective. |
| 5 | Original method | DistilGPT2 attention scoring, question-independent word ranking and compression; useful for reuse across questions. |
| 6 | RQ1 | H1: {{HoneN}} synthetic policy cases; ABSP error rates {{HoneEcompTwo}}%, {{HoneEcompFour}}%, {{HoneEcompSix}}%. H1 supported. Gold restoration repairs approximately two thirds of matched errors; diagnostic only. |
| 7 | Related work | Compression, retrieval, multi-agent coordination, market allocation, knapsack and submodular optimization. |
| 8 | Architecture | Agents submit one normalized YES/NO score per chunk; BM25 provides sentence relevance; greedy allocation under shared and chunk caps. |
| 9 | Formal guarantees | Fractional optimum and conditional whole-sentence bound; mean {{GapMean}}% of fractional optimum on QuALITY, plus descriptive diagnostics on both novel benchmarks. Relevance objective does not guarantee accuracy. |
| 10 | Implementation and evaluation | Python pipeline, pinned data, registered plans and saved predictions; matched budgets and deciders. H1 re-test, Study 5C, and registered follow-ups are identified. H17 changes both families; H19–H21 use Mistral decider with stored Qwen bids. See README for CPU test command. |
| 11 | RQ2 | Two-round word market: H4 {{SoneHfour}} pp on QuALITY; H5 {{SoneHfive}} pp critical policy clauses retained; Credit {{SoneCredit}} pp on QuALITY. ABSP-relevance sentence market: H8 {{StwoHeight}} pp. H20/H21 on slide 13 complete the five supported RQ2 primary tests. |
| 12 | RQ3 | QuALITY market {{StwoAccQMarket}}% vs BM25 {{StwoAccQBm}}% (H7 {{StwoHseven}} pp); synthetic policies market {{StwoAccPMarket}}% vs BM25 {{StwoAccPBm}}%. Original-ABSP comparison in Study Two is secondary. |
| 13 | RQ2 and RQ3 novels | Qwen market {{SfourAccMarket}}% InfiniteBench and {{SfiveAccMarket}}% DetectiveQA. Original-ABSP Qwen gains {{AbspNovelInfMarketMinusAbsp}} and {{AbspNovelDqaMarketMinusAbsp}} pp are post-hoc. Registered Mistral replications: H20 DetectiveQA {{HTwenty}} [{{HTwentyLo}}, {{HTwentyHi}}] pp; H21 InfiniteBench {{HTwentyOne}} [{{HTwentyOneLo}}, {{HTwentyOneHi}}] pp. Both supported (Holm); H21 reuses H19 market predictions. H12/H14 supported; H15 not supported. InfiniteBench dense reranking is descriptive. H11 truncation {{SfourHeleven}} pp, H13 plain dense {{SfourHthirteen}} pp (InfiniteBench), H16 LongLLMLingua {{SfiveHsixteen}} pp (DetectiveQA). |
| 14 | RQ4 | H17 DetectiveQA {{SfiveBHseventeen}} pp vs BM25 (Mistral + Phi); H19 InfiniteBench {{HNineteen}} pp vs BM25 (Mistral + stored Qwen). Both supported. |
| 15 | Demo | Deterministic saved-run replay: `python scripts/demo_market.py`; DetectiveQA case `142-h3`, correct market answer D. The quoted clue paragraph is fully retained by the market and omitted by BM25. It also retains the answer paragraph. |
| 16 | Accuracy and compute | Same long-context decider, full read {{SfiveLongFull}}% vs selected evidence {{SfiveLongMarket}}% ({{SfiveLongDiff}} pp). The compute figure includes different deciders and a subset comparison. Chain of Agents gains: {{SfiveCoaFourDiff}} pp on {{SfiveCoaFourQ}} InfiniteBench questions and {{SfiveCoaDqaDiff}} pp on {{SfiveCoaDqaQ}} DetectiveQA questions. Lower decider input does not establish lower total compute; proxy does not measure runtime. |
| 17 | Repeat bidding | The tuned QuALITY trigger never fired (H9/H10 unsupported). Forced rebidding {{SthreeAlwaysQ}} pp; interval includes zero. Use one round. |
| 18 | Mechanism | {{ScoreSupported}}/{{ScoreTotal}} primary hypotheses supported ({{ScoreSupported}}/{{ScoreAllRegistered}} numbered H tests overall). H6, H9, H10, H15 and H18 unsupported. H18 hybrid vs dense reranking: {{HybridHeighteen}} [{{HybridHeighteenLo}}, {{HybridHeighteenHi}}] pp. M1 {{SfiveMone}}, M2 {{SfiveMtwo}}, M3 {{SfiveMthree}} pp; no reliable differences. Earlier H2/H3/H3b reported separately. |
| 19 | Conclusion | Compression errors; supported agent-bidding comparisons; H20/H21 confirm original-ABSP improvement with another decider; BM25 gains but not reliable dense-reranking superiority. Repeat bidding and clearing added no reliable accuracy gain. {{ScoreSupported}} of {{ScoreTotal}} primary hypotheses supported. |
| 20 | References | Use the same references and order as the live report (named course bibliography). |

**Demo:** use `python scripts/demo_market.py` on slide 15. It reconstructs the allocation from saved bids and displays saved decisions. See `demo_guide.md`.
