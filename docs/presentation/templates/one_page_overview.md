# Cut to the Clause: one-page overview

<!-- GENERATED from docs/presentation/templates/one_page_overview.md by scripts/build_presentation.py. Edit the template. -->

**Question.** Can distributed, question-aware selection improve decisions and preserve evidence within a fixed word budget compared with the original ABSP algorithm?

**Method.** MA-ABSP agents score local chunks against the question and options. The system multiplies each chunk bid by sentence-level BM25 relevance and greedily selects source sentences under global and per-chunk word limits. The fractional relaxation is optimal and the integer greedy guarantee is conditional; the objective is relevance rather than decision accuracy.

**Evidence.** The scorecard is **{{ScoreSupported}} of {{ScoreTotal}} primary hypotheses supported** ({{ScoreSupported}} of {{ScoreAllRegistered}} including the three earlier acquisition hypotheses). Credit is separate.

| Question | Main result |
|---|---|
| RQ1: compression errors | On {{HoneN}} synthetic policies, ABSP changed correct decisions into errors in {{HoneEcompTwo}}%, {{HoneEcompFour}}%, {{HoneEcompSix}}% at the three retention ratios. Restoring omitted critical clauses repairs about two thirds of matched errors (diagnostic oracle only). |
| RQ2: multi-agent selection vs ABSP | QuALITY H4 {{SoneHfour}} pp; critical clauses H5 {{SoneHfive}} pp; Credit {{SoneCredit}} pp; H8 {{StwoHeight}} pp. Qwen novel comparisons are post-hoc (InfiniteBench {{AbspNovelInfMarketMinusAbsp}}, DetectiveQA {{AbspNovelDqaMarketMinusAbsp}} pp). Registered Mistral replications H20 DetectiveQA {{HTwenty}} [{{HTwentyLo}}, {{HTwentyHi}}], H21 InfiniteBench {{HTwentyOne}} [{{HTwentyOneLo}}, {{HTwentyOneHi}}] pp, both supported. H21 reuses H19 market predictions as pre-specified. |
| RQ3: standard selectors | Gains over BM25: QuALITY {{StwoHseven}}, InfiniteBench {{SfourHtwelve}}, DetectiveQA {{SfiveHfourteen}} pp. No reliable superiority over dense reranking; hybrid H18 {{HybridHeighteen}} [{{HybridHeighteenLo}}, {{HybridHeighteenHi}}] pp unsupported. |
| RQ4: model family | H17 DetectiveQA {{SfiveBHseventeen}} pp and H19 InfiniteBench {{HNineteen}} pp over BM25. H17 changes both families; H19–H21 use Qwen bids with Mistral decider. |

**Limits.** Synthetic policies and multiple-choice tasks, small Chain of Agents subsets, incomplete clue labels, no measured runtime. BM25 remains competitive on policies. Repeat bidding and market clearing add no established accuracy benefit. Lower decision-model input does not establish lower end-to-end compute.

**Demo.** Run `python scripts/demo_market.py` to replay the selected DetectiveQA case using saved bids and decisions. Optional live small-model mode is illustrative, not an evaluated result.
