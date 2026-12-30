# Cut to the Clause: one-page overview

<!-- GENERATED from docs/presentation/templates/one_page_overview.md by scripts/build_presentation.py. Edit the template. -->

**Question.** Can distributed, question-aware selection improve decisions and preserve evidence within a fixed word budget compared with the original ABSP algorithm?

**Method.** MA-ABSP agents score local chunks against the question and options. The system multiplies each chunk bid by sentence-level BM25 relevance and greedily selects source sentences under global and per-chunk word limits. The fractional relaxation is optimal and the integer greedy guarantee is conditional; the objective is relevance rather than decision accuracy.

**Evidence.** The scorecard is **14 of 19 primary hypotheses supported** (14 of 22 including the three earlier acquisition hypotheses). Credit is separate.

| Question | Main result |
|---|---|
| RQ1: compression errors | On 300 synthetic policies, ABSP changed correct decisions into errors in 43.3%, 32.3%, 27.7% at the three retention ratios. Restoring omitted critical clauses repairs about two thirds of matched errors (diagnostic oracle only). |
| RQ2: multi-agent selection vs ABSP | QuALITY H4 +6.5 pp; critical clauses H5 +9.4 pp; Credit +3.6 pp; H8 +4.7 pp. Qwen novel comparisons are post-hoc (InfiniteBench +27.1, DetectiveQA +18.4 pp). Registered Mistral replications H20 DetectiveQA +18.4 [+15.1, +21.8], H21 InfiniteBench +32.0 [+26.5, +37.4] pp, both supported. H21 reuses H19 market predictions as pre-specified. |
| RQ3: standard selectors | Gains over BM25: QuALITY +2.8, InfiniteBench +6.6, DetectiveQA +6.2 pp. No reliable superiority over dense reranking; hybrid H18 +0.7 [-2.5, +3.8] pp unsupported. |
| RQ4: model family | H17 DetectiveQA +7.0 pp and H19 InfiniteBench +6.7 pp over BM25. H17 changes both families; H19–H21 use Qwen bids with Mistral decider. |

**Limits.** Synthetic policies and multiple-choice tasks, small Chain of Agents subsets, incomplete clue labels, no measured runtime. BM25 remains competitive on policies. Repeat bidding and market clearing add no established accuracy benefit. Lower decision-model input does not establish lower end-to-end compute.

**Demo.** Run `python scripts/demo_market.py` to replay the selected DetectiveQA case using saved bids and decisions. Optional live small-model mode is illustrative, not an evaluated result.
