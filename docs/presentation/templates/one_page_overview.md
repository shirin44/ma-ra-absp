# When Is More Context Worth It? One-page overview

<!-- GENERATED from docs/presentation/templates/one_page_overview.md by scripts/build_presentation.py. Edit the template. -->

**Question.** After a policy is compressed, can a cost-sensitive controller recover only the omitted evidence that matters,
instead of reading the full policy again?

**Example (illustrative).** A $750 emergency medical claim has a receipt but no manager authorization. Claims above $500 need
authorization, but emergency medical expenses are exempt. If compression drops the exemption, the claim is wrongly denied.

**Method.** The system keeps predicted linked clauses together and uses unequal costs to choose whether to approve, deny or escalate. It acquires
evidence only if the estimated reduction in loss is greater than its token cost. Agent consultation was designed, but not built.

**Evaluation.** We used synthetic policies with executable correct answers and Qwen2.5-7B-Instruct. The H1 re-test was registered before it was run, but after the two
pilot verdicts and the temperature were known. H2 was tested once, with a frozen temperature, frozen utility models and held-out policy families.

| Question | Result |
|---|---|
| **H1:** does compression cause errors that the right clause can fix? | **Supported** in {{HoneN}} re-test cases. ABSP caused errors in {{HoneEcompTwo}}% / {{HoneEcompFour}}% / {{HoneEcompSix}}% of cases at r = 0.2 / 0.4 / 0.6. On matched errors, the oracle fixed {{HoneOracleTwo}}–{{HoneOracleFour}}%, and the constraint placebo fixed {{HoneConstraintSix}}–{{HoneConstraintTwo}}%. The oracle uses gold labels; it is an upper bound, not a method. |
| **H2:** does learned acquisition improve decisions? | **{{HtwoVerdict}}** in {{HtwoN}} test cases. P2 had a lower loss than always escalating (difference {{HtwoCheckOne}}). It was not clearly better at 50% coverage than P1 ({{HtwoCheckTwo}} [{{HtwoCheckTwoLo}}, {{HtwoCheckTwoHi}}]) or relevance acquisition ({{HtwoCheckThree}} [{{HtwoCheckThreeLo}}, {{HtwoCheckThreeHi}}]). |
| **Does P2 save tokens?** | **No.** At r = 0.2, it used {{HtwoExtraA}} more tokens per request than full context in view (a), the primary view, and {{HtwoExtraB}} more in view (b), where ABSP scores are cached. View (b) was added after the re-test token table had been seen. ABSP alone used fewer tokens in view (b) ({{TokBAbsp}}, against {{TokBFull}}), but had a higher observed loss ({{LossAbsp}}, against {{LossFull}}). |

**Why might it rarely acquire evidence?** It acquired evidence in {{AcqCasesPct}}% of test cases. In training, {{TargetZero}}% of examples showed no change
in loss. These facts are consistent with the result, but do not prove its cause.

**Main limits.** The policies are synthetic and short (median {{HoneMedianWords}} words in the H1 re-test). The H1 re-test reused the pilot's families and phrasings, and its generator
tied case types to families. H2 used new, balanced data. The extractor found no prerequisites (recall {{SemPrereqRecall}}). The same AI assistant developed the
benchmark and extractors under our direction. H2 tests one design, so it does not show that acquisition cannot work.

**Takeaway.** Omitted clauses can matter. Knowing that does not make the right clause easy, or cheap, to find. Report loss, coverage
and all processing costs together.
