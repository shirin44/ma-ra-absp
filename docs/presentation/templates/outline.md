# Presentation outline

<!-- GENERATED from docs/presentation/templates/outline.md by scripts/build_presentation.py. Edit the template. -->

One line of content and one visual per slide. Figures are in `docs/paper/figures/`. Table numbers refer to `docs/paper/main.pdf`.

| # | Section | Content (one line) | Visual |
|---|---|---|---|
| 1 | Research Statement | After a policy is compressed, can a controller recover only the omitted evidence that matters? | Title only |
| 2 | Introduction | A $750 emergency claim is valid, but is denied when compression drops the exemption. | Figure 1 (`fig_running_example`) |
| 3 | Introduction | H1: compression causes errors that the right clause can fix. H2: a learned controller improves decisions. | None: show H1 and H2 as text |
| 4 | Related Work | Earlier work covers compression, information loss, retrieval and abstention; we test recovery against decision loss and token cost. | None: list the four themes |
| 5 | Methodology | At each step, the system either decides (approve, deny or escalate) or pays for more evidence. | Figure 2 (`fig_problem_formulation`) |
| 6 | Methodology | Keep linked clauses together, then acquire evidence only if its estimated benefit exceeds its token cost. Agents were not built. | Figure 3 (`fig_method_overview`) |
| 7 | Results | H1 supported ({{HoneN}} cases): the oracle fixes {{HoneOracleTwo}}–{{HoneOracleFour}}% of matched errors; other constraint clauses fix {{HoneConstraintSix}}–{{HoneConstraintTwo}}%. The oracle uses gold labels. | Figure 5 (`fig_h1_retest`) |
| 8 | Results | One real benchmark case: ABSP drops the exception, and the request is wrongly denied. Run Part 1 of the demo here. | Table 5 |
| 9 | Results | H2 {{HtwoVerdict}} ({{HtwoN}} cases): one of three conditions met. P2 − P1 loss at 50% coverage: {{HtwoCheckTwo}} [{{HtwoCheckTwoLo}}, {{HtwoCheckTwoHi}}]. | Table 6 |
| 10 | Results | P2 uses {{HtwoExtraA}} more tokens than full context in view (a), and {{HtwoExtraB}} more in view (b). View (b) was added after the re-test token table had been seen. | Figure 7 (`fig_frontier`) |
| 11 | Evaluation & Discussion | Coverage matters: P2 decides only {{CovPTwo}}% of cases itself, and at 50% coverage full context has the lowest loss in Table 7. | Figure 6 (`fig_risk_coverage`) |
| 12 | Evaluation & Discussion | Acquisition was rare ({{AcqCasesPct}}% of cases): {{TargetZero}}% of training examples showed no change in loss. This is consistent with the result, but not proof of the cause. | Table 8 |
| 13 | Evaluation & Discussion | Limits: synthetic, short policies; the same H1 families as the pilot; missed prerequisites; a benchmark flaw in H1; criteria changes during the study. | Table 14 |
| 14 | Conclusion | The right clause can matter, but in this test finding it did not clearly improve decisions and cost more tokens. | Figure 1 (`fig_running_example`) |
| 15 | References | Cite the sources used on the slides. Keep the ABSP entry anonymous if required. | None: list the references |

**Demo:** run `.venv/bin/python scripts/demo.py --part 1` on slide 8. If there is time, run `--part 2` on slide 12. Part 2 is a demonstration with
the 1.5B model, not a result. Do a practice run first, so the models are downloaded. See `demo_guide.md`.
