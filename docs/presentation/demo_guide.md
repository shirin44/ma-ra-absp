# 5-minute demo guide

The demo runs on this computer, without AWS, and never uses the H2 test cases. Before presenting, do a practice run while online:
the first run may need to download models. After that, each run should take less than a minute.
If `data/` is missing, first run `.venv/bin/python -m maraabsp.benchmark.build`.

| Time | What to do | What to say |
|---|---|---|
| 0:00 | Show Figure 1. | "The exemption makes this $750 claim valid. If compression drops it, the claim is wrongly denied." |
| 0:45 | Run `.venv/bin/python scripts/demo.py --part 1` | "This replays saved 7B decisions on a benchmark case from the H1 re-test. A fixed rule chose the case, but the rule was written after the results were known." |
| 1:15 | Point to the critical clauses, then the five decisions. | "ABSP keeps none of the exception. Restoring the base rule and the exception fixes the decision; two placebos do not. The oracle knows the right answer, so it is not a method. One case does not show how often this happens, or isolate the exception's effect." |
| 2:30 | Run `.venv/bin/python scripts/demo.py --part 2` | "This runs the controller live on two development cases. It uses the 1.5B model, but the controller was trained with 7B outputs. It shows the steps, not a result." |
| 3:30 | Point to the kept clauses, the utility, and STOP. | "In both cases, the best estimated benefit is less than the token cost. The controller stops, and the cost-sensitive rule escalates." |
| 4:30 | Show Table 6. | "In the real H2 test, the controller met only one of three conditions, so H2 was not supported." |

**Backup:** Part 1 doesn't run a decision model. If Part 2 won't run, show Part 1, then explain the controller using Figure 3.
