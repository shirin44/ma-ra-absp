# Extractor evaluation: dev2

Run 2026-11-30 22:11, git 1be79720055ad76d0512db33e646b45860b23e6d (uncommitted changes), seed 20261130, data/extractor_dev.jsonl (n=300, phrase sets ['dev2']). rho_min: chosen on this data.

## lexical (rho_min = 0.4, selection rule met on dev2: False)

|                                   |   precision |   recall |   tp |   fp |   fn |
|:----------------------------------|------------:|---------:|-----:|-----:|-----:|
| category:authorization            |     nan     |    0     |    0 |    0 |  157 |
| category:conjunctive              |     nan     |    0     |    0 |    0 |  137 |
| category:exception                |       0     |    0     |    0 |   71 |  244 |
| category:negation                 |     nan     |    0     |    0 |    0 |  146 |
| category:neutral                  |       0.74  |    1     | 4732 | 1665 |    0 |
| category:prerequisite             |     nan     |    0     |    0 |    0 |  156 |
| category:rule                     |     nan     |    0     |    0 |    0 |  300 |
| category:temporal                 |     nan     |    0     |    0 |    0 |  152 |
| category:threshold                |     nan     |    0     |    0 |    0 |  444 |
| constraint vs neutral             |       1     |    0.041 |   71 |    0 | 1665 |
| dependency edges                  |     nan     |    0     |    0 |    0 |  388 |
| M vs gold minimal set (Section 3) |       0.077 |    0.004 |    1 |   12 |  246 |
| M vs certifying set               |       0.692 |    0.01  |    9 |    4 |  853 |
| M vs gold critical spans          |       0.077 |    0.003 |    1 |   12 |  335 |

Mandatory set by rho_min. On an overrun, the budget is raised to the length of cl(M) and flagged (Section 4.4):

|   rho_min |   critical recall |   mean |M| |   overrun rate r=0.2 | mean budget / B0 when overrun r=0.2   |   overrun rate r=0.4 | mean budget / B0 when overrun r=0.4   |   overrun rate r=0.6 | mean budget / B0 when overrun r=0.6   |
|----------:|------------------:|-----------:|---------------------:|:--------------------------------------|---------------------:|:--------------------------------------|---------------------:|:--------------------------------------|
|       0.2 |             0.061 |      0.223 |                    0 |                                       |                    0 |                                       |                    0 |                                       |
|       0.3 |             0.02  |      0.123 |                    0 |                                       |                    0 |                                       |                    0 |                                       |
|       0.4 |             0.004 |      0.043 |                    0 |                                       |                    0 |                                       |                    0 |                                       |
|       0.5 |             0     |      0     |                    0 |                                       |                    0 |                                       |                    0 |                                       |
|       0.6 |             0     |      0     |                    0 |                                       |                    0 |                                       |                    0 |                                       |
|       0.7 |             0     |      0     |                    0 |                                       |                    0 |                                       |                    0 |                                       |

Greedy vs exact ILP (short instances; score = omega + eta * rho; gap only where cl(M) fits B_0):

|   r |   n |   ILP_feasible |   mean_gap |   max_gap |
|----:|----:|---------------:|-----------:|----------:|
| 0.2 | 102 |              1 |     0.0358 |    0.2578 |
| 0.4 | 102 |              1 |     0.0155 |    0.0955 |
| 0.6 | 102 |              1 |     0.0026 |    0.0609 |

Encoder tokens per instance: 365

## semantic (rho_min = 0.4, selection rule met on dev2: False)

|                                   |   precision |   recall |   tp |   fp |   fn |
|:----------------------------------|------------:|---------:|-----:|-----:|-----:|
| category:authorization            |       0.366 |    0.841 |  132 |  229 |   25 |
| category:conjunctive              |       1     |    0.708 |   97 |    0 |   40 |
| category:exception                |       0.796 |    0.881 |  215 |   55 |   29 |
| category:negation                 |       1     |    0.295 |   43 |    0 |  103 |
| category:neutral                  |       1     |    0.903 | 4274 |    0 |  458 |
| category:prerequisite             |       0.128 |    0.359 |   56 |  382 |  100 |
| category:rule                     |       0.483 |    0.747 |  224 |  240 |   76 |
| category:temporal                 |       0.462 |    0.875 |  133 |  155 |   19 |
| category:threshold                |       1     |    0.525 |  233 |    0 |  211 |
| constraint vs neutral             |       0.791 |    1     | 1736 |  458 |    0 |
| dependency edges                  |       0.494 |    0.41  |  159 |  163 |  229 |
| M vs gold minimal set (Section 3) |       0.156 |    0.49  |  121 |  656 |  126 |
| M vs certifying set               |       0.539 |    0.486 |  419 |  358 |  443 |
| M vs gold critical spans          |       0.196 |    0.452 |  152 |  625 |  184 |

Mandatory set by rho_min. On an overrun, the budget is raised to the length of cl(M) and flagged (Section 4.4):

|   rho_min |   critical recall |   mean |M| |   overrun rate r=0.2 |   mean budget / B0 when overrun r=0.2 |   overrun rate r=0.4 |   mean budget / B0 when overrun r=0.4 |   overrun rate r=0.6 | mean budget / B0 when overrun r=0.6   |
|----------:|------------------:|-----------:|---------------------:|--------------------------------------:|---------------------:|--------------------------------------:|---------------------:|:--------------------------------------|
|       0.2 |             0.842 |      4.437 |                0.607 |                                 1.853 |                0.263 |                                 1.201 |                    0 |                                       |
|       0.3 |             0.688 |      3.677 |                0.51  |                                 1.726 |                0.18  |                                 1.162 |                    0 |                                       |
|       0.4 |             0.534 |      2.59  |                0.35  |                                 1.524 |                0.06  |                                 1.12  |                    0 |                                       |
|       0.5 |             0.291 |      1.183 |                0.08  |                                 1.407 |                0.007 |                                 1.111 |                    0 |                                       |
|       0.6 |             0.061 |      0.27  |                0.003 |                                 1.143 |                0     |                               nan     |                    0 |                                       |
|       0.7 |             0.008 |      0.033 |                0     |                               nan     |                0     |                               nan     |                    0 |                                       |

Greedy vs exact ILP (short instances; score = omega + eta * rho; gap only where cl(M) fits B_0):

|   r |   n |   ILP_feasible |   mean_gap |   max_gap |
|----:|----:|---------------:|-----------:|----------:|
| 0.2 | 102 |         0.1961 |     0      |    0      |
| 0.4 | 102 |         0.8235 |     0.0052 |    0.0955 |
| 0.6 | 102 |         1      |     0.0028 |    0.0609 |

Encoder tokens per instance: 365
