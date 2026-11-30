# Extractor evaluation: test2

Run 2026-11-30 22:12, git 00264913f4b72ae48c2df4acc896db2106c7a6b1, seed 20261130, data/extractor_test.jsonl (n=300, phrase sets ['test2']). rho_min: frozen earlier.

## lexical (rho_min = 0.4, selection rule met on dev2: False)

|                                   |   precision |   recall |   tp |   fp |   fn |
|:----------------------------------|------------:|---------:|-----:|-----:|-----:|
| category:authorization            |       0     |    0     |    0 |   39 |  136 |
| category:conjunctive              |     nan     |    0     |    0 |    0 |  176 |
| category:exception                |     nan     |    0     |    0 |    0 |  236 |
| category:negation                 |     nan     |    0     |    0 |    0 |  142 |
| category:neutral                  |       0.736 |    1     | 4686 | 1682 |    0 |
| category:prerequisite             |     nan     |    0     |    0 |    0 |  147 |
| category:rule                     |     nan     |    0     |    0 |    0 |  300 |
| category:temporal                 |     nan     |    0     |    0 |    0 |  146 |
| category:threshold                |     nan     |    0     |    0 |    0 |  438 |
| constraint vs neutral             |       1     |    0.023 |   39 |    0 | 1682 |
| dependency edges                  |     nan     |    0     |    0 |    0 |  374 |
| M vs gold minimal set (Section 3) |       0.091 |    0.008 |    2 |   20 |  264 |
| M vs certifying set               |       0.455 |    0.012 |   10 |   12 |  842 |
| M vs gold critical spans          |       0.182 |    0.012 |    4 |   18 |  337 |

Mandatory set by rho_min. On an overrun, the budget is raised to the length of cl(M) and flagged (Section 4.4):

|   rho_min |   critical recall |   mean |M| |   overrun rate r=0.2 |   mean budget / B0 when overrun r=0.2 |   overrun rate r=0.4 | mean budget / B0 when overrun r=0.4   |   overrun rate r=0.6 | mean budget / B0 when overrun r=0.6   |
|----------:|------------------:|-----------:|---------------------:|--------------------------------------:|---------------------:|:--------------------------------------|---------------------:|:--------------------------------------|
|       0.2 |             0.021 |      0.13  |                0.013 |                                 1.167 |                    0 |                                       |                    0 |                                       |
|       0.3 |             0.021 |      0.13  |                0.013 |                                 1.167 |                    0 |                                       |                    0 |                                       |
|       0.4 |             0.017 |      0.073 |                0     |                               nan     |                    0 |                                       |                    0 |                                       |
|       0.5 |             0.009 |      0.03  |                0     |                               nan     |                    0 |                                       |                    0 |                                       |
|       0.6 |             0     |      0     |                0     |                               nan     |                    0 |                                       |                    0 |                                       |
|       0.7 |             0     |      0     |                0     |                               nan     |                    0 |                                       |                    0 |                                       |

Greedy vs exact ILP (short instances; score = omega + eta * rho; gap only where cl(M) fits B_0):

|   r |   n |   ILP_feasible |   mean_gap |   max_gap |
|----:|----:|---------------:|-----------:|----------:|
| 0.2 | 105 |              1 |     0.0217 |    0.2108 |
| 0.4 | 105 |              1 |     0.0161 |    0.1415 |
| 0.6 | 105 |              1 |     0.0102 |    0.0648 |

Encoder tokens per instance: 363

## semantic (rho_min = 0.4, selection rule met on dev2: False)

|                                   |   precision |   recall |   tp |   fp |   fn |
|:----------------------------------|------------:|---------:|-----:|-----:|-----:|
| category:authorization            |       0.255 |    0.588 |   80 |  234 |   56 |
| category:conjunctive              |       0.724 |    0.642 |  113 |   43 |   63 |
| category:exception                |       0.868 |    0.419 |   99 |   15 |  137 |
| category:negation                 |       0.401 |    0.387 |   55 |   82 |   87 |
| category:neutral                  |       0.992 |    0.847 | 3971 |   31 |  715 |
| category:prerequisite             |       0     |    0     |    0 |  312 |  147 |
| category:rule                     |       0.471 |    0.857 |  257 |  289 |   43 |
| category:temporal                 |       0.354 |    1     |  146 |  267 |    0 |
| category:threshold                |       0.86  |    0.811 |  355 |   58 |   83 |
| constraint vs neutral             |       0.703 |    0.982 | 1690 |  715 |   31 |
| dependency edges                  |       0.674 |    0.425 |  159 |   77 |  215 |
| M vs gold minimal set (Section 3) |       0.171 |    0.451 |  120 |  581 |  146 |
| M vs certifying set               |       0.603 |    0.496 |  423 |  278 |  429 |
| M vs gold critical spans          |       0.228 |    0.469 |  160 |  541 |  181 |

Mandatory set by rho_min. On an overrun, the budget is raised to the length of cl(M) and flagged (Section 4.4):

|   rho_min |   critical recall |   mean |M| |   overrun rate r=0.2 |   mean budget / B0 when overrun r=0.2 |   overrun rate r=0.4 |   mean budget / B0 when overrun r=0.4 |   overrun rate r=0.6 |   mean budget / B0 when overrun r=0.6 |
|----------:|------------------:|-----------:|---------------------:|--------------------------------------:|---------------------:|--------------------------------------:|---------------------:|--------------------------------------:|
|       0.2 |             0.847 |      4.44  |                0.64  |                                 1.866 |                0.233 |                                 1.248 |                0.027 |                                 1.058 |
|       0.3 |             0.813 |      3.51  |                0.52  |                                 1.79  |                0.147 |                                 1.231 |                0.013 |                                 1.013 |
|       0.4 |             0.681 |      2.337 |                0.357 |                                 1.578 |                0.047 |                                 1.094 |                0     |                               nan     |
|       0.5 |             0.336 |      1.127 |                0.193 |                                 1.429 |                0.007 |                                 1.022 |                0     |                               nan     |
|       0.6 |             0.106 |      0.293 |                0.03  |                                 1.13  |                0     |                               nan     |                0     |                               nan     |
|       0.7 |             0     |      0.007 |                0     |                               nan     |                0     |                               nan     |                0     |                               nan     |

Greedy vs exact ILP (short instances; score = omega + eta * rho; gap only where cl(M) fits B_0):

|   r |   n |   ILP_feasible |   mean_gap |   max_gap |
|----:|----:|---------------:|-----------:|----------:|
| 0.2 | 105 |         0.181  |     0      |    0      |
| 0.4 | 105 |         0.8667 |     0.0105 |    0.1175 |
| 0.6 | 105 |         1      |     0.0085 |    0.0648 |

Encoder tokens per instance: 363
