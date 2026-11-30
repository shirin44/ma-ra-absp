# Extractor and selection evaluation

Run: 2026-11-30 21:51, git 98f7c7774c96efdb75e83fb27f575c9b979673df, seed 20261130, data/main.jsonl

## train (n=450, phrase set: dev)

|                          |   precision |   recall |   tp |   fp |   fn |
|:-------------------------|------------:|---------:|-----:|-----:|-----:|
| category:authorization   |       1     |    1     |  244 |    0 |    0 |
| category:conjunctive     |       1     |    1     |  257 |    0 |    0 |
| category:exception       |       1     |    1     |  356 |    0 |    0 |
| category:negation        |       1     |    1     |  181 |    0 |    0 |
| category:neutral         |       1     |    1     | 7074 |    0 |    0 |
| category:prerequisite    |       1     |    1     |  230 |    0 |    0 |
| category:rule            |       1     |    1     |  450 |    0 |    0 |
| category:temporal        |       1     |    1     |  221 |    0 |    0 |
| category:threshold       |       1     |    1     |  683 |    0 |    0 |
| constraint vs neutral    |       1     |    1     | 2622 |    0 |    0 |
| dependency edges         |       0.844 |    0.815 |  480 |   89 |  109 |
| M vs gold minimal set    |       0.497 |    0.944 | 1241 | 1255 |   74 |
| M vs gold critical spans |       0.185 |    0.918 |  462 | 2034 |   41 |

## dev (n=163, phrase set: dev)

|                          |   precision |   recall |   tp |   fp |   fn |
|:-------------------------|------------:|---------:|-----:|-----:|-----:|
| category:authorization   |       1     |    1     |   86 |    0 |    0 |
| category:conjunctive     |       1     |    1     |   73 |    0 |    0 |
| category:exception       |       1     |    1     |  141 |    0 |    0 |
| category:negation        |       1     |    1     |   85 |    0 |    0 |
| category:neutral         |       1     |    1     | 2590 |    0 |    0 |
| category:prerequisite    |       1     |    1     |   76 |    0 |    0 |
| category:rule            |       1     |    1     |  163 |    0 |    0 |
| category:temporal        |       1     |    1     |   85 |    0 |    0 |
| category:threshold       |       1     |    1     |  249 |    0 |    0 |
| constraint vs neutral    |       1     |    1     |  958 |    0 |    0 |
| dependency edges         |       0.753 |    0.714 |  162 |   53 |   65 |
| M vs gold minimal set    |       0.543 |    0.964 |  485 |  409 |   18 |
| M vs gold critical spans |       0.168 |    0.92  |  150 |  744 |   13 |

## calibration (n=136, phrase set: dev)

|                          |   precision |   recall |   tp |   fp |   fn |
|:-------------------------|------------:|---------:|-----:|-----:|-----:|
| category:authorization   |       1     |    1     |   58 |    0 |    0 |
| category:conjunctive     |       1     |    1     |   70 |    0 |    0 |
| category:exception       |       1     |    1     |   97 |    0 |    0 |
| category:negation        |       1     |    1     |   76 |    0 |    0 |
| category:neutral         |       1     |    1     | 2122 |    0 |    0 |
| category:prerequisite    |       1     |    1     |   66 |    0 |    0 |
| category:rule            |       1     |    1     |  136 |    0 |    0 |
| category:temporal        |       1     |    1     |   62 |    0 |    0 |
| category:threshold       |       1     |    1     |  190 |    0 |    0 |
| constraint vs neutral    |       1     |    1     |  755 |    0 |    0 |
| dependency edges         |       0.904 |    0.815 |  123 |   13 |   28 |
| M vs gold minimal set    |       0.457 |    0.997 |  342 |  406 |    1 |
| M vs gold critical spans |       0.197 |    1     |  147 |  601 |    0 |

## test (n=451, phrase set: test)

|                          |   precision |   recall |   tp |   fp |   fn |
|:-------------------------|------------:|---------:|-----:|-----:|-----:|
| category:authorization   |       0     |    0     |    0 |   42 |  223 |
| category:conjunctive     |     nan     |    0     |    0 |    0 |  197 |
| category:exception       |     nan     |    0     |    0 |    0 |  360 |
| category:negation        |     nan     |    0     |    0 |    0 |  238 |
| category:neutral         |       0.73  |    1     | 6990 | 2584 |    0 |
| category:prerequisite    |     nan     |    0     |    0 |    0 |  233 |
| category:rule            |     nan     |    0     |    0 |    0 |  451 |
| category:temporal        |     nan     |    0     |    0 |    0 |  231 |
| category:threshold       |     nan     |    0     |    0 |    0 |  693 |
| constraint vs neutral    |       1     |    0.016 |   42 |    0 | 2584 |
| dependency edges         |     nan     |    0     |    0 |    0 |  602 |
| M vs gold minimal set    |       0.368 |    0.011 |   14 |   24 | 1316 |
| M vs gold critical spans |       0.132 |    0.01  |    5 |   33 |  495 |

## Greedy vs exact ILP (short dev instances)

Gap = 1 - greedy score / ILP score, only where cl(M) fits the budget.

|   ratio |   n |   cl_M_fits |   mean_gap |   max_gap |
|--------:|----:|------------:|-----------:|----------:|
|     0.2 |  54 |      0      |   nan      |  nan      |
|     0.4 |  54 |      0      |   nan      |  nan      |
|     0.6 |  54 |      0.7037 |     0.0012 |    0.0232 |
