# EXPLORATORY, post-hoc: P2 vs ABSP on the finished H2 test results

Requested after the H2 results had been seen, including that P2's loss was lower. It has no pass/fail criterion, is not corrected for multiple comparisons, and does not change the H2 verdict. Both methods start from different evidence, so this is not evidence that learned acquisition helps: P1, which makes no acquisitions, also differs from ABSP. Negative differences favour P2. Intervals are 95% paired cluster bootstrap intervals (10,000 resamples, 404 cases). Coverage is for the native decisions.

|     r | measure              |    P2 |   ABSP |   P2 - ABSP |   ci_low |   ci_high |   P2 coverage |   ABSP coverage |
|------:|:---------------------|------:|-------:|------------:|---------:|----------:|--------------:|----------------:|
| 0.200 | native loss          | 0.733 |  0.839 |      -0.106 |   -0.171 |    -0.027 |         0.213 |           0.092 |
| 0.200 | loss at 50% coverage | 0.745 |  0.842 |      -0.097 |   -0.209 |     0.032 |         0.213 |           0.092 |
| 0.400 | native loss          | 0.713 |  0.812 |      -0.099 |   -0.153 |    -0.033 |         0.215 |           0.144 |
| 0.400 | loss at 50% coverage | 0.673 |  0.770 |      -0.097 |   -0.192 |     0.017 |         0.215 |           0.144 |
| 0.600 | native loss          | 0.730 |  0.804 |      -0.074 |   -0.126 |    -0.007 |         0.193 |           0.146 |
| 0.600 | loss at 50% coverage | 0.693 |  0.775 |      -0.082 |   -0.172 |     0.025 |         0.193 |           0.146 |
