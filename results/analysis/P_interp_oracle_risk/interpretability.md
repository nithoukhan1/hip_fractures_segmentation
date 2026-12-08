# Interpretability tests: A3_geometry, A3_geometry_s3026, A3_geometry_s4026, A3G_geometry_no_region, S10_m0_convnext_unet

Decisions at each run's OOF threshold. Femurs: OOF 1,043 (680 fractured); test ensemble 210 (145 fractured).
Intervals: cluster bootstrap over x-rays (2000 resamples); randomisation test for macro-F1 (5000 swaps of whole x-rays); seed 2026.

## 1. Oracle test: the heads get the released mask

| Run | Part | Correct: base → oracle (McNemar p) | Macro-F1: base → oracle (p) | Garden I-II recall: base → oracle | Fractured, wrong at base: fixed | Fractured, correct at base: lost | Same as metrics.json |
|---|---|---|---|---|---|---|---|
| A3_geometry | OOF | 927 → 937 (.087) | 0.838 → 0.845 (.394) | 0.684 → 0.614 | 9 of 106 | 9 of 574 | True |
| A3_geometry | test ensemble | 180 → 186 (.109) | 0.786 → 0.815 (.246) | 0.312 → 0.375 | 2 of 24 | 2 of 121 | True |
| A3_geometry_s3026 | OOF | 915 → 933 (< .001) | 0.821 → 0.834 (.086) | 0.649 → 0.614 | 12 of 117 | 4 of 563 | True |
| A3_geometry_s3026 | test ensemble | 178 → 186 (.008) | 0.774 → 0.822 (.008) | 0.312 → 0.375 | 3 of 27 | 0 of 118 | True |
| A3_geometry_s4026 | OOF | 923 → 929 (.263) | 0.827 → 0.837 (.261) | 0.579 → 0.544 | 10 of 117 | 7 of 563 | True |
| A3_geometry_s4026 | test ensemble | 183 → 182 (1.000) | 0.792 → 0.799 (1.000) | 0.250 → 0.312 | 1 of 27 | 2 of 118 | True |
| A3G_geometry_no_region | OOF | 912 → 912 (1.000) | 0.811 → 0.811 (1.000) | 0.632 → 0.632 | 0 of 124 | 0 of 556 | True |
| A3G_geometry_no_region | test ensemble | 183 → 184 (1.000) | 0.801 → 0.804 (1.000) | 0.438 → 0.438 | 0 of 26 | 0 of 119 | True |

## 2. Region deletion vs control: A3_geometry_s3026

| Part | Fractured femurs | ΔP(fracture): deletion / control, mean (median); Wilcoxon p | ΔP(true class): deletion / control, mean (median); Wilcoxon p | Correct decisions lost: deletion / control (McNemar p) | Wrong ones fixed: deletion / control | Same as metrics.json |
|---|---|---|---|---|---|---|
| OOF | 680 | -0.497 (-0.500) / -0.002 (-0.000); < .001 | -0.630 (-0.961) / +0.001 (-0.000); < .001 | 399 (70.9%) / 5 (0.9%) of 563 (< .001) | 19 / 4 of 117 | True |
| test ensemble | 145 | -0.500 (-0.508) / -0.003 (-0.000); < .001 | -0.653 (-0.782) / -0.001 (-0.000); < .001 | 79 (66.9%) / 1 (0.8%) of 118 (< .001) | 1 / 1 of 27 | True |

Correct decisions lost, per true class (deletion / control, of those correct at base):

| Part | 2AB | 2CD | 3AB | 3CDE | 4 |
|---|---|---|---|---|---|
| OOF | 34 / 2 of 37 | 73 / 2 of 228 | 100 / 0 of 102 | 167 / 1 of 168 | 25 / 0 of 28 |
| test ensemble | 4 / 0 of 5 | 5 / 0 of 41 | 29 / 0 of 31 | 34 / 1 of 34 | 7 / 0 of 7 |

Where the control went (fractured femurs; test: each of the 5 fold models' own deletion): OOF: dimmer 12, matched 657, no_region 10, none 1; test ensemble: dimmer 6, matched 702, no_region 8, none 9.

## 2. Region deletion vs control: A3_geometry_s4026

| Part | Fractured femurs | ΔP(fracture): deletion / control, mean (median); Wilcoxon p | ΔP(true class): deletion / control, mean (median); Wilcoxon p | Correct decisions lost: deletion / control (McNemar p) | Wrong ones fixed: deletion / control | Same as metrics.json |
|---|---|---|---|---|---|---|
| OOF | 680 | -0.461 (-0.318) / -0.004 (-0.000); < .001 | -0.616 (-0.964) / -0.007 (-0.000); < .001 | 429 (76.2%) / 6 (1.1%) of 563 (< .001) | 16 / 3 of 117 | True |
| test ensemble | 145 | -0.463 (-0.427) / -0.002 (-0.000); < .001 | -0.645 (-0.721) / -0.001 (-0.000); < .001 | 89 (75.4%) / 0 (0.0%) of 118 (< .001) | 0 / 0 of 27 | True |

Correct decisions lost, per true class (deletion / control, of those correct at base):

| Part | 2AB | 2CD | 3AB | 3CDE | 4 |
|---|---|---|---|---|---|
| OOF | 31 / 1 of 33 | 102 / 4 of 228 | 107 / 1 of 107 | 165 / 0 of 170 | 24 / 0 of 25 |
| test ensemble | 4 / 0 of 4 | 13 / 0 of 41 | 30 / 0 of 31 | 34 / 0 of 34 | 8 / 0 of 8 |

Where the control went (fractured femurs; test: each of the 5 fold models' own deletion): OOF: dimmer 17, matched 651, no_region 10, none 2; test ensemble: dimmer 7, matched 701, no_region 11, none 6.

## 3. Risk-coverage: setting aside the least confident decisions

| Run | Part | Errors | Errors among the 10% least confident (95% CI) | Error rate: all → the 90% kept | AURC (best possible) |
|---|---|---|---|---|---|
| A3_geometry | OOF | 116 of 1043 | 45 = 38.8% (31.5–46.8%) | 11.1% → 7.6% | 0.035 (0.006) |
| A3_geometry | test ensemble | 30 of 210 | 13 = 43.3% (31.4–61.5%) | 14.3% → 9.0% | 0.035 (0.011) |
| A3_geometry_s3026 | OOF | 128 of 1043 | 54 = 42.2% (34.7–49.6%) | 12.3% → 7.9% | 0.036 (0.008) |
| A3_geometry_s3026 | test ensemble | 32 of 210 | 14 = 43.8% (31.8–59.3%) | 15.2% → 9.5% | 0.032 (0.013) |
| A3_geometry_s4026 | OOF | 120 of 1043 | 51 = 42.5% (35.0–49.6%) | 11.5% → 7.4% | 0.035 (0.007) |
| A3_geometry_s4026 | test ensemble | 27 of 210 | 11 = 40.7% (25.8–59.1%) | 12.9% → 8.5% | 0.027 (0.009) |
| A3G_geometry_no_region | OOF | 131 of 1043 | 53 = 40.5% (33.6–47.1%) | 12.6% → 8.3% | 0.045 (0.008) |
| A3G_geometry_no_region | test ensemble | 27 of 210 | 8 = 29.6% (12.9–48.2%) | 12.9% → 10.1% | 0.039 (0.009) |
| S10_m0_convnext_unet | OOF | 121 of 1043 | 43 = 35.5% (27.3–41.9%) | 11.6% → 8.3% | 0.035 (0.007) |
| S10_m0_convnext_unet | test ensemble | 28 of 210 | 9 = 32.1% (20.6–50.0%) | 13.3% → 10.1% | 0.053 (0.010) |

Confidence = the probability of the decided class (raw, before temperature scaling). Flagging at random would catch 10% of the errors on average.
