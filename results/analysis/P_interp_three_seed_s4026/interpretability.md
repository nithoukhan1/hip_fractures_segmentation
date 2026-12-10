# Interpretability tests: A3_geometry_s4026, S10_m0_convnext_unet_s4026

Decisions at each run's OOF threshold. Femurs: OOF 1,043 (680 fractured); test ensemble 210 (145 fractured).
Intervals: cluster bootstrap over x-rays (2000 resamples); randomisation test for macro-F1 (5000 swaps of whole x-rays); seed 2026.

## 1. Oracle test: the heads get the released mask

| Run | Part | Correct: base → oracle (McNemar p) | Macro-F1: base → oracle (p) | Garden I-II recall: base → oracle | Fractured, wrong at base: fixed | Fractured, correct at base: lost | Same as metrics.json |
|---|---|---|---|---|---|---|---|
| A3_geometry_s4026 | OOF | 923 → 929 (.263) | 0.827 → 0.837 (.261) | 0.579 → 0.544 | 10 of 117 | 7 of 563 | True |
| A3_geometry_s4026 | test ensemble | 183 → 182 (1.000) | 0.792 → 0.799 (1.000) | 0.250 → 0.312 | 1 of 27 | 2 of 118 | True |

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

## 2. Region deletion vs control: S10_m0_convnext_unet_s4026

| Part | Fractured femurs | ΔP(fracture): deletion / control, mean (median); Wilcoxon p | ΔP(true class): deletion / control, mean (median); Wilcoxon p | Correct decisions lost: deletion / control (McNemar p) | Wrong ones fixed: deletion / control | Same as metrics.json |
|---|---|---|---|---|---|---|
| OOF | 680 | -0.176 (-0.014) / -0.005 (-0.000); < .001 | -0.474 (-0.560) / -0.009 (-0.000); < .001 | 324 (57.7%) / 8 (1.4%) of 562 (< .001) | 20 / 5 of 118 | True |
| test ensemble | 145 | -0.209 (-0.081) / +0.002 (-0.000); < .001 | -0.499 (-0.539) / +0.002 (-0.000); < .001 | 71 (59.7%) / 2 (1.7%) of 119 (< .001) | 1 / 1 of 26 | True |

Correct decisions lost, per true class (deletion / control, of those correct at base):

| Part | 2AB | 2CD | 3AB | 3CDE | 4 |
|---|---|---|---|---|---|
| OOF | 30 / 2 of 35 | 34 / 3 of 227 | 95 / 0 of 108 | 150 / 3 of 166 | 15 / 0 of 26 |
| test ensemble | 5 / 0 of 6 | 2 / 0 of 41 | 28 / 0 of 33 | 33 / 2 of 33 | 3 / 0 of 6 |

Where the control went (fractured femurs; test: each of the 5 fold models' own deletion): OOF: dimmer 14, matched 651, no_region 13, none 2; test ensemble: dimmer 7, matched 695, no_region 13, none 10.

## 2b. Paired deletion comparison (Analysis/06 §13): A3_geometry_s4026 (A) vs S10_m0_convnext_unet_s4026 (B)

Femurs: fractured, classified correctly at base by both runs. Share lost = becomes wrong under deletion. McNemar on the femurs only one run loses (mid-p decides); difference A − B with a cluster-bootstrap 95% interval. ΔP(true class): all fractured femurs, Wilcoxon (Pratt).

| Part | Both correct | Lost: A / B (share) | Only A lost / only B lost | Difference A − B (95% CI) | p (mid-p; exact) | Control lost: A / B | ΔP(true class): A / B; Wilcoxon p |
|---|---|---|---|---|---|---|---|
| OOF | 537 | 407 (75.8%) / 305 (56.8%) | 121 / 19 | +19.0 points (+15.1 to +23.1) | < .001; < .001 | 5 / 4 | -0.616 / -0.474; < .001 |
| test ensemble | 114 | 85 (74.6%) / 66 (57.9%) | 20 / 1 | +16.7 points (+9.6 to +23.7) | < .001; < .001 | 0 / 2 | -0.645 / -0.499; < .001 |

Each run's own control loss out of fold (of its own correct fractured femurs): A3_geometry_s4026 1.1%, S10_m0_convnext_unet_s4026 1.4%.
**Verdict by the rule of §13:** A depends on the region more than B (OOF p < .05, test the same direction).

## 3. Risk-coverage: setting aside the least confident decisions

| Run | Part | Errors | Errors among the 10% least confident (95% CI) | Error rate: all → the 90% kept | AURC (best possible) |
|---|---|---|---|---|---|
| A3_geometry_s4026 | OOF | 120 of 1043 | 51 = 42.5% (35.0–49.6%) | 11.5% → 7.4% | 0.035 (0.007) |
| A3_geometry_s4026 | test ensemble | 27 of 210 | 11 = 40.7% (25.8–59.1%) | 12.9% → 8.5% | 0.027 (0.009) |
| S10_m0_convnext_unet_s4026 | OOF | 124 of 1043 | 48 = 38.7% (31.5–45.9%) | 11.9% → 8.1% | 0.029 (0.007) |
| S10_m0_convnext_unet_s4026 | test ensemble | 28 of 210 | 9 = 32.1% (16.1–48.0%) | 13.3% → 10.1% | 0.041 (0.010) |

Confidence = the probability of the decided class (raw, before temperature scaling). Flagging at random would catch 10% of the errors on average.
