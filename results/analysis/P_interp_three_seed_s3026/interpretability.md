# Interpretability tests: A3_geometry_s3026, S10_m0_convnext_unet_s3026

Decisions at each run's OOF threshold. Femurs: OOF 1,043 (680 fractured); test ensemble 210 (145 fractured).
Intervals: cluster bootstrap over x-rays (2000 resamples); randomisation test for macro-F1 (5000 swaps of whole x-rays); seed 2026.

## 1. Oracle test: the heads get the released mask

| Run | Part | Correct: base → oracle (McNemar p) | Macro-F1: base → oracle (p) | Garden I-II recall: base → oracle | Fractured, wrong at base: fixed | Fractured, correct at base: lost | Same as metrics.json |
|---|---|---|---|---|---|---|---|
| A3_geometry_s3026 | OOF | 915 → 933 (< .001) | 0.821 → 0.834 (.086) | 0.649 → 0.614 | 12 of 117 | 4 of 563 | True |
| A3_geometry_s3026 | test ensemble | 178 → 186 (.008) | 0.774 → 0.822 (.008) | 0.312 → 0.375 | 3 of 27 | 0 of 118 | True |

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

## 2. Region deletion vs control: S10_m0_convnext_unet_s3026

| Part | Fractured femurs | ΔP(fracture): deletion / control, mean (median); Wilcoxon p | ΔP(true class): deletion / control, mean (median); Wilcoxon p | Correct decisions lost: deletion / control (McNemar p) | Wrong ones fixed: deletion / control | Same as metrics.json |
|---|---|---|---|---|---|---|
| OOF | 680 | -0.127 (-0.007) / +0.000 (+0.000); < .001 | -0.446 (-0.336) / -0.001 (-0.000); < .001 | 306 (54.9%) / 5 (0.9%) of 557 (< .001) | 14 / 5 of 123 | True |
| test ensemble | 145 | -0.179 (-0.044) / -0.001 (-0.000); < .001 | -0.482 (-0.519) / -0.001 (-0.000); < .001 | 68 (57.6%) / 2 (1.7%) of 118 (< .001) | 0 / 0 of 27 | True |

Correct decisions lost, per true class (deletion / control, of those correct at base):

| Part | 2AB | 2CD | 3AB | 3CDE | 4 |
|---|---|---|---|---|---|
| OOF | 28 / 0 of 34 | 25 / 2 of 229 | 95 / 1 of 108 | 143 / 2 of 161 | 15 / 0 of 25 |
| test ensemble | 2 / 0 of 3 | 0 / 0 of 41 | 30 / 0 of 34 | 32 / 2 of 32 | 4 / 0 of 8 |

Where the control went (fractured femurs; test: each of the 5 fold models' own deletion): OOF: dimmer 14, matched 647, no_region 16, none 3; test ensemble: dimmer 11, matched 691, no_region 13, none 10.

## 2b. Paired deletion comparison (Analysis/06 §13): A3_geometry_s3026 (A) vs S10_m0_convnext_unet_s3026 (B)

Femurs: fractured, classified correctly at base by both runs. Share lost = becomes wrong under deletion. McNemar on the femurs only one run loses (mid-p decides); difference A − B with a cluster-bootstrap 95% interval. ΔP(true class): all fractured femurs, Wilcoxon (Pratt).

| Part | Both correct | Lost: A / B (share) | Only A lost / only B lost | Difference A − B (95% CI) | p (mid-p; exact) | Control lost: A / B | ΔP(true class): A / B; Wilcoxon p |
|---|---|---|---|---|---|---|---|
| OOF | 529 | 369 (69.8%) / 288 (54.4%) | 96 / 15 | +15.3 points (+11.7 to +19.1) | < .001; < .001 | 3 / 4 | -0.630 / -0.446; < .001 |
| test ensemble | 114 | 75 (65.8%) / 64 (56.1%) | 11 / 0 | +9.6 points (+4.4 to +15.8) | < .001; < .001 | 0 / 2 | -0.653 / -0.482; < .001 |

Each run's own control loss out of fold (of its own correct fractured femurs): A3_geometry_s3026 0.9%, S10_m0_convnext_unet_s3026 0.9%.
**Verdict by the rule of §13:** A depends on the region more than B (OOF p < .05, test the same direction).

## 3. Risk-coverage: setting aside the least confident decisions

| Run | Part | Errors | Errors among the 10% least confident (95% CI) | Error rate: all → the 90% kept | AURC (best possible) |
|---|---|---|---|---|---|
| A3_geometry_s3026 | OOF | 128 of 1043 | 54 = 42.2% (34.7–49.6%) | 12.3% → 7.9% | 0.036 (0.008) |
| A3_geometry_s3026 | test ensemble | 32 of 210 | 14 = 43.8% (31.8–59.3%) | 15.2% → 9.5% | 0.032 (0.013) |
| S10_m0_convnext_unet_s3026 | OOF | 125 of 1043 | 47 = 37.6% (30.6–44.8%) | 12.0% → 8.3% | 0.039 (0.008) |
| S10_m0_convnext_unet_s3026 | test ensemble | 30 of 210 | 10 = 33.3% (18.5–48.4%) | 14.3% → 10.6% | 0.042 (0.011) |

Confidence = the probability of the decided class (raw, before temperature scaling). Flagging at random would catch 10% of the errors on average.
