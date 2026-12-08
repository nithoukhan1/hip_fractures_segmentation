# Interpretability tests: A3_geometry_s3026, A1_m0_deletion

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

## 2. Region deletion vs control: A1_m0_deletion

| Part | Fractured femurs | ΔP(fracture): deletion / control, mean (median); Wilcoxon p | ΔP(true class): deletion / control, mean (median); Wilcoxon p | Correct decisions lost: deletion / control (McNemar p) | Wrong ones fixed: deletion / control | Same as metrics.json |
|---|---|---|---|---|---|---|
| OOF | 680 | -0.199 (-0.028) / -0.003 (-0.000); < .001 | -0.442 (-0.444) / +0.001 (-0.000); < .001 | 274 (48.8%) / 8 (1.4%) of 562 (< .001) | 18 / 3 of 118 | True |
| test ensemble | 145 | -0.226 (-0.113) / -0.002 (-0.000); < .001 | -0.476 (-0.492) / +0.006 (-0.000); < .001 | 62 (52.5%) / 1 (0.8%) of 118 (< .001) | 1 / 2 of 27 | True |

Correct decisions lost, per true class (deletion / control, of those correct at base):

| Part | 2AB | 2CD | 3AB | 3CDE | 4 |
|---|---|---|---|---|---|
| OOF | 21 / 2 of 35 | 35 / 4 of 233 | 84 / 2 of 103 | 124 / 0 of 164 | 10 / 0 of 27 |
| test ensemble | 5 / 0 of 7 | 2 / 0 of 41 | 25 / 0 of 32 | 28 / 1 of 32 | 2 / 0 of 6 |

Where the control went (fractured femurs; test: each of the 5 fold models' own deletion): OOF: dimmer 13, matched 649, no_region 17, none 1; test ensemble: dimmer 6, matched 700, no_region 9, none 10.

## 2b. Paired deletion comparison (Analysis/06 §13): A3_geometry_s3026 (A) vs A1_m0_deletion (B)

Femurs: fractured, classified correctly at base by both runs. Share lost = becomes wrong under deletion. McNemar on the femurs only one run loses (mid-p decides); difference A − B with a cluster-bootstrap 95% interval. ΔP(true class): all fractured femurs, Wilcoxon (Pratt).

| Part | Both correct | Lost: A / B (share) | Only A lost / only B lost | Difference A − B (95% CI) | p (mid-p; exact) | Control lost: A / B | ΔP(true class): A / B; Wilcoxon p |
|---|---|---|---|---|---|---|---|
| OOF | 534 | 372 (69.7%) / 257 (48.1%) | 136 / 21 | +21.5 points (+17.2 to +25.8) | < .001; < .001 | 4 / 4 | -0.630 / -0.442; < .001 |
| test ensemble | 113 | 74 (65.5%) / 58 (51.3%) | 18 / 2 | +14.2 points (+7.1 to +21.3) | < .001; < .001 | 1 / 1 | -0.653 / -0.476; < .001 |

Each run's own control loss out of fold (of its own correct fractured femurs): A3_geometry_s3026 0.9%, A1_m0_deletion 1.4%.
**Verdict by the rule of §13:** A depends on the region more than B (OOF p < .05, test the same direction).

## 3. Risk-coverage: setting aside the least confident decisions

| Run | Part | Errors | Errors among the 10% least confident (95% CI) | Error rate: all → the 90% kept | AURC (best possible) |
|---|---|---|---|---|---|
| A3_geometry_s3026 | OOF | 128 of 1043 | 54 = 42.2% (34.7–49.6%) | 12.3% → 7.9% | 0.036 (0.008) |
| A3_geometry_s3026 | test ensemble | 32 of 210 | 14 = 43.8% (31.8–59.3%) | 15.2% → 9.5% | 0.032 (0.013) |
| A1_m0_deletion | OOF | 122 of 1043 | 44 = 36.1% (29.0–43.0%) | 11.7% → 8.3% | 0.040 (0.007) |
| A1_m0_deletion | test ensemble | 31 of 210 | 12 = 38.7% (22.9–53.3%) | 14.8% → 10.1% | 0.064 (0.012) |

Confidence = the probability of the decided class (raw, before temperature scaling). Flagging at random would catch 10% of the errors on average.
