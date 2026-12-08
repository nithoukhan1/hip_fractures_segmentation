# Interpretability tests: A3_geometry_s4026, A1_m0_deletion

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

## 2b. Paired deletion comparison (Analysis/06 §13): A3_geometry_s4026 (A) vs A1_m0_deletion (B)

Femurs: fractured, classified correctly at base by both runs. Share lost = becomes wrong under deletion. McNemar on the femurs only one run loses (mid-p decides); difference A − B with a cluster-bootstrap 95% interval. ΔP(true class): all fractured femurs, Wilcoxon (Pratt).

| Part | Both correct | Lost: A / B (share) | Only A lost / only B lost | Difference A − B (95% CI) | p (mid-p; exact) | Control lost: A / B | ΔP(true class): A / B; Wilcoxon p |
|---|---|---|---|---|---|---|---|
| OOF | 537 | 405 (75.4%) / 260 (48.4%) | 165 / 20 | +27.0 points (+22.7 to +31.5) | < .001; < .001 | 4 / 3 | -0.616 / -0.442; < .001 |
| test ensemble | 114 | 85 (74.6%) / 60 (52.6%) | 27 / 2 | +21.9 points (+14.0 to +29.8) | < .001; < .001 | 0 / 1 | -0.645 / -0.476; < .001 |

Each run's own control loss out of fold (of its own correct fractured femurs): A3_geometry_s4026 1.1%, A1_m0_deletion 1.4%.
**Verdict by the rule of §13:** A depends on the region more than B (OOF p < .05, test the same direction).

## 3. Risk-coverage: setting aside the least confident decisions

| Run | Part | Errors | Errors among the 10% least confident (95% CI) | Error rate: all → the 90% kept | AURC (best possible) |
|---|---|---|---|---|---|
| A3_geometry_s4026 | OOF | 120 of 1043 | 51 = 42.5% (35.0–49.6%) | 11.5% → 7.4% | 0.035 (0.007) |
| A3_geometry_s4026 | test ensemble | 27 of 210 | 11 = 40.7% (25.8–59.1%) | 12.9% → 8.5% | 0.027 (0.009) |
| A1_m0_deletion | OOF | 122 of 1043 | 44 = 36.1% (29.0–43.0%) | 11.7% → 8.3% | 0.040 (0.007) |
| A1_m0_deletion | test ensemble | 31 of 210 | 12 = 38.7% (22.9–53.3%) | 14.8% → 10.1% | 0.064 (0.012) |

Confidence = the probability of the decided class (raw, before temperature scaling). Flagging at random would catch 10% of the errors on average.
