# Interpretability tests: A3_segformer, S09_segformer_plainhead

Decisions at each run's OOF threshold. Femurs: OOF 1,043 (680 fractured); test ensemble 210 (145 fractured).
Intervals: cluster bootstrap over x-rays (2000 resamples); randomisation test for macro-F1 (5000 swaps of whole x-rays); seed 2026.

## 1. Oracle test: the heads get the released mask

| Run | Part | Correct: base → oracle (McNemar p) | Macro-F1: base → oracle (p) | Garden I-II recall: base → oracle | Fractured, wrong at base: fixed | Fractured, correct at base: lost | Same as metrics.json |
|---|---|---|---|---|---|---|---|
| A3_segformer | OOF | 899 → 915 (< .001) | 0.791 → 0.814 (.003) | 0.526 → 0.561 | 13 of 140 | 1 of 540 | True |
| A3_segformer | test ensemble | 182 → 180 (.625) | 0.783 → 0.774 (.589) | 0.312 → 0.375 | 1 of 28 | 3 of 117 | True |

## 2. Region deletion vs control: A3_segformer

| Part | Fractured femurs | ΔP(fracture): deletion / control, mean (median); Wilcoxon p | ΔP(true class): deletion / control, mean (median); Wilcoxon p | Correct decisions lost: deletion / control (McNemar p) | Wrong ones fixed: deletion / control | Same as metrics.json |
|---|---|---|---|---|---|---|
| OOF | 680 | -0.629 (-0.897) / -0.001 (+0.000); < .001 | -0.696 (-0.990) / -0.004 (-0.000); < .001 | 509 (94.3%) / 6 (1.1%) of 540 (< .001) | 11 / 4 of 140 | True |
| test ensemble | 145 | -0.609 (-0.656) / -0.002 (+0.000); < .001 | -0.725 (-0.887) / +0.006 (+0.000); < .001 | 115 (98.3%) / 1 (0.9%) of 117 (< .001) | 0 / 2 of 28 | True |

Correct decisions lost, per true class (deletion / control, of those correct at base):

| Part | 2AB | 2CD | 3AB | 3CDE | 4 |
|---|---|---|---|---|---|
| OOF | 30 / 0 of 30 | 201 / 4 of 221 | 100 / 2 of 101 | 157 / 0 of 163 | 21 / 0 of 25 |
| test ensemble | 5 / 0 of 5 | 39 / 0 of 40 | 31 / 0 of 31 | 35 / 1 of 35 | 5 / 0 of 6 |

Where the control went (fractured femurs; test: each of the 5 fold models' own deletion): OOF: dimmer 19, matched 643, no_region 14, none 4; test ensemble: dimmer 10, matched 693, no_region 10, none 12.

## 2. Region deletion vs control: S09_segformer_plainhead

| Part | Fractured femurs | ΔP(fracture): deletion / control, mean (median); Wilcoxon p | ΔP(true class): deletion / control, mean (median); Wilcoxon p | Correct decisions lost: deletion / control (McNemar p) | Wrong ones fixed: deletion / control | Same as metrics.json |
|---|---|---|---|---|---|---|
| OOF | 680 | -0.377 (-0.095) / -0.002 (-0.000); < .001 | -0.635 (-0.950) / -0.002 (-0.000); < .001 | 430 (78.5%) / 1 (0.2%) of 548 (< .001) | 20 / 5 of 132 | True |
| test ensemble | 145 | -0.413 (-0.379) / +0.000 (-0.000); < .001 | -0.618 (-0.730) / +0.002 (+0.000); < .001 | 83 (69.7%) / 0 (0.0%) of 119 (< .001) | 7 / 1 of 26 | True |

Correct decisions lost, per true class (deletion / control, of those correct at base):

| Part | 2AB | 2CD | 3AB | 3CDE | 4 |
|---|---|---|---|---|---|
| OOF | 24 / 0 of 33 | 160 / 0 of 226 | 86 / 1 of 99 | 141 / 0 of 162 | 19 / 0 of 28 |
| test ensemble | 2 / 0 of 5 | 20 / 0 of 41 | 31 / 0 of 33 | 26 / 0 of 33 | 4 / 0 of 7 |

Where the control went (fractured femurs; test: each of the 5 fold models' own deletion): OOF: dimmer 19, matched 637, no_region 20, none 4; test ensemble: dimmer 9, matched 692, no_region 11, none 13.

## 2b. Paired deletion comparison (Analysis/06 §13): A3_segformer (A) vs S09_segformer_plainhead (B)

Femurs: fractured, classified correctly at base by both runs. Share lost = becomes wrong under deletion. McNemar on the femurs only one run loses (mid-p decides); difference A − B with a cluster-bootstrap 95% interval. ΔP(true class): all fractured femurs, Wilcoxon (Pratt).

| Part | Both correct | Lost: A / B (share) | Only A lost / only B lost | Difference A − B (95% CI) | p (mid-p; exact) | Control lost: A / B | ΔP(true class): A / B; Wilcoxon p |
|---|---|---|---|---|---|---|---|
| OOF | 513 | 484 (94.3%) / 402 (78.4%) | 94 / 12 | +16.0 points (+12.4 to +19.5) | < .001; < .001 | 3 / 1 | -0.696 / -0.635; < .001 |
| test ensemble | 113 | 111 (98.2%) / 79 (69.9%) | 32 / 0 | +28.3 points (+20.4 to +36.3) | < .001; < .001 | 0 / 0 | -0.725 / -0.618; < .001 |

Each run's own control loss out of fold (of its own correct fractured femurs): A3_segformer 1.1%, S09_segformer_plainhead 0.2%.
**Verdict by the rule of §13:** A depends on the region more than B (OOF p < .05, test the same direction).

## 3. Risk-coverage: setting aside the least confident decisions

| Run | Part | Errors | Errors among the 10% least confident (95% CI) | Error rate: all → the 90% kept | AURC (best possible) |
|---|---|---|---|---|---|
| A3_segformer | OOF | 144 of 1043 | 50 = 34.7% (29.2–42.0%) | 13.8% → 10.0% | 0.050 (0.010) |
| A3_segformer | test ensemble | 28 of 210 | 13 = 46.4% (31.4–63.6%) | 13.3% → 7.9% | 0.030 (0.010) |
| S09_segformer_plainhead | OOF | 138 of 1043 | 48 = 34.8% (27.5–40.8%) | 13.2% → 9.6% | 0.038 (0.009) |
| S09_segformer_plainhead | test ensemble | 27 of 210 | 8 = 29.6% (15.4–45.0%) | 12.9% → 10.1% | 0.032 (0.009) |

Confidence = the probability of the decided class (raw, before temperature scaling). Flagging at random would catch 10% of the errors on average.
