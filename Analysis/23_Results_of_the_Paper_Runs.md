# Report 23: results of the five paper runs, judged by the fixed rule

**Date:** 2026-12-08 · **Step:** 51 · **Rule used:** `Analysis/22` section 3, committed (e14a02c) before any of these runs was launched. Nothing in the rule was changed after the results were seen.

**How to read it.** Section 1 says what was filed. Sections 2 to 9 go through the results in the order the paper will present them: the proposed model over three seeds, the main comparison table, SegFormer-B2, the seed ensemble, the ablation, explainability, FracAtlas, and the released test set. Section 10 lists the sentences the paper may and may not write. Section 11 checks the results against your original requirements, honestly. Section 12 is what comes next.

Run and folder names appear only in `backticks`; `GLOSSARY.md` maps them to full names. All numbers below come from the folders listed in each section, so every one can be traced.

---

## 0. The answer in six sentences

1. **The proposed model, SLG-Net with region geometry, is stable across three seeds:** macro-F1 .829 ± .009 and 6-class accuracy 88.4% ± 0.6 out of fold, AUC .996 in every seed. The first filed seed (.838) was the best of the three, so the paper reports the mean.
2. **By the fixed rule it is significantly better than the article's method (YOLOv8s-seg 1024) and four more of our ten baselines** on macro-F1, and than **seven of ten** on accuracy, in at least two of three seeds.
3. **It is not significantly better than its own backbone (ConvNeXt U-Net) or SegFormer-B2:** against both it is "comparable" (SegFormer: "numerically higher" on macro-F1, +.011 on average). Against DenseNet-121 it is "numerically higher, not significant".
4. **The ablation supports the design:** geometry without region pooling loses .027 macro-F1 (not significant) and its head ignores the outline completely, so the geometry only works together with region pooling.
5. **The explainability result passes the rule in both new seeds and is strong:** removing the predicted region destroys 70.9% and 76.2% of correct fracture decisions (controls: about 1%), 21.5 and 27.0 points more than the ConvNeXt U-Net (p < .001 in both).
6. **On FracAtlas (another hospital) the model keeps its HUSJA-UA threshold far better than its backbone** (specificity .82 mean vs .57) and finds 22 of 23 fractures at specificity .90 in every seed; SegFormer-B2 transfers as well or slightly better. On the released test set the model reaches 86.7% accuracy per single model and 87.6% as a seed ensemble, against the article's 86.19%.

---

## 1. What was filed

All five Kaggle runs finished with exit code 0; the four training runs also finished their FracAtlas evaluation with exit code 0. Each zip was filed with `scripts/register_run.py` (register lines 60–64), unpacked to `results/<run>/`, and its `NOTES.md` was filled in.

| Run folder | What it is | Seed | Register line |
|---|---|---|---|
| `N_fracatlas_geometry` | FracAtlas test of the filed proposed model | 2026 | 60 |
| `A3_geometry_s3026` | proposed model, second seed (oracle, deletion, FracAtlas inside) | 3026 | 61 |
| `A3_geometry_s4026` | proposed model, third seed (oracle, deletion, FracAtlas inside) | 4026 | 62 |
| `A3G_geometry_no_region` | ablation: geometry without region pooling (oracle, FracAtlas inside) | 2026 | 63 |
| `S09_segformer_b2_s3026` | SegFormer-B2, second seed (FracAtlas inside) | 3026 | 64 |

**New tools written for this step** (all read only the filed per-femur outputs; none retrains anything):

- `scripts/paper_rule_check.py` applies the two-of-three-seeds rule and writes `results/analysis/P_rule_verdict/`.
- `scripts/seed_ensemble.py` averages the three seeds of the proposed model per femur and refits the out-of-fold threshold (secondary result).
- `scripts/fracatlas_table.py` builds the FracAtlas table, including sensitivity at specificity .90.
- `scripts/all_runs_table.py` now includes the four new training runs.

---

## 2. The proposed model over three seeds

Out of fold, 1,043 femurs of 701 x-rays, five-fold cross-validation grouped by x-ray (corrected 2026-12-08: the release has no patient IDs; `Analysis/24` section 6). Source: `results/analysis/P_segformer_seed2_ablation_backbone/stats.md`.

| Metric | Seed 2026 | Seed 3026 | Seed 4026 | Mean ± SD |
|---|---|---|---|---|
| Macro-F1 (6 classes) | .838 | .821 | .827 | **.829 ± .009** |
| 6-class accuracy | 88.9% (927) | 87.7% (915) | 88.5% (923) | **88.4% ± 0.6** |
| AUC, fracture vs no fracture | .996 | .996 | .996 | **.996** |
| Dice, fractured femurs (missed = 0) | .777 | .774 | .768 | **.773 ± .005** |
| Recall of Garden I-II (rarest class) | .684 | .649 | .579 | .637 ± .054 |

**What it means.** The spread between seeds (.017 macro-F1) is about the size of the gaps to the strongest baselines. That is exactly why the rule asked for three seeds: a single seed can make a tie look like a win. The weakest class, Garden I-II (non-displaced neck fractures), moves most between seeds, which is expected with only 57 femurs of that class in all of the cross-validation data.

**The comparison runs on the same folds:**

| Model | Macro-F1 | Accuracy | Dice |
|---|---|---|---|
| ConvNeXt U-Net (the backbone) | .825 | 88.4% | .777 |
| ConvNeXt U-Net, second training (used in the deletion test) | .825 | 88.3% | .778 |
| SegFormer-B2, seed 2026 | .817 | 87.9% | .766 |
| SegFormer-B2, seed 3026 (new) | .802 | 86.8% | .766 |
| Ablation: geometry without region pooling (new) | .811 | 87.4% | .779 |

---

## 3. The main table: proposed model vs the ten baselines (the fixed rule)

**Rule (`Analysis/22` section 3.2).** For each seed, the proposed model is compared with each of the ten baselines with paired tests, and the p-values are Holm-adjusted across the ten baselines. "Significantly better" requires Holm p < .05 in at least two of the three seeds and a positive mean difference. Otherwise the wording is "numerically higher" (mean difference above .01), "comparable", or "numerically lower".

Source: `results/analysis/P_rule_verdict/verdict.md` (built from `P_A3_geometry_vs_baselines`, `P_A3_geometry_s3026_vs_baselines`, `P_A3_geometry_s4026_vs_baselines`).

| Baseline | Macro-F1 difference per seed | Seeds significant | Verdict, macro-F1 | Accuracy difference per seed | Seeds significant | Verdict, accuracy |
|---|---|---|---|---|---|---|
| YOLOv8s-seg 1024 (the article's method) | +.093, +.077, +.082 | 3 of 3 | **significantly better** | +.057, +.045, +.053 | 3 of 3 | **significantly better** |
| YOLOv8s-seg 640 | +.086, +.070, +.076 | 3 of 3 | **significantly better** | +.062, +.051, +.058 | 3 of 3 | **significantly better** |
| YOLO11s-seg 1024 | +.118, +.102, +.108 | 3 of 3 | **significantly better** | +.067, +.056, +.063 | 3 of 3 | **significantly better** |
| EfficientNet-B4 classifier | +.082, +.066, +.072 | 3 of 3 | **significantly better** | +.041, +.030, +.037 | 3 of 3 | **significantly better** |
| ConvNeXt-Tiny classifier | +.054, +.038, +.043 | 2 of 3 | **significantly better** | +.025, +.013, +.021 | 2 of 3 | **significantly better** |
| ResNet-34 U-Net | +.038, +.021, +.027 | 1 of 3 | numerically higher | +.026, +.014, +.022 | 2 of 3 | **significantly better** |
| ResNet-34 DeepLabV3+ | +.038, +.022, +.027 | 1 of 3 | numerically higher | +.027, +.015, +.023 | 2 of 3 | **significantly better** |
| DenseNet-121 classifier | +.035, +.019, +.025 | 0 of 3 | numerically higher | +.021, +.010, +.017 | 0 of 3 | numerically higher |
| SegFormer-B2 | +.020, +.004, +.010 | 0 of 3 | numerically higher | +.010, −.002, +.006 | 0 of 3 | comparable |
| ConvNeXt U-Net (the backbone) | +.012, −.004, +.001 | 0 of 3 | comparable | +.005, −.007, +.001 | 0 of 3 | comparable |

**Count:** significantly better on macro-F1 than **5 of 10** baselines and on accuracy than **7 of 10**. The mean difference is positive against all ten on macro-F1, and against nine of ten on accuracy (−.0003 against the backbone, i.e. zero).

**Dice and AUC (reported, no claim rests on them).**

- **Dice** (fractured femurs, missed = 0), across the three seeds: significantly higher than the three YOLO models, the ResNet-34 U-Net and the ResNet-34 DeepLabV3+ in 3 of 3 seeds, and than SegFormer-B2 in 2 of 3. Against the ConvNeXt U-Net it is comparable on average, but seed 4026 is significantly lower (−.009, p .007). The classifiers have no outline, so no Dice.
- **AUC** is .996 in every seed. It is significantly higher than the three YOLO models (3 of 3 seeds), and than the ConvNeXt-Tiny classifier and the ResNet-34 DeepLabV3+ (2 of 3 each). Against the others it is comparable; every strong model is already at .993–.996, so there is no room to separate them.

---

## 4. SegFormer-B2 over its two seeds

The rule asked for a second SegFormer-B2 seed because it was the strongest outside baseline, and a win against one lucky or unlucky seed would prove nothing. The second seed scored lower (.802 vs .817 macro-F1).

| Proposed model seed | vs SegFormer seed 2026 (Holm across 10) | vs SegFormer seed 3026 (single pair, raw p) |
|---|---|---|
| 2026 | +.020 macro-F1 (p .386) | +.035 (p .016), accuracy +2.1 points (p .017), Dice +.011 (p .002) |
| 3026 | +.004 (p 1.000) | +.019 (p .137) |
| 4026 | +.010 (p 1.000) | +.024 (p .089) |

**Verdict by the rule:** "significantly better than SegFormer-B2" needs a win against both of its seeds. Against seed 2026 the proposed model never wins, so the paper writes **"numerically higher than SegFormer-B2 on macro-F1 (mean +.011 and +.026 against its two seeds), not significant"**.

---

## 5. Seed ensemble (secondary result)

Averaging the three seeds of the proposed model per femur (`scripts/seed_ensemble.py`, threshold refitted out of fold). Source: `results/analysis/P_seed_ensemble_vs_baselines/`.

| Part | Correct | Accuracy | Macro-F1 |
|---|---|---|---|
| Out of fold | 928 of 1,043 | 89.0% | .834 |
| Released test set | 184 of 210 | 87.6% | .806 |

Holm-significant against the same baselines as the single seeds, plus the DenseNet-121 classifier on accuracy; comparable with the ConvNeXt U-Net and SegFormer-B2. The paper reports this as a secondary line only, because an ensemble of three models is not a fair comparison with single baselines.

---

## 6. Ablation: what each part adds

The rule (`Analysis/22` section 3.3) has no pass or fail here; every result is reported. Seed 2026 for all rows; source `P_segformer_seed2_ablation_backbone`, and `Analysis/21` for the earlier ablations.

| Model | What is removed | Macro-F1 | Accuracy | Dice | Paired against the proposed model |
|---|---|---|---|---|---|
| **SLG-Net with region geometry (proposed)** | nothing | **.838** | **88.9%** | .777 | – |
| Geometry without region pooling (new) | region pooling | .811 | 87.4% | .779 | −.027 macro-F1 (p .071), −1.4 points accuracy (p .105) |
| ConvNeXt U-Net (backbone) | region pooling and geometry | .825 | 88.4% | .777 | −.012 (p .39, Holm) |

**What the oracle test adds.** When the true outline replaces the predicted one, the "geometry without region pooling" model changes **no decision at all** (912 → 912 correct; mean change in probability .0004). Its head has learned to ignore the eight outline measurements. With region pooling, the same eight numbers do move decisions (section 7.2). So the paper's sentence is: **"geometry is used only together with region pooling; both parts are needed."** The mean of the three proposed seeds is still +.018 above the ablation, which is in the right direction but not significant.

---

## 7. Explainability

### 7.1 Region deletion: the decision depends on the outlined region (passes the rule)

Rule (`Analysis/22` section 3.4): a deletion claim needs p < .05 against the ConvNeXt U-Net (its second training, the one set up for the deletion test) in both new seeds, with control deletions below 5%. Source: `results/analysis/P_interp_s3026/`, `P_interp_s4026/`, `P_interp_oracle_risk/`.

| Seed | Correct fracture decisions lost: region deleted | Same-sized control deleted | Mean drop in P(fracture), region / control | More than the ConvNeXt U-Net (95% CI), p |
|---|---|---|---|---|
| 3026, out of fold | **70.9%** (399 of 563) | 0.9% | −.50 / −.00 | **+21.5 points** (17.2–25.8), p < .001 |
| 4026, out of fold | **76.2%** (429 of 563) | 1.1% | −.46 / −.00 | **+27.0 points** (22.7–31.5), p < .001 |
| 3026, test set | 66.9% | 0.8% | −.50 / −.00 | +14.2 points (7.1–21.3), p < .001 |
| 4026, test set | 75.4% | 0.0% | −.46 / −.00 | +21.9 points, p < .001 |

**Verdict: passes in both new seeds, both controls far below 5%.** In plain words: if the predicted fracture region is blanked out, the proposed model loses most of its correct fracture calls, while blanking an equal-sized region elsewhere changes almost nothing. The ConvNeXt U-Net loses far fewer, because its classifier looks at the whole image too. This is the paper's main explainability evidence: the model's decision is tied to the region it outlines.

### 7.2 Oracle test: a better outline gives a better decision

| Seed | Correct decisions: predicted outline → true outline (out of fold) | Test set |
|---|---|---|
| 2026 | 927 → 937 (p .087) | 180 → 186 (p .109) |
| 3026 | 915 → **933** (p < .001) | 178 → **186** (p .008) |
| 4026 | 923 → 929 (p .26) | 183 → 182 (p 1.0) |
| Ablation (geometry without region pooling) | 912 → 912 | 183 → 184 |

Every seed of the proposed model gains out of fold when given the true outline; one seed significantly. The ablation does not move at all. Reported as supporting evidence, not as a claim.

### 7.3 Risk–coverage: the model knows when it is unsure

The 10% least confident decisions hold **38.8%, 42.2% and 42.5%** of all errors (mean 41.2%; the ConvNeXt U-Net: 35.5%). Setting them aside lowers the error rate from about 11.6% to 7.6%. This is useful for a "refer to a radiologist" workflow and goes in the discussion.

---

## 8. FracAtlas: x-rays from another hospital (reported, no claim)

148 hips (23 fractured, 125 healthy), never seen in training. Each model uses the threshold it learned on HUSJA-UA. Source: `results/analysis/P_fracatlas_table/fracatlas_table.md`.

| Model | Accuracy | Sensitivity | Specificity | AUC | Sensitivity at specificity .90 | Dice |
|---|---|---|---|---|---|---|
| **Proposed, seed 2026** | .797 | 1.000 | .760 | .974 | 22 of 23 | .510 |
| **Proposed, seed 3026** | .838 | 1.000 | .808 | .976 | 22 of 23 | .521 |
| **Proposed, seed 4026** | .912 | .957 | .904 | .967 | 22 of 23 | .490 |
| **Proposed, mean** | **.849** | **.986** | **.824** | **.972** | **22 of 23** | **.507** |
| Ablation: geometry without region pooling | .541 | 1.000 | .456 | .967 | 22 of 23 | .481 |
| ConvNeXt U-Net (backbone) | .635 | 1.000 | .568 | .972 | 22 of 23 | .485 |
| Full SLG-Net (with hierarchy) | .405 | 1.000 | .296 | .967 | 21 of 23 | .494 |
| SegFormer-B2, seed 2026 / 3026 | .905 / .939 | .957 / .870 | .896 / .952 | .967 / .981 | 22 / 23 of 23 | .518 / .479 |
| ResNet-34 U-Net | .932 | .826 | .952 | .964 | 21 of 23 | .441 |
| ResNet-34 DeepLabV3+ | .932 | .783 | .960 | .969 | 22 of 23 | .454 |
| YOLOv8s-seg 1024 (the article's method) | .595 | 1.000 | .520 | .922 | 16 of 23 | .471 |
| YOLO11s-seg 1024 | .561 | .957 | .488 | .886 | 15 of 23 | .474 |
| DenseNet-121 / EfficientNet-B4 / ConvNeXt-Tiny classifiers | .655 / .777 / .635 | .957 | .600 / .744 / .576 | .956 / .959 / .956 | 22 / 22 / 21 of 23 | – |

**What it means, in three points.**

1. **Ranking power transfers for every strong model** (AUC .96–.98), but the article's YOLO method falls to .92 and finds only 16 of 23 fractures at specificity .90.
2. **The threshold transfers much better for the proposed model than for its backbone:** specificity .82 on average vs .57, with the same sensitivity. Region geometry makes the fracture score less dependent on the hospital's image style. The ablation (.46) shows this again comes from the pooling and geometry together.
3. **SegFormer-B2 transfers as well or slightly better** on accuracy (.905/.939 vs .849 mean). Dice on FracAtlas is about .5 for every model, because FracAtlas outlines are drawn differently (this is a labelling difference, not only a model error). The paper reports this table without a claim, as the rule says.

---

## 9. The released test set vs the article (confirmation, no claim)

210 femurs of 146 x-rays, the split released with the dataset.

| Version | Accuracy | AUC | Dice (detected fractures) |
|---|---|---|---|
| The article (YOLOv8s-seg, González et al. 2025) | 86.19% (181 of 210) | .981 | .77 |
| Proposed, one model (mean of the 5 fold models), mean over 3 seeds | **86.7%** (86.5 / 86.5 / 87.0) | **.998** | .745 |
| Proposed, five-fold ensemble, per seed | 85.7 / 84.8 / 87.1% | .999 | – |
| Proposed, seed ensemble | **87.6%** (184 of 210) | – | – |
| ConvNeXt U-Net, five-fold ensemble | 86.7% | .999 | – |
| SegFormer-B2, five-fold ensemble, seed 2026 / 3026 | 88.1% / 87.1% | .999 | – |

**What it means.** On the released test set the proposed model matches or slightly exceeds the article's accuracy and clearly exceeds its AUC. Test-set Dice is lower than the article's .77 for every model we trained, which we traced earlier to the test outlines of the neck being 35–40% smaller than the training outlines (`Analysis/20`). With 210 femurs, one femur is 0.5 points, so the test set cannot separate the strong models; that is why the rule uses it for confirmation only.

---

## 10. Sentences the paper may and may not write

**May write (each backed by a table above):**

1. "Across three seeds, the proposed model reached a macro-F1 of 0.829 ± 0.009 and a 6-class accuracy of 88.4% ± 0.6% in five-fold cross-validation."
2. "It was significantly better than the published method (YOLOv8s-seg) and four further baselines on macro-F1, and than seven of ten baselines on accuracy (Holm-adjusted, in at least two of three seeds)."
3. "It was numerically higher than SegFormer-B2 and DenseNet-121 and comparable with its ConvNeXt U-Net backbone."
4. "Removing the predicted region removed 71–76% of correct fracture decisions, against about 1% for a same-sized control region, and 22–27 points more than for the backbone (p < .001 in both seeds)."
5. "Region pooling and geometry were both needed: geometry without region pooling was ignored by the classifier."
6. "On an external dataset (FracAtlas), the HUSJA-UA threshold kept a specificity of 0.82 against 0.57 for the backbone, at equal sensitivity."
7. "On the released test set, accuracy was 86.7% (single model) and 87.6% (seed ensemble) against 86.19% reported for the published method."

**May not write:**

- "Outperforms all baselines" or "state of the art".
- "Significantly better than SegFormer-B2, DenseNet-121, or the ConvNeXt U-Net."
- "Better generalisation than SegFormer-B2."
- Any claim based on the released test set alone.

---

## 11. Against your original requirements (2026-11-28), honestly

| Requirement | Status | Evidence |
|---|---|---|
| Beat our own trained baselines | **Partly met.** Significantly better than 5 (macro-F1) and 7 (accuracy) of 10, numerically higher than all but the backbone; not significantly better than the backbone, SegFormer-B2 or DenseNet-121 | Section 3 |
| Generalise to an external dataset | **Met as reported evidence:** better threshold transfer than the backbone and the article's method; not better than SegFormer-B2 | Section 8 |
| Explainability | **Met strongly:** deletion passes in both seeds, oracle and risk–coverage support it | Section 7 |
| Standard metrics only | **Met:** accuracy, macro-F1, AUC, sensitivity, specificity, Dice | All sections |

This is the profile of a typical, honest Q3/Q4 method paper: clear and significant gains over the published method and several standard models, a parity result against the strongest ones, a strong and testable explainability property, and an external test. It is not a "beats everything" paper, and the rule fixed before the runs is what lets us say so with confidence rather than guess.

---

## 12. Next steps (in order)

1. **Choose the article name.** "SLG-Net" is already taken (Fan, Hu, Hu, IEEE Access 2025). Candidates are in `Analysis/21` section 6.4; your choice is needed before the figures carry the name.
2. **Figures** (`Analysis/21` section 13 lists eight): method diagram, per-seed comparison plot, deletion examples and the deletion bar chart, oracle plot, risk–coverage curve, FracAtlas ROC with the threshold points, confusion matrices.
3. **Manuscript**, section by section, using the tables and sentences of this report.
4. **Journal choice** from `Analysis/21` section 14 (Physical and Engineering Sciences in Medicine, Journal of X-Ray Science and Technology, or BMC Medical Imaging as a reach).

No more training runs are needed for the paper.
