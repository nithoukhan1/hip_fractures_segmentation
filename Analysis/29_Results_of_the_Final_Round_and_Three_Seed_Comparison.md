# Report 29: results of the final round, and the fair three-seed comparison

**Date:** 10 December 2026 · **Step:** 57 · **Plan and rule:** report 28, sections 5–7 (fixed before the runs)
**Tables:**
- `results/analysis/P_final_round_table/final_round.md`, the two candidates;
- `results/analysis/P_full_tables/tables.md`, every model, now with three seeds of the backbone and SegFormer-B2;
- `results/analysis/P_three_seed_rule_verdict/verdict.md`, the rule of report 22 with three seeds;
- `results/analysis/P_fracatlas_table/fracatlas_table.md`.

---

## 0. The outcome in one paragraph

**Neither final-round candidate passes the pass rule.**
- **DySample** gives macro-F1 .834. That is level with MaskGeo-Net seed 2026 (.838) and not significantly above the backbone (p = .54).
- **The dual encoder** gives .793, which is **significantly lower** than MaskGeo-Net (p = .002).

By the hard stop of report 28, **the architecture search is closed: MaskGeo-Net stays exactly as it is.**

The **three-seed comparison** confirms the verdicts of report 23, now on equal footing:
- MaskGeo-Net is **significantly better than 5 of the 10 baselines on macro-F1 and 7 of 10 on accuracy**, including the article's method;
- it is **numerically higher than SegFormer-B2** (+.017, not significant);
- it is **comparable with its backbone** (+.006).

One honest new fact: averaged over three seeds, the **backbone's three-seed ensemble** reaches .841, slightly above MaskGeo-Net's three-seed ensemble (.834). The difference is not significant.

MaskGeo-Net's distinct advantages hold over three seeds of every model:
- its decision depends on the predicted fracture region (deletion test, p < .001 in every seed);
- it raises specificity on the outside hospital (FracAtlas .82 against .67 for the backbone);
- it has the best **single-model** test macro-F1 (.789 against .765 for the backbone and .784 for SegFormer-B2).

---

## 1. Step 1: what arrived, and the checks

| Run | What | Exit code | Time | Register line |
|---|---|---|---|---|
| `A3D_dysample` | MaskGeo-Net + DySample upsampling | 0, 5 folds | 174 min | 69 |
| `A3F_dual_encoder` | MaskGeo-Net + SegFormer encoder (dual encoder) | 0, 5 folds | 309 min | 70 |
| `S10_m0_convnext_unet_s3026` | Backbone, seed 3026, + deletion test + FracAtlas | 0 (FracAtlas 0) | 152 min | 71 |
| `S10_m0_convnext_unet_s4026` | Backbone, seed 4026, + deletion test + FracAtlas | 0 (FracAtlas 0) | 146 min | 72 |
| `S09_segformer_b2_s4026` | SegFormer-B2, seed 4026, + FracAtlas | 0 (FracAtlas 0) | 172 min | 73 |

- **Code:** every run used commit `77d6bbf`, the merge of pull request #45. That is the code in which MaskGeo-Net was checked bit for bit and the two new modules were tested.
- **Settings:** as in `kaggle/runs.json`.
- **Filing:** with `scripts/register_run.py`; each run has notes (`results/<run>/NOTES.md`).

---

## 2. Step 2: the two candidates against the pass rule (report 28, section 7)

| Candidate (seed 2026) | Macro-F1 (95% interval) | ≥ .850? | vs backbone | Significant gain? | Accuracy | ≥ 88.4%? | Dice (all fractures) | ≥ .767? | Stage 1 |
|---|---|---|---|---|---|---|---|---|---|
| MaskGeo-Net + DySample upsampling | .834 (.798–.863) | **no** | +.008, p = .54 | **no** | 89.1% | yes | .771 | yes | **fails** |
| MaskGeo-Net + SegFormer encoder (dual encoder) | .793 (.757–.828) | **no** | −.032, p = .036 (lower) | **no** | 87.2% | **no** | .767 | yes | **fails** |

**Against MaskGeo-Net itself (same seed and folds):**
- DySample: −.004 (p = .71);
- dual encoder: −.044 (p = .002, .004 after Holm across the two).

**DySample (.834):**
- **What happened:** it is the best candidate of all seven tried in the two rounds, but it sits **inside MaskGeo-Net's own seed range** (.821–.838). It did not improve the outlines (Dice .771 against .777).
- **Why:** report 28 predicted both. Network choice explains 0.3% of the Dice variation, and the outline ceiling is below .850.

**Dual encoder (.793):**
- **What happened:** fusing the two encoders in one network **did not** reproduce the gain of averaging two separate networks (.840). It made the model worse.
- **Why:** with twice the encoder capacity, it fits the training grades even faster and generalises worse. This is limit 2 of report 28.
- **Test set:** its test ensemble is high (.818). The rule is judged out of fold, so this does not count (see report 27, section 6, on why the test set is not used to choose).

**Stop rule:** neither reaches .840, so no stage 2. **The hard stop of report 28 applies: no further architecture round.**

---

## 3. Step 3: the fair comparison, three seeds against three

### 3.1 Out of fold (1,043 femurs), mean ± SD over three seeds

| Model | Macro-F1 per seed | Macro-F1, mean ± SD | 6-class accuracy | Balanced accuracy | Garden I-II recall | Dice (all fractures) |
|---|---|---|---|---|---|---|
| **MaskGeo-Net (proposed)** | .838 / .821 / .827 | **.829 ± .008** | **88.4% ± 0.6** | **.815 ± .011** | **.637 ± .054** | .773 ± .005 |
| ConvNeXt U-Net (backbone) | .825 / .822 / .820 | .822 ± .003 | 88.2% ± 0.2 | .804 ± .004 | .585 ± .037 | **.778 ± .002** |
| SegFormer-B2 | .817 / .802 / .816 | .812 ± .008 | 87.5% ± 0.6 | .805 ± .007 | .573 ± .044 | .767 ± .002 |

Seeds 2026, 3026 and 4026 in each row.

### 3.2 The rule of report 22, with seed-matched baselines

Each MaskGeo-Net seed is compared with the ten baselines. For the backbone and SegFormer-B2, the comparison uses **their run with the same seed**. "Significantly better" means significant after Holm correction across the ten baselines in at least 2 of 3 seeds (`results/analysis/P_three_seed_rule_verdict/`).

| Baseline | Macro-F1: difference per seed (mean) | Verdict | 6-class accuracy: mean difference | Verdict |
|---|---|---|---|---|
| YOLOv8s-seg 1024 (the article's method) | +.093, +.077, +.082 (+.084) | **significantly better** | +5.1 points | **significantly better** |
| YOLOv8s-seg 640 | +.086, +.070, +.076 (+.077) | **significantly better** | +5.7 points | **significantly better** |
| YOLO11s-seg 1024 | +.118, +.102, +.108 (+.110) | **significantly better** | +6.2 points | **significantly better** |
| EfficientNet-B4 classifier | +.082, +.066, +.072 (+.073) | **significantly better** | +3.6 points | **significantly better** |
| ConvNeXt-Tiny classifier | +.054, +.038, +.043 (+.045) | **significantly better** | +2.0 points | **significantly better** |
| ResNet-34 U-Net | +.038, +.021, +.027 (+.029) | numerically higher | +2.1 points | **significantly better** |
| ResNet-34 DeepLabV3+ | +.038, +.022, +.027 (+.029) | numerically higher | +2.2 points | **significantly better** |
| DenseNet-121 classifier | +.035, +.019, +.025 (+.026) | numerically higher | +1.6 points | numerically higher |
| SegFormer-B2 (three seeds) | +.020, +.019, +.011 (+.017) | numerically higher | +0.9 points | comparable |
| ConvNeXt U-Net, the backbone (three seeds) | +.012, −.001, +.007 (+.006) | comparable | +0.2 points | comparable |

These are **the same verdicts as report 23**, now with equal effort for the two strongest baselines. A reviewer can no longer say that MaskGeo-Net was given more chances.

### 3.3 Three-seed ensembles (secondary)

These average the three seeds' predictions for each model (`results/analysis/P_three_seed_ensembles/`).

| Ensemble | Macro-F1 | 6-class accuracy | Paired test |
|---|---|---|---|
| ConvNeXt U-Net (backbone) | **.841** | **89.4%** | – |
| MaskGeo-Net | .834 | 89.0% | vs backbone: −.006, p = .54 |
| SegFormer-B2 | .813 | 87.8% | vs MaskGeo-Net: −.021, p = .089 |

**Honest point for the paper:** when each model's three seeds are averaged, the backbone is marginally ahead. The difference (.006) is far from significant. The paper should report this row as it is, next to the single-model rows. Selective reporting would be the real weak point.

### 3.4 Released test set (210 femurs), mean ± SD over three seeds

| Model | One model (mean of the 5 fold models): macro-F1 | 6-class accuracy | Five-fold ensemble: macro-F1 | 6-class accuracy |
|---|---|---|---|---|
| **MaskGeo-Net** | **.789 ± .007** | **86.6% ± 0.3** | .784 ± .009 | 85.9% ± 1.2 |
| SegFormer-B2 | .784 ± .015 | 85.7% ± 1.0 | **.793 ± .031** | **86.5% ± 2.0** |
| ConvNeXt U-Net (backbone) | .765 ± .010 | 85.3% ± 0.7 | .779 ± .010 | 86.3% ± 0.5 |

The article's published row on this test set is 86.19% accuracy. MaskGeo-Net's single model is ahead of the backbone on every seed (.782 / .788 / .797 against .776 / .761 / .758). The test set is small (16 Garden I-II femurs), so these are descriptive numbers, not a claim.

### 3.5 What MaskGeo-Net does that the baselines do not (holds over three seeds)

| Property | MaskGeo-Net | Backbone | SegFormer-B2 | Evidence |
|---|---|---|---|---|
| **Decision depends on the predicted fracture region** (correct decisions lost when the region is deleted, minus the backbone, same seed) | +15.3 points (seed 3026) and +19.0 points (seed 4026), p < .001; earlier +21.5 and +27.0 against the seed-2026 backbone | – | – | `P_interp_three_seed_s3026/`, `P_interp_three_seed_s4026/` |
| **Specificity on FracAtlas** (another hospital, 125 healthy hips) | **.82 ± .07** | .67 ± .10 | .93 ± .03 | `P_fracatlas_table/` |
| FracAtlas AUC | .972 ± .005 | .966 ± .005 | .973 ± .007 | same |
| FracAtlas Dice | **.507** | .483 | .491 | same |
| Garden I-II recall, out of fold | **.637** | .585 | .573 | Table A (not significant per seed) |

---

## 4. Step 4: what this means for the paper

1. **The method is final.** MaskGeo-Net is unchanged. Seven extensions were examined under rules fixed in advance:
   - attention pooling, shape encoder, 768 × 1152, 100 epochs (report 27);
   - DySample and the dual encoder (this report).

   None improved it. They go into the supplement as one table, "Extensions examined", with the note that the final round was run beyond the earlier stop rule at the author's decision.
2. **The main comparison is now fair:** three seeds for MaskGeo-Net, the backbone and SegFormer-B2. Tables A to D of `P_full_tables/tables.md` carry every seed, mean ± SD, and the three-seed ensembles.
3. **The claims the data support** (unchanged in substance from report 23, now stronger):
   - significantly better than the article's method and four other baselines on macro-F1, and seven baselines on accuracy, in every seed;
   - level with SegFormer-B2 and its own backbone on out-of-fold accuracy and macro-F1;
   - best single-model test macro-F1 of the three strongest models;
   - a decision grounded in the fracture region (deletion test), and higher specificity than its backbone on an outside hospital.
4. **The limits to state openly:**
   - the backbone's three-seed ensemble is marginally higher out of fold;
   - SegFormer-B2 has the best FracAtlas specificity;
   - the grades themselves have reader agreement of kappa about .2–.5, which caps every model (report 28, section 2.3).

---

## 5. What comes next

No more training for the method. The paper work continues as planned in report 25:
1. the journal short list;
2. the Kaggle figures run (outline overlays, Grad-CAM for MaskGeo-Net and the backbone, a deletion example, geometry drawn on a real outline);
3. confusion matrices and ROC curves from the saved predictions;
4. the manuscript.

---

## 6. Files of this step

| File | What it is |
|---|---|
| `results/A3D_dysample/`, `results/A3F_dual_encoder/`, `results/S10_m0_convnext_unet_s3026/`, `results/S10_m0_convnext_unet_s4026/`, `results/S09_segformer_b2_s4026/` | The five filed runs (register lines 69–73), with notes |
| `results/analysis/P_final_round_vs_backbone/`, `results/analysis/P_final_round_table/` | Statistics and tables of the two candidates |
| `results/analysis/P_three_seed_s3026_vs_baselines/`, `P_three_seed_s4026_vs_baselines/` | Per-seed comparisons with seed-matched baselines (Holm across ten) |
| `results/analysis/P_three_seed_rule_verdict/` | The rule of report 22 over three seeds (`scripts/three_seed_rule.py`) |
| `results/analysis/P_three_seed_ensembles/` | Three-seed ensembles of the three models and their paired tests |
| `results/analysis/P_interp_three_seed_s3026/`, `P_interp_three_seed_s4026/` | Deletion and oracle tests, MaskGeo-Net against the seed-matched backbone |
| `results/analysis/P_full_tables/`, `P_fracatlas_table/`, `all_runs_table/` | Rebuilt with the new seeds (ranked, best value in bold) |
| `scripts/push_round_table.py` (`--round final`), `scripts/paper_full_tables.py`, `scripts/fracatlas_table.py`, `scripts/three_seed_rule.py` | The scripts that build them |
