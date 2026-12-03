# Report 12: Where we stand against the paper goal (2026-12-02)

This report answers one question: **what have we done towards the paper, what has worked, what has not, and what are the honest ways forward?** It uses full names only. Folder names in `code font` keep their short codes; `GLOSSARY.md` maps them to names.

---

## 1. The short answer

| The person's requirement (set 2026-11-28) | Status | One-line evidence |
|---|---|---|
| 1. The proposed method must **outperform our own trained baselines** | **Not achieved** | Six attempts. The best, the segment-and-zoom network, **ties** with the ConvNeXt U-Net (out of fold macro-F1 .833 against .825, p = .53; test .764 against .779) |
| 2. It must **generalise to an external dataset (FracAtlas)** | **Partly achieved** | Every model finds FracAtlas fractures without retraining (fracture AUC .89–.97), but most models call many healthy FracAtlas hips fractured at their HUSJA-UA threshold. The segment-and-zoom network's own FracAtlas run failed to start (section 6) |
| 3. It must include **explainability** | **Achieved** | The segment-and-zoom crop holds the fracture in 680 of 680 fractured femurs, and removing the predicted region destroys the decision (accuracy 88.5% to 60.0%; control 88.3%) |
| 4. Use **only standard metrics** | **Achieved** | Every model has been rescored with accuracy, precision, recall, F1, specificity, AUC, Dice, IoU and HD95 (`results/analysis/standard_metrics_all_runs/`) |

**So the goal is not reached, and the reason is requirement 1.** Requirements 3 and 4 are done, and requirement 2 is half done. Section 7 explains why requirement 1 is so hard on this dataset. Section 8 gives the options, and recommends one that targets the place where models really do differ: transfer to a new hospital.

---

## 2. The goal, and how "outperform" is judged

The paper builds on González et al. 2025 (Insights into Imaging), which released the HUSJA-UA dataset: 1,043 training femurs and 210 test femurs, in six classes (no fracture; femoral neck Garden I–II; femoral neck Garden III–IV; trochanteric Evans I–II; trochanteric Evans III–V; subtrochanteric).

Two sets of results are reported for every model:
- **Out of fold:** 5-fold cross-validation on the 1,043 training femurs. Every femur is predicted once, by the model that did not train on it. This is the larger and more reliable comparison.
- **Test set:** the 210 released test femurs, predicted by the ensemble of the 5 fold models. It is smaller, and its masks were drawn in a different style (section 7).

"Outperforms" was fixed in `Analysis/11` section 4.2: **a significant out-of-fold gain over our best baseline, with the test set going the same way.** This rule was set before the results, so it cannot be loosened afterwards without saying so.

---

## 3. What we have done, in order

| Date | Step | What it was | Result |
|---|---|---|---|
| 2026-11-26 | Article and dataset study | Read the base article, explored the dataset | Found that the test masks are 35–40% smaller than the training masks for neck fractures (an annotation shift), and that the validation split is missing |
| 2026-11-26 | Literature search | Who else has used HUSJA-UA | Nobody had published on it yet |
| 2026-11-27 | Baselines (10 models, 5 folds each) | YOLOv8s-seg (the published method, retrained by us), YOLO11s-seg, DenseNet-121, EfficientNet-B4, ConvNeXt-T classifier, ResNet-34 U-Net, ResNet-34 DeepLabV3+, SegFormer-B2, ConvNeXt U-Net | We reproduce the article's accuracy (84.6% against 84.4%). **The ConvNeXt U-Net (classification plus fracture mask) is our strongest model** |
| 2026-11-27 | First proposed method: SLG-Net | Classification guided by the predicted fracture region, with geometry and hierarchical heads | Beats the published method out of fold (+.061 macro-F1), **ties with the ConvNeXt U-Net** |
| 2026-11-28 | Second proposed method: RefFrac | Compares the fractured femur with healthy reference femurs | **Ties with the ConvNeXt U-Net** (Dice gain ≤ .005) |
| 2026-11-28 | Ensembles of the above | Averages of saved predictions | No defensible gain |
| 2026-11-28 | The person's new requirements | Beat our baselines, FracAtlas, explainability, standard metrics (`Analysis/11`) | Plan approved |
| 2026-11-28 | Screening of three new candidates on fold 0, two seeds each | Segment-and-zoom network; ConvNeXt U-Net at 1152 × 768; ConvNeXt U-Net with a larger encoder | **None reaches the pass mark** (macro-F1 ≥ .837); segment-and-zoom comes closest (.829) |
| 2026-11-28 | FracAtlas external test set built | 148 hips from 82 images (23 fractured, 125 healthy), cut to the HUSJA-UA geometry | Ready, rules fixed before any model saw it |
| 2026-11-29 | Segment-and-zoom network, 5 folds and the test set (the person's choice) | Full run | **Ties with the ConvNeXt U-Net** |
| 2026-11-29 | FracAtlas zero-shot test of 10 models | Each model as trained on HUSJA-UA, its own threshold | Ranking transfers (AUC .89–.97); thresholds of most models do not |
| 2026-12-02 | FracAtlas test of the segment-and-zoom network | Kaggle run | **Did not run**: the FracAtlas crops were not attached (section 6) |

---

## 4. Requirement 1: outperform our own baselines (not achieved)

### 4.1 The main table (all numbers from filed runs)

| Model | Out of fold: correct of 1,043 | Out of fold: macro-F1 | Out of fold: Dice | Test: correct of 210 | Test: macro-F1 | Test: Dice |
|---|---|---|---|---|---|---|
| YOLOv8s-seg (published method, our retraining) | 868 | .744 | .740 | 185 | **.845** | .725 |
| DenseNet-121 | 905 | .802 | – | 180 | .760 | – |
| SegFormer-B2 | 917 | .817 | .766 | 185 | .804 | .737 |
| **ConvNeXt U-Net (our strongest baseline)** | 922 | .825 | .777 | 182 | .779 | **.744** |
| SLG-Net (proposed method 1) | 907 | .806 | .774 | **186** | .820 | .737 |
| RefFrac (proposed method 2) | 920 | .826 | .777 | 180 | .779 | .739 |
| **Segment-and-zoom network (proposed method 3)** | **923** | **.833** | **.781** | 178 | .764 | .743 |

### 4.2 The paired tests that decide the claim

| Comparison | Out of fold | Test set |
|---|---|---|
| Segment-and-zoom against the ConvNeXt U-Net | macro-F1 +.007 (p = .53), Dice +.005 (p = .40), accuracy +1 femur (p = 1.00) | macro-F1 −.015 (p = .56), accuracy −4 femurs (p = .29) |
| Segment-and-zoom against SegFormer-B2 | **Dice +.016 (p < .001 after Holm)**; macro-F1 +.015 (p = .26) | Dice +.006 (p = .08 after Holm); macro-F1 −.041 (p = .27) |
| Segment-and-zoom against YOLOv8s-seg (published method) | **better on every endpoint, all p < .001** (macro-F1 +.088, Dice +.041) | macro-F1 −.081 (p = .054), not significant |
| SLG-Net against the ConvNeXt U-Net | macro-F1 −.020 (p = .17) | +.041 (p = .21) |
| RefFrac against the ConvNeXt U-Net | equal | equal |

**What this means:** our methods beat the published method and the standard architectures out of fold, but none of them beats the ConvNeXt U-Net, which is itself our design (a classifier trained together with a fracture mask). On the test set, nothing is significantly better than anything else, including the published method.

---

## 5. Requirement 2: generalise to FracAtlas (partly achieved)

FracAtlas (Abedeen et al. 2023, Scientific Data) is a public set of musculoskeletal X-rays with fracture outlines. It has no fracture type or grade, so it can only test **fracture yes or no**, the **mask** and the **pointing game**. We built 148 hips in the HUSJA-UA geometry (`Analysis/11` section 8). Nothing was fitted on FracAtlas: each model uses its HUSJA-UA threshold.

| Model | Fracture AUC | Sensitivity | Specificity | F1 | Dice | HUSJA-UA threshold |
|---|---|---|---|---|---|---|
| ConvNeXt U-Net | **.972** | 23/23 | .568 | .460 | .485 | .018 |
| SLG-Net | .967 | 23/23 | .296 | .343 | .494 | .016 |
| SegFormer-B2 | .967 | 22/23 | .896 | .759 | **.518** | .873 |
| ResNet-34 DeepLabV3+ | .969 | 18/23 | **.960** | .783 | .454 | .954 |
| ResNet-34 U-Net | .964 | 19/23 | .952 | **.792** | .441 | .700 |
| DenseNet-121 | .956 | 22/23 | .600 | .463 | – | .118 |
| YOLOv8s-seg (published method) | .922 | 23/23 | .520 | .434 | .471 | .127 |
| Segment-and-zoom network | not yet run (section 6) | | | | | .040 |

**What is achieved:** every model still **ranks** fractured hips above healthy ones in a new hospital (AUC .89–.97), and the masks still overlap the FracAtlas outlines (Dice .44–.52, against outlines drawn in a different style).

**What is not:** the **decision threshold does not transfer** for the models whose HUSJA-UA threshold sits very low. The ConvNeXt U-Net calls 54 of 125 healthy FracAtlas hips fractured; SLG-Net 88 of 125. The models whose decision comes from the pixel map (U-Net, DeepLabV3+, SegFormer, thresholds .70–.95) keep specificity at .90–.96. The segment-and-zoom network has a low threshold (.040), so it will probably behave like the ConvNeXt U-Net here; its run will tell.

**Caveats:** only 23 fractured hips in about 10 patient groups, so the intervals are wide; most FracAtlas images are small (about 373 × 454 pixels) and are enlarged about four times.

---

## 6. The FracAtlas run of the segment-and-zoom network did not start

The run `N_fracatlas_segzoom` (2026-12-02 15:02 UTC) stopped after 2 seconds with:

> NO FRACATLAS CROPS FOUND: add the dataset with FracAtlas_crops (cases.csv, images/, masks/) as an input of the notebook

The notebook had only the new weights dataset (`utopianstar/n1-segzoom`). The 148 FracAtlas crops live in the first FracAtlas dataset (the one used for the 10-model test, `.../hipfx-fracatlas/FracAtlas_kaggle/crops`). The weights are found correctly (the script recognises the `n1-segzoom` folder). Nothing was filed for this attempt.

**To fix it:**
1. In the launcher notebook, keep `RUN = "N_fracatlas_segzoom"`.
2. Add Input: attach **both** the `n1-segzoom` dataset and the FracAtlas dataset used for the 10-model test.
3. If that FracAtlas dataset belongs to your other Kaggle account and cannot be attached, upload the PC folder `FracAtlas_kaggle\crops\` (44 MB) as a small new private dataset and attach that instead.
4. Save Version as before (about 5 minutes on one GPU).

---

## 7. Requirement 3: explainability (achieved)

All of these are standard tests (pointing game, deletion), run on the out-of-fold predictions and the test set:

| Test | Segment-and-zoom network | ConvNeXt U-Net | SLG-Net |
|---|---|---|---|
| Pointing game: the zoom crop holds the centre of the true fracture mask | **680 of 680** out of fold; 99.9% on the test set | – | – |
| Deletion: blur the predicted fracture region; out-of-fold accuracy | 88.5% → **60.0%** | 88.3% → 63.8% | 87.0% → 55.2% |
| Control: blur a region of the same shape elsewhere | 88.3% (no change) | no change | no change |
| Oracle: give the true mask as the crop centre | 88.5% → 88.7% (its own crop is as good as the truth) | – | – |
| Share of correct fractured femurs that become wrong when the region is removed | 55.4% | 48.8% | 64.7% (more than the ConvNeXt U-Net, p < .001 in a paired test) |

**What this means:** the segment-and-zoom network shows where it looked, the place it shows is the fracture, and its decision really depends on that place. This is a real strength, but it is not a gain in accuracy.

## 8. Requirement 4: standard metrics only (achieved)

All reports now use accuracy, precision, recall, F1 (per class and macro), specificity, AUC, the confusion matrix, Dice, IoU and HD95, with bootstrap intervals and McNemar, DeLong, Wilcoxon and randomisation tests (`results/analysis/standard_metrics_all_runs/standard_metrics.md`; rules in `Analysis/11` section 2.2). Non-standard measures from earlier reports (normalised surface Dice, region-dependence ratios) are kept only as secondary material.

---

## 9. Why "outperform our baselines" keeps failing on this dataset

1. **Our strongest baseline is already near the ceiling.** Out of fold, the ConvNeXt U-Net gets 922 of 1,043 femurs right (88.4%). Fracture detection is almost perfect (AUC .995). Of its 121 errors, most are **grade** errors (Garden I–II against III–IV, Evans I–II against III–V), which even radiologists disagree on. There is little room left.
2. **The dataset cannot detect small gains.** Out of fold, a gain must be about 2 accuracy points (about 22 femurs) to be significant; on the test set about 4–5 points (9–10 femurs). Our best gain is 1 femur.
3. **Small classes make macro-F1 noisy.** Garden I–II has 57 femurs out of fold and 16 on the test set, and subtrochanteric 36 and 12; one or two femurs move macro-F1 by about .01–.02.
4. **The test set is drawn in a different style.** Its neck masks are 35–40% smaller than the training masks, so every model's test Dice drops the same way, and the test set favours no method.
5. **The published method is easy to beat out of fold, but not on the test set.** Its test ensemble has the best macro-F1 (.845) of all models, though not significantly.

Six methods (SLG-Net, RefFrac, ensembles, segment-and-zoom, higher resolution, a larger encoder) all landed within about ±1 femur in 100 of the ConvNeXt U-Net. More attempts at the same target are unlikely to change that, and running many would look like searching for a lucky result.

---

## 10. The honest options

### Option 1: The explainable method plus the first benchmark (no new training)
- **The method:** the segment-and-zoom network.
- **Claims that hold:**
  - it beats the published method and the standard architectures out of fold (all p < .001 against YOLOv8s-seg; Dice against SegFormer-B2 p < .001);
  - it is as accurate as the strongest model we could build;
  - it is explainable by construction (680 of 680, deletion test);
  - it gives the first FracAtlas external test on this task.
- **What it does not give:** "outperforms our own baselines". The ConvNeXt U-Net would be presented as an ablation of the method (the method without the zoom). A reviewer may accept that, but it is a reframing, which you said you do not want.
- **Cost:** none beyond the FracAtlas run of section 6. Journal fit: Q3/Q4 likely.

### Option 2 (recommended): A method whose decision transfers to a new hospital
- **The problem it solves:** the gap between models is not on HUSJA-UA, where all strong models tie; it is in a **new hospital**, where the same model can call 4% or 70% of healthy hips fractured depending on how its decision is made. That is a real clinical problem and a large, measurable difference.
- **The idea:** an **evidence-gated decision**. The network may call a fracture only when its own fracture mask supports it, so the decision is made from the same pixels that the explanation shows. The rule and its single threshold are fixed on HUSJA-UA alone, before any new external image is scored.
- **First check, done today on HUSJA-UA only:** the predicted mask area alone separates fractured from healthy femurs almost as well as the classifier output (out of fold, segment-and-zoom AUC .991 against .995; ConvNeXt U-Net .985 against .995). So the gate should cost almost nothing on HUSJA-UA.
- **How "outperform" would be judged (to be fixed in writing before any run):**
  1. On HUSJA-UA: not worse than the ConvNeXt U-Net (non-inferiority, margin fixed in advance).
  2. On new external data: significantly higher F1 and specificity than the ConvNeXt U-Net and the published method at their HUSJA-UA thresholds, with sensitivity not lower.
- **Where the external data comes from:** FracAtlas has already been seen, so it cannot be the main proof. Two clean sources:
  - **FracAtlas images never looked at.** We screened only 105 of the 275 healthy "hip" images. The other about 170 have not been opened. They give a fresh specificity test (likely 90 or more healthy hips). The 23 fractured hips have been seen, but sensitivity was not the problem there.
  - **A second public hip X-ray dataset**, if one with usable labels exists. I would search for it first.
- **Honest risks:**
  - The pixel segmenters (U-Net, DeepLabV3+) already have high external specificity (.95–.96), so the method may only **tie** with them externally. The claim would then be "the only model that is best both in-domain and in a new hospital", which is still a fair "outperforms", since each baseline loses on one of the two.
  - A reviewer may say the gate is "only a threshold rule". The answer is that it is fixed in advance, explains itself, and is tested on unseen data.
- **Cost:** most of it is scoring saved outputs; one short Kaggle job (under 1 hour); I screen and crop the unseen FracAtlas images the same way as before; you upload the new crops.

### Option 3: One more attempt at in-domain accuracy
- For example, a grade-aware (ordinal) loss, fold 0, two seeds, about 1.5 hours of Kaggle time.
- Section 9 explains why the chance of a significant gain is low. If you choose it, the pass mark stays as written.

### What I recommend
**Option 2**, with Option 1 as the fallback. It is the only route where a significant "outperforms" is plausible, and it ties all four requirements into one story: the decision is made from the visible fracture evidence (explainability), it survives a new hospital (generalisation), and it is measured only with F1, specificity, sensitivity, AUC and Dice (standard metrics). If it fails its pre-set rule, Option 1 is still fully available, and nothing done for Option 2 is lost: the extra FracAtlas test strengthens Option 1 too.

---

## 11. What happens next, in order
1. **You:** re-run `N_fracatlas_segzoom` with both datasets attached (section 6).
2. **You:** choose Option 1, 2 or 3.
3. **Me, if Option 2:** write its rules (the gate, the threshold, the non-inferiority margin, the external sets) into a new report and have them merged **before** any new image is scored; search for a second external dataset; screen the unseen FracAtlas healthy images.
4. **Me, in all options:** file the segment-and-zoom FracAtlas run and add it to `Analysis/11` section 8.5 and this report.
