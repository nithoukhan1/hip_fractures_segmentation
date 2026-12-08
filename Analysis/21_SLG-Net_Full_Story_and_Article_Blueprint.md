# Report 21: the full story of SLG-Net, and how it becomes a standard Q3/Q4 novel-method article

**Date:** 2026-12-07 · **Step:** 49 · **Asked by the person:** "Explain in details the whole story about SLG-Net … how we give it a full article shape, how it can become a Q3/Q4 article, what is our novelty and contribution, how we compare with baselines and ablations, and how we present it as a standard SCI paper."

**Sources used (nothing new was trained for this report):**
- the design: `Analysis/03` section 3, `Analysis/06` (protocol, fixed before any SLG-Net result), code `src/femurseg/slg.py`, frozen at the tag `A-v1-frozen` (commit `f96f84c`);
- the filed results: `results/A2_region` … `results/A6_slgnet`, and the analyses `results/analysis/C05_mask_task_s06_vs_s10`, `C06_paperA_dev_fold0`, `C11_paperA_seed2`, `C07_paperA_ablation_chain`, `C08_paperA_interpretability`, `C09_paperA_main_table`, `review_step48_geometry_model_vs_baselines`, `all_runs_table`, `N_fracatlas_zero_shot`;
- a new literature check made today (section 5) and a journal check (section 14).

**How to read it.** Sections 1–4 tell the story and give every detail of the method and its results. Sections 5–7 answer "what is novel, what do we contribute, which model is the proposed method". Sections 8–12 say how the comparison, ablations, seeds, explainability and generalisation are presented. Section 13 is the article itself, section by section, with every table and figure. Sections 14–16 are journals, limitations, and the work left.

---

## 0. The short answer

1. **What SLG-Net is.** "Segment, Locate, Grade." One network outlines the fracture, then decides the location and the grade **from what is inside its own outline and from the outline's shape and position**. The base article (González et al. 2025) instead takes the class from the YOLO class branch, and the other hip-fracture papers classify the whole image or a box crop.
2. **Can it be a Q3/Q4 article? Yes, if it is presented as the field presents methods**, not by our internal Rule A. The model to propose is **SLG-Net with region geometry** (in our files, the "geometry model", run `A3_geometry`). Out of fold it is the best of all 36 five-fold runs (macro-F1 .838, accuracy 88.9%). It is significantly better than the article's own method re-trained on our folds (+.093 macro-F1, +5.7 accuracy points, +.037 Dice, every p < .01 after Holm); counting that one, it is significantly better than 6 of our 10 re-trained baselines on macro-F1 and 7 of 10 on accuracy. It is level with the two strongest (SegFormer-B2 and its own backbone, the ConvNeXt U-Net).
3. **The novelty, in one sentence.** As far as our search shows, it is the first hip-fracture network that grades from the encoder features pooled inside its own predicted fracture region **plus differentiable geometric measurements of that region** (area, centroid, height, width, orientation, confidence), trained end to end with the segmentation. The measurements were chosen from the dataset: the outline height separates the Garden grades, the area separates the Evans grades, and the centroid gives the location.
4. **What must still be done for the article** (Plan 1 of `Analysis/20`; prepared in Step 50 as five runs, about 11.7 h of Kaggle, `Analysis/22`):
   - fix the article's evaluation rule in writing first;
   - two new seeds of the proposed model, with the oracle and deletion tests switched on;
   - one new ablation run, "geometry without region pooling";
   - FracAtlas zero-shot for the proposed model;
   - figures and the manuscript.
5. **Two things you should know now:**
   - **The name "SLG-Net" is already used** by a 2025 IEEE Access paper on ultrasound segmentation (Fan, Hu and Hu, doi 10.1109/ACCESS.2025.3528380). The article needs a different name (section 6.4).
   - **The proposed model was chosen after its results were known.** This is why the new seeds are not optional: the article's numbers must come from runs made after the choice (section 10).

---

## 1. The story, in order

| When | What happened | Where it is written |
|---|---|---|
| 2026-11-26 | The base article's test errors were read: 15 of its 29 errors are a wrong grade at the right location. Our EDA showed that the released outlines carry the grade: outline height separates Garden I-II from III-IV (AUC .81 train / .84 test), area separates Evans I-II from III-V (.80 / .75), and the centroid height gives the location for 80% of test femurs. | `Analysis/01`, `Analysis/03` section 2 |
| 2026-11-26 | Idea chosen: a network that **segments** the fracture, then **locates** and **grades** it from the segmented region. Option A of three; you picked it (with RefFrac as Paper B). | `Analysis/03` section 3, `Analysis/04` |
| 2026-11-27 | Step 2 baselines finished. The ConvNeXt U-Net (segmentation and classification in one network) beat the plain ConvNeXt-T classifier by +.042 macro-F1 (Holm p .022). This is the "mask task helps" result SLG-Net is built on. | `C05_mask_task_s06_vs_s10` |
| 2026-11-27 | Protocol fixed **before any SLG-Net run**: five runs, each adding one component; fold-0 development rules; freeze; interpretability tests. | `Analysis/06` |
| 2026-11-27 | Fold-0 development, three questions. Teacher forcing kept; end-to-end training kept; **pooling at 1/32 only** chosen (+.052 macro-F1 on fold 0). A second seed confirmed it (+.054 mean; seed noise under .005). | `C06_paperA_dev_fold0`, `C11_paperA_seed2` |
| 2026-11-27 | Code frozen at `A-v1-frozen`. The five final 5-fold runs trained on Kaggle. | `kaggle/runs.json`, register lines 22–26 |
| 2026-11-27 | Ablation chain: the geometry model is best out of fold (.838), but **no SLG-Net step is significant**, and the full SLG-Net (.806) is not better than the ConvNeXt U-Net (.825). | `C07_paperA_ablation_chain` |
| 2026-11-27/28 | Interpretability: SLG-Net's location and grade decisions depend on the fracture region **16 points more** than the ConvNeXt U-Net's (p < .001; test +12.9, p .002). | `C08_paperA_interpretability` |
| 2026-11-28 | Main table: SLG-Net significantly above YOLOv8s-seg and EfficientNet-B4 out of fold; test ensemble 88.6% vs the article's 86.19%. You set the paper requirement: beat our own baselines, generalise to FracAtlas, explain. | `C09_paperA_main_table`, memory |
| 2026-11-28 to 12-07 | Eleven further methods were built to beat the ConvNeXt U-Net by Rule A; each tied. | `Analysis/11`–`19` |
| 2026-12-07 | Full review: Rule A was stricter than the field (it asked a method to beat our own strongest model significantly). By the field's usual standard, the geometry model is already a publishable method. | `Analysis/20` |

So the SLG-Net work is not new work to start. It is finished, frozen, documented work that was judged by a stricter rule than journals use.

---

## 2. The method in full

### 2.1 The whole network in one picture

```
x-ray of one hip (768 x 512)
        |
  ConvNeXt-Tiny encoder (ImageNet-22k pretrained)  ------------------------.
        | 1/4, 1/8, 1/16, 1/32 features                                      |
        v                                                                    |
  U-Net decoder --> fracture probability map m  (the outline, after >= 0.5) |
        |                                                                    |
        |----> (A) region pooling: average the 1/32 features INSIDE m -------+--> r (768 numbers, x q)
        |----> (B) region geometry: 8 measurements of m  --> small layer ----+--> e_g (64 numbers)
                                                                             |
  (C) global context: average of ALL 1/32 features ---------------------------> c (768 numbers)
                                                                             |
                                      grading head: linear on dropout([c, r, e_g]) --> 6 classes
```

The six classes are those of the article: no fracture; femoral neck Garden I-II; neck Garden III-IV; pertrochanteric Evans I-II; pertrochanteric Evans III-V; subtrochanteric.

### 2.2 Each part, in plain words and exactly

**Part 1. Encoder (shared with every ConvNeXt model).**
- *Plain words:* the part that looks at the x-ray and turns it into features: maps that say "edge here", "cortex break here", "trochanter here".
- *Exactly:* ConvNeXt-Tiny (`convnext_tiny.fb_in22k_ft_in1k`), four stages giving features at 1/4, 1/8, 1/16 and 1/32 of the input.

**Part 2. Decoder and outline (shared with the ConvNeXt U-Net).**
- *Plain words:* turns the features back into a full-size map that says, for every pixel, how likely it is to be fracture. Healthy hips are taught an empty map.
- *Exactly:* the `segmentation_models_pytorch` U-Net decoder. Loss: binary cross-entropy + Dice, weight 1, on every femur. The outline is the set of pixels with probability ≥ 0.5.

**Part 3. Global context c (shared with the ConvNeXt U-Net).**
- *Plain words:* a summary of the whole image, so the network still sees the whole hip, not only the outline.
- *Exactly:* the mean of the 1/32 features over the image, normalised by the pretrained LayerNorm: 768 numbers.

**Part 4. Region pooling r (new).**
- *Plain words:* "Look only inside your own outline." The features under the predicted fracture are averaged, so the decision is made from the fracture itself, not from the rest of the image.
- *Exactly:*
  - the probability map m is averaged down to the 1/32 grid;
  - the 1/32 features are averaged with m as weights, then LayerNorm-ed (768 numbers);
  - the result is multiplied by the **mask confidence q**, the mean of the 500 highest pixel probabilities of m.
  - If no outline is predicted, q ≈ 0 and r ≈ 0, so the head knows there is nothing to look at.
  - Development chose the 1/32 scale only (fold 0: .827 vs .776 for 1/16 + 1/32; second seed .827 vs .771).

**Part 5. Region geometry e_g (new; the key part of the proposed model).**
- *Plain words:* "Measure your own outline." Eight numbers describe how big the predicted fracture region is, where it lies, how tall and wide it is, and which way it leans. These are the measurements a radiologist uses informally: a displaced neck fracture (Garden III-IV) gives a taller region, an unstable pertrochanteric fracture (Evans III-V) a larger one, and the height of the region on the femur tells neck from pertrochanteric from subtrochanteric.
- *Exactly:* g holds 8 numbers, all computed from the soft map m, so all are differentiable:
  1. q, the mask confidence;
  2. the mean probability inside the region;
  3. log₁₀ of the region's area as a share of the image;
  4. centroid y;
  5. centroid x;
  6. height, 4 standard deviations of the region along y (the full axis of the equivalent ellipse);
  7. width, the same along x;
  8. the y–x correlation, which gives the orientation.
  - Then e_g = GELU(linear(g)), 64 numbers.
- *Why these eight:* each was chosen from the EDA before any run (`Analysis/03` section 2), not tuned on results.

**Part 6. Grading head (new form).**
- *Plain words:* one simple layer that reads the whole-image summary, the inside-the-outline summary and the outline measurements together, and gives the six class probabilities.
- *Exactly:* linear (768 + 768 + 64 = 1,600 → 6) on dropout of [c, r, e_g]. Cross-entropy loss plus the mask loss.

**Part 7. Teacher forcing (training only).**
- *Plain words:* early in training the predicted outline is still poor, so the head is sometimes given the true outline instead, like training wheels that are slowly taken off.
- *Exactly:* each femur's head receives the released mask with probability p_tf, which falls linearly from 1 to 0 over the first 30 of 60 epochs, then stays 0. Prediction always uses the predicted outline.

**Part 8. End to end (training only).**
- *Plain words:* the grading mistakes also teach the outline, so the outline learns to cover what matters for the grade.
- *Exactly:* the classification loss back-propagates through r, q and g into the decoder (not detached). Development on fold 0: detaching gave +.019 (below the .02 needed to change the default), so end-to-end stayed.

**Size and cost.** 31.95 M parameters, against 31.93 M for the ConvNeXt U-Net: the new parts add about **0.02 M** parameters (under 0.1%). Training and inference time are the same as the ConvNeXt U-Net (about 45 min per fold on one T4).

### 2.3 The full SLG-Net: three more parts that did not help

The original plan went further. These are reported in the article as "extensions we tested", because the ablation shows they do not improve on the geometry model.

| Part | Plain words | Exactly |
|---|---|---|
| Location-then-grade hierarchy | Decide "fracture?", then "where?", then "which grade at that place?", and combine the answers by the chain rule, so the six probabilities always agree with each other. | Fracture σ(linear([c, e_g])); location softmax over neck / pertrochanteric / subtrochanteric; one grade trunk per location (1,216 → 256 → 1). Loss: fracture BCE + location CE + grade BCE + 0.5 × chain-rule NLL + mask loss. |
| Shared grade trunk | One grade trunk for both locations, so rare neck Garden I-II can borrow from the commoner pertrochanteric grades. | Shared trunk + a 16-number location embedding. |
| Logit adjustment | During training, push the rare classes up, so they are not ignored. | Menon et al. 2021, τ = 1, training only, on the location and grade logits. |

---

## 3. How it was trained and evaluated

| Item | Setting | Why |
|---|---|---|
| Data | HUSJA-UA, released train + val pooled: 1,043 femurs from 701 x-rays; released test set as published: 210 femurs from 146 x-rays (the article's test set) | The article's validation split is not released |
| Splits | 5-fold cross-validation grouped by x-ray (`splits/folds_v1.csv`), the same for every model (corrected 2026-12-08: the release has no patient IDs, so folds are grouped by x-ray, not by patient; `Analysis/24` section 6) | No x-ray in two folds; every femur is predicted once out of fold |
| Input | one hip crop, 768 × 512, same augmentations for every model | The same recipe for every network |
| Optimiser | AdamW, learning rate 2 × 10⁻⁴, weight decay 0.05, 2 warm-up epochs then cosine, 60 epochs, final weights, batch 16, fp16, seed 2026 + fold | No early stopping on the test set |
| Threshold | the fracture threshold that maximises Youden's index on the pooled out-of-fold predictions | The test set is never used for any choice |
| Test reporting | the mean of the 5 fold models ("one model", comparable with the article's single model) and the 5-model ensemble | Both are standard |
| Training place | Kaggle, Save Version (background), two T4 GPUs | Project rule |
| Development | fold 0 only, three questions with rules fixed in advance, then a freeze | Keeps the final numbers honest |
| Check of the development | all metrics recomputed on folds 1–4 only: every value moved by .009 or less | The fold-0 development did not inflate the results |

**Metrics.** The article's three (fracture AUC, 6-class accuracy, Dice over detected fractures) plus the field's standard additions: macro-F1, sensitivity, specificity, Cohen's kappa, per-class F1 and recall, Dice with missed fractures as 0, IoU, and for calibration the expected calibration error (ECE).

**Statistics.** 95% cluster-bootstrap intervals over x-rays (2,000 resamples). DeLong for AUC, McNemar for accuracy and detection, a randomisation test that swaps whole x-rays for macro-F1 (5,000 permutations), Wilcoxon signed-rank for Dice. Holm correction across the family of comparisons.

---

## 4. Every result we already have

### 4.1 The proposed model on its own (`A3_geometry`, `review_step48_geometry_model_vs_baselines/stats.md`)

| Metric | Out of fold, 1,043 femurs (95% CI) | Test, 5-model ensemble, 210 femurs (95% CI) | Test, mean of the 5 fold models |
|---|---|---|---|
| Fracture AUC | .996 (.992–.998) | .999 (.996–1.000) | .998 |
| Sensitivity | .981 (.970–.991) | .993 (.979–1.000) | – |
| Specificity | .972 (.953–.989) | .908 (.828–.970) | – |
| 6-class accuracy | 88.9% (927/1,043; 86.9–90.7) | 85.7% (180/210; 80.3–90.4) | 86.5% |
| Macro-F1 | .838 (.805–.866) | .786 (.703–.854) | – |
| Cohen's kappa | .854 (.829–.878) | .818 (.750–.876) | – |
| Dice, all fractures (missed = 0) | .777 (.765–.788) | .734 (.706–.760) | – |
| Dice, detected fractures (article's definition) | .792 (.783–.801) | .739 (.713–.763) | .742 |
| Garden I-II recall | .684 (39/57) | .312 (5/16) | – |
| ECE before → after temperature scaling | .097 → .045 (temperature 2.64) | .087 → .074 | – |

### 4.2 Against the base article's published numbers (test set, same 210 femurs)

| Metric | Article (YOLOv8s-seg, one model) | Proposed model, one model (mean of 5) | Proposed model, ensemble | Full SLG-Net, ensemble |
|---|---|---|---|---|
| Fracture AUC | .981 | **.998** | **.999** | **.999** |
| 6-class accuracy | 86.19% | **86.5%** | 85.7% | **88.6%** |
| Dice, detected | .77 | .742 | .739 | .747 |

- AUC is above the article for every version.
- Accuracy: one-model mean slightly above, ensemble slightly below; none of these gaps is significant on 210 femurs (a difference of one or two femurs).
- Dice is below .77. The article's **own method re-trained by us** on the same folds also gets only .741–.751, because the test outlines are 35–40% smaller than the training outlines (an annotation shift we measured in Step 2). The article should say this, with the figure of the outline-size shift.

### 4.3 Against our ten re-trained baselines (out of fold, Holm across 11 comparisons)

| Baseline | Kind | Macro-F1 difference | p (Holm) | Accuracy difference | p (Holm) | Dice difference | p (Holm) |
|---|---|---|---|---|---|---|---|
| YOLOv8s-seg 1024 (the article's method) | segmentation, YOLO | **+.093** | .002 | **+5.7 points** | < .001 | **+.037** | < .001 |
| YOLOv8s-seg 640 | segmentation, YOLO | **+.086** | .002 | **+6.2** | < .001 | **+.031** | < .001 |
| YOLO11s-seg 1024 | segmentation, YOLO | **+.118** | .002 | **+6.7** | < .001 | **+.034** | < .001 |
| EfficientNet-B4 | classifier | **+.082** | .002 | **+4.1** | < .001 | – | – |
| ConvNeXt-Tiny classifier | classifier | **+.054** | .003 | **+2.5** | .019 | – | – |
| ResNet-34 DeepLabV3+ | segmentation | **+.038** | .025 | **+2.7** | .011 | **+.028** | < .001 |
| ResNet-34 U-Net | segmentation | +.038 | .062 | **+2.6** | .019 | **+.029** | < .001 |
| DenseNet-121 | classifier | +.035 | .069 | +2.1 | .079 | – | – |
| SegFormer-B2 | segmentation, transformer | +.020 | .58 | +1.0 | .94 | **+.011** | .003 |
| ConvNeXt U-Net (its own backbone) | segmentation | +.012 | .62 | +0.5 | 1.0 | +.000 | .60 |

Bold = significant after Holm. The proposed model is **numerically first on macro-F1 and accuracy against all ten**, significantly better on macro-F1 than six and on accuracy than seven, and significantly better on Dice than every baseline except its own backbone.

### 4.4 The ablation chain (out of fold, 1,043 femurs; each row adds one part)

| Model | Adds | Macro-F1 (95% CI) | Correct | Garden I-II recall | Errors: detection / location / grade | Dice, all |
|---|---|---|---|---|---|---|
| ConvNeXt-T classifier | image classifier only | .784 (.746–.816) | 901 | .474 | 31 / 43 / 68 | – |
| ConvNeXt U-Net | + decoder and mask loss | .825 (.793–.855) | 922 | .544 | 22 / 34 / 65 | .777 |
| Region-pooling model | + region pooling | .820 (.784–.850) | 921 | .544 | 20 / 37 / 65 | .772 |
| **Geometry model (proposed)** | + region geometry | **.838** (.805–.866) | **927** | **.684** | 23 / **33** / **60** | .777 |
| Hierarchy model | + location-then-grade | .823 (.790–.852) | 916 | .649 | 19 / 36 / 72 | .770 |
| Shared-trunk model | + shared grade trunk | .820 (.786–.850) | 918 | .614 | 17 / 35 / 73 | .769 |
| Full SLG-Net | + logit adjustment | .806 (.771–.836) | 907 | .614 | 25 / 36 / 75 | .774 |

What the chain says, honestly:
1. **The mask task is the one step that is significant** (+.042, Holm p .022).
2. **The geometry step gives the best model**: +.018 over region pooling alone (p .21), 5 fewer grade errors, and 8 more Garden I-II fractures found (39 vs 31 of 57), the weakest class of the dataset. Not significant on one seed.
3. **Region pooling alone does not help** (−.006) and costs .004 Dice (Holm p .004). So in the article the story is: "pooling inside the outline is not enough; measuring the outline is what helps".
4. **The hierarchy, shared trunk and logit adjustment each lower macro-F1 a little** out of fold (they raise it a little on the test set, not significantly). They are reported as negative results.

### 4.5 Fold-0 development ablations (supplementary)

| Question (fold 0, 208 femurs) | Base | Alternative | Macro-F1 change | Decision |
|---|---|---|---|---|
| Is teacher forcing needed? | 30 epochs | none | +.008 | keep (rule needed ≥ .02) |
| Should the decision reach the mask? | end to end | detached | +.019 | keep end to end |
| Pool at 1/16 + 1/32 or 1/32 only? | 1/16 + 1/32 | 1/32 only | **+.052** (second seed +.056) | **1/32 only** |

### 4.6 Interpretability results already filed

| Test | What it asks | Result | Model it was run on |
|---|---|---|---|
| Oracle mask | If the head gets the true outline, does grading improve? | Geometry model 927 → 937 correct out of fold (p .087); test 180 → 186. Better outlines would help a little; most errors are not outline errors. | all five chain models |
| Region deletion vs control | If the predicted region is blurred away, are correct decisions lost? An equal area blurred elsewhere is the control. | Full SLG-Net loses 64.7% of its correct fractured decisions, the control 1.3%. Against the ConvNeXt U-Net on the same femurs: **+16.0 points more dependence on the region** (p < .001; test +12.9, p .002). | **full SLG-Net and the ConvNeXt U-Net only** |
| Risk–coverage | Do the least confident cases hold the errors? | Geometry model: the least confident 10% hold 38.8% of the errors out of fold, 43.3% on the test set (random would be 10%). | all five |
| Geometry consistency | Does the decided grade follow the region's own height and area, as the released grades follow the released outlines? | Full SLG-Net: Garden height AUC .87 out of fold, .98 test; Evans area .85 / .88. | full SLG-Net and the ConvNeXt U-Net |
| Calibration | Are the probabilities honest? | Every model is over-confident (temperature 2.6–3.4); scaling brings the geometry model's ECE from .097 to .045. | all five |

**Gap to close:** the deletion and geometry-consistency tests were run on the full SLG-Net, not on the geometry model. The two new seeds of the geometry model will run with `--extra-tests oracle,deletion`, at no extra cost, so the article's explainability claim rests on the proposed model itself.

### 4.7 FracAtlas, zero-shot (148 hips from another hospital, 23 fractured; HUSJA-UA threshold, nothing fitted on FracAtlas)

| Model | Accuracy | Sensitivity | Specificity | Fracture AUC | Dice |
|---|---|---|---|---|---|
| ResNet-34 U-Net | .932 | .826 | .952 | .964 | .441 |
| SegFormer-B2 | .905 | .957 | .896 | .967 | .518 |
| ConvNeXt U-Net | .635 | 1.000 | .568 | .972 | .485 |
| YOLOv8s-seg 1024 (article's method) | .595 | 1.000 | .520 | .922 | .471 |
| Full SLG-Net | .405 | 1.000 | .296 | .967 | .494 |
| Geometry model | **not yet run** (under 1 h) | | | | |

The ConvNeXt models **rank** FracAtlas hips well (AUC .97, above the article's method at .92), but their HUSJA-UA threshold is far too low there, so many healthy hips are called fractured. Section 12 says how this is reported.

---

## 5. Is it novel? The literature check (done today)

### 5.1 The closest published work

| Work | Task and data | Does the classifier use the predicted mask? | Mask geometry in the classifier? | Hierarchy |
|---|---|---|---|---|
| González et al. 2025, Insights into Imaging (**base article**), doi 10.1186/s13244-025-01958-y | HUSJA-UA, 6 classes, YOLOv8-seg; test accuracy 86.19%, AUC .981, Dice .77 | No. The class comes from YOLO's own class branch, beside the mask | No | No (6 flat classes) |
| Yang et al. 2025, Scientific Reports, doi 10.1038/s41598-025-27766-4 | Garden I/II vs III/IV, then III vs IV, 1,588 patients, CT-based labels | No. Faster R-CNN box crop, then CNN classifiers, ensemble | No | Two stages (displacement, then III vs IV) |
| Xing et al. 2024, Injury, doi 10.1016/j.injury.2024.111997 | Femoral neck detection and Garden classes, 1,527 radiographs | No. Detector crop + DenseNet-121; segmentation only to visualise | No | No |
| Akbarian et al. 2024, Acta Orthopaedica, doi 10.2340/17453674.2024.40949 | AO-OTA hip classes, 6,361 radiographs | No. Whole-image ResNet | No | AO codes |
| Jiménez-Sánchez et al. 2022, Medical Image Analysis, doi 10.1016/j.media.2021.102273 | AO proximal femur classes | No. Curriculum learning on a CNN | No | Uses the AO tree as prior knowledge |
| BiLoG-Net, arXiv 2607.10188 (July 2026, preprint) | Breast masses, segmentation + benign/malignant | **Yes**, soft attention pooling weighted by the predicted map | No | No (binary) |
| Multi-task chest CT, arXiv 2308.01137 (2023) | CT, segmentation + classification | No. Shared encoder only | No | No |

### 5.2 What this means for our claim

- **Not new, and the article must say so:** multi-task segmentation + classification networks; pooling features under a predicted mask (BiLoG-Net does a soft version for breast masses); hierarchical classification of fractures; logit adjustment; hand-made shape features in radiomics pipelines (computed afterwards, not inside the network).
- **New, as far as our search shows:**
  1. a hip-fracture network whose grade is decided from the features inside its **own predicted** fracture region **and** from **differentiable geometric measurements of that region**, trained end to end, so the grading loss also shapes the outline;
  2. measurements chosen from the dataset's measurable link between outline shape and grade (height ↔ Garden, area ↔ Evans, centroid ↔ location), which turns a known radiological intuition into a network input;
  3. a **counterfactual test** that shows the decision depends on the fracture region (deletion vs a matched control), compared head-to-head with a standard multi-task network; most fracture papers show only heat maps;
  4. the first independent study of HUSJA-UA (no other paper has used it as of 2026-11-26, `Analysis/02`), with the article's method re-trained on 5-fold cross-validation grouped by x-ray and ten baselines.
- **Honest strength of the claim:** this is an *incremental* architectural novelty, the normal level for Q3/Q4 journals, not a new learning paradigm. It is stronger when the article stresses the evidence that the decision uses the region (section 11), not only the accuracy.

### 5.3 The search, so it can be repeated
Web and PubMed, 2026-12-07: "segmentation-guided classification hip fracture Garden", "femoral neck fracture classification segmentation deep learning Garden", "mask-guided region pooling classification medical image segmentation geometry features", "hierarchical classification fracture radiograph", "joint segmentation classification mask-guided feature pooling". The main limitation: IEEE Xplore and Scopus were not searched directly. Before submission, repeat it on Scopus with "fracture AND (segmentation-guided OR mask-guided) AND (grade OR classification)".

---

## 6. Contributions, and which model is "the proposed method"

### 6.1 The contributions as the article will list them
1. **Method.** A segmentation-guided grading network for hip fractures that classifies from the features inside its own predicted fracture region and from eight differentiable geometric measurements of that region, trained end to end with the segmentation, at the cost of about 0.02 M parameters.
2. **Benchmark.** The first 5-fold cross-validated benchmark on HUSJA-UA (folds grouped by x-ray): the article's YOLOv8-seg re-trained, and ten baselines (three YOLO segmenters, three image classifiers, four segmentation networks), with the article's metrics plus macro-F1, kappa, per-class results and paired statistics with Holm correction.
3. **Evidence of what the decision uses.** Oracle-mask, region-deletion-with-control, risk–coverage and geometry-consistency tests showing that the location and grade come from the segmented fracture.
4. **Generalisation and limits.** Zero-shot evaluation on FracAtlas, and an analysis of why the test Dice is capped (outline-size shift between the released training and test annotations).

### 6.2 The proposed model
**SLG-Net with region geometry** (`A3_geometry`): encoder + decoder + region pooling + region geometry + one linear head. The hierarchy, shared trunk and logit adjustment become "extensions examined in the ablation".

### 6.3 How the ConvNeXt U-Net appears
Not as a competitor, but as **the ablation "without the grading head"** (row 2 of the chain). This is the standard way a paper presents its own backbone. The article states plainly that the gain over the backbone is not significant on its own, and that the method's advantage over its backbone is the region-based, explainable decision and the Garden I-II recall.

### 6.4 The name
"SLG-Net" is taken (Fan, Hu, Hu, *SLG-Net: Small-Large-Global feature-based multilevel feature extraction network for ultrasound image segmentation*, IEEE Access 2025). "SMG-Net" is also taken (crack segmentation, 2025). The article needs a name that says what the method does. Suggestions, for you to choose:
- **Region-Geometry Grading Network** (describes the method best);
- **Fracture Region Measurement Network**;
- **Outline-Guided Fracture Grading Network**.

Each acronym must be searched again before submission. In this document "SLG-Net with region geometry" stays the working name.

---

## 7. Can it reach Q3/Q4? What a reviewer will check, and our answer

| What a Q3/Q4 reviewer expects | What we have | Status |
|---|---|---|
| A clearly described new method | Sections 2.1–2.2, code, frozen tag | ready |
| Beats the state of the art on the dataset | Beats the article's AUC on the same test set; beats the article's method re-trained on the same folds by +.093 macro-F1 and +5.7 accuracy points (p < .01) | ready |
| Strong baselines, re-trained the same way | Ten, same folds, same recipe | ready |
| Ablation of each component | Seven-row chain, plus three development ablations | ready; one new run recommended ("geometry without region pooling") |
| Several seeds, mean ± SD | One seed of the proposed model | **2 new seeds needed** |
| Statistical tests | Cluster bootstrap, DeLong, McNemar, randomisation, Wilcoxon, Holm | ready |
| External dataset | FracAtlas job exists; 10 models run | **proposed model not yet run** |
| Explainability / visualisation | Oracle, deletion, risk–coverage, geometry consistency, calibration | deletion to be re-run on the proposed model (in the seed runs); figures to make |
| Reporting checklist | CLAIM 2024 | to fill while writing |
| Code and data availability | Public repository; data from IEEE DataPort | ready |

The likely reviewer objection is "the gain over SegFormer-B2 and over the backbone is not significant". The answer, which the article states in its own words before a reviewer asks: the method is level with the strongest networks on accuracy, significantly better than the published method and most baselines, better on Dice than SegFormer-B2, and it adds an explainable, region-based decision that the counterfactual test confirms. This is a normal, defensible position for Q3/Q4.

---

## 8. How the comparison is presented

**Main table (Table 3 of the article): out of fold, 1,043 femurs, 11 rows**, the ten baselines and the proposed model. Columns: AUC, accuracy, macro-F1, kappa, sensitivity, specificity, Dice (all), Dice (detected), and the Holm p for macro-F1 and accuracy against the proposed model. The proposed model is given as mean ± SD over three seeds; a baseline with several trainings also as mean ± SD.

**Test table (Table 4): the released test set, 210 femurs**, with the article's published row first. Columns: the article's three metrics plus macro-F1, as "one model (mean of 5 fold models)" and "ensemble". A sentence states that 210 femurs cannot separate differences of a few femurs (our earlier power check, `Analysis/10`).

**Rules for the wording (to keep the claims safe):**
- say "significantly outperforms the published YOLOv8-seg approach and six of ten baselines";
- say "matches the strongest baselines (SegFormer-B2, ConvNeXt U-Net) in accuracy while …";
- never say "outperforms all baselines" without "numerically";
- report the test Dice below .77 with the outline-size explanation, never hide it.

---

## 9. How the ablations are presented

**Table 5 (ablation, out of fold, mean ± SD over seeds where available):**

| Row | Model | What it tests |
|---|---|---|
| 1 | ConvNeXt-T classifier | no segmentation |
| 2 | + decoder and mask loss (= the backbone) | does the segmentation task help? |
| 3 | + region pooling | does looking inside the outline help? |
| 4 | + geometry without region pooling (**new run**) | does measuring the outline help on its own? |
| 5 | + region pooling + geometry (**proposed**) | the full method |
| 6–8 | + hierarchy; + shared trunk; + logit adjustment | extensions examined |

Row 4 is the one missing piece. Without it, a reviewer can say the geometry helps only together with pooling. It is one 5-fold run (about 2.5 h), added in Step 50 as the variant `A3G` (run `A3G_geometry_no_region`; the head reads [c, e_g] only). Supplementary Table S2 holds the fold-0 development (teacher forcing, detached mask, pooling scale), each with two seeds where they exist.

**Per-class view (Figure 5):** recall per class for rows 2, 3 and 5, showing where the geometry helps: Garden I-II (31 → 39 of 57) and the grade errors (65 → 60).

---

## 10. Seeds and the evaluation rule written before the new runs

1. **The rule, written and committed first** (as every rule in this project was):
   - primary endpoint: out-of-fold macro-F1 and accuracy, mean of three seeds (seed 2026 = the existing run, plus 3026 and 4026, chosen in `Analysis/22` so that no fold seed repeats);
   - claim of superiority only where the Holm-adjusted p < .05 against a baseline;
   - the test set is reported on the article's three metrics and macro-F1 as confirmation, not used to choose anything;
   - nothing is re-tuned after the new seeds; whatever they give is reported.
2. **What may happen:** the .838 may fall towards .83, because it was the best of several chain models (a winner's-curse effect). With seed noise under .005 (Step 3 check), a mean near .830–.838 is expected. The comparisons against the YOLO models, EfficientNet-B4 and the ConvNeXt-T classifier have margins of .05–.12, so they will very likely stay significant; DeepLabV3+ (+.038) is the one at risk.
3. **Runs** (Analysis/20 Plan 1, adjusted): proposed model × 2 seeds with the oracle and deletion tests (≈ 9 h); geometry-without-pooling (≈ 4.5 h); SegFormer-B2 second seed (≈ 3.5 h); FracAtlas zero-shot for the proposed model (< 1 h). The YOLOv8s-seg second seed (≈ 6 h) is optional, because its gap is large.

---

## 11. How explainability is presented

| Figure or table | Shows | Data |
|---|---|---|
| Figure 6: overlays | x-ray, released outline, predicted outline, decided class, for correct cases of each class and typical errors | the seed runs' saved maps |
| Figure 7: deletion test | example of deletion and matched control, and the bar "correct decisions lost: deletion / control" for the proposed model and the backbone | new seed runs (deletion switched on) |
| Table 6: interpretability | oracle gain, deletion vs control, region-dependence difference against the backbone, risk–coverage, ECE before/after scaling | new seed runs + existing |
| Figure 8: geometry and grade | outline height by Garden grade and area by Evans grade, for released outlines and for the model's outlines | existing geometry files |
| Supplementary: Grad-CAM | optional; included only as a familiar picture, because our deletion test is the stronger evidence | – |

The message: the grade is not a black-box output; it comes from a region the reader can see, and removing that region removes the decision while removing an equal region elsewhere does not.

---

## 12. How generalisation (FracAtlas) is presented

1. Run the existing zero-shot job for the proposed model (`scripts/eval_fracatlas.py`, run `N_fracatlas_zero_shot`, under 1 h).
2. Report for every model: fracture AUC; accuracy, sensitivity and specificity at the HUSJA-UA threshold; **sensitivity at a fixed specificity of 0.90** (threshold-free, so it compares how well each model ranks); Dice on the fractured hips.
3. Say plainly: the ConvNeXt-based models (ours included) rank FracAtlas hips best (AUC .97), but their HUSJA-UA threshold does not transfer (specificity .30–.58), because their fracture scores are over-confident; a shallower network (ResNet-34 U-Net) transfers its threshold better. Name the fix (recalibration on a few local cases, or Plan 2 of `Analysis/20`) as future work.
4. Caveat in the text: FracAtlas has only 23 fractured hips, so sensitivity has wide intervals; specificity (125 healthy hips) and AUC carry the comparison.

---

## 13. The article, section by section

**Working title options:**
- "Segmentation-guided grading of hip fractures on radiographs: classifying from the geometry of the predicted fracture region"
- "Region-geometry grading network for explainable hip fracture classification and segmentation on radiographs"

**Article type:** original research, about 4,000–5,000 words, 6 tables, 8 figures, supplementary material.

| Section | Content | Length |
|---|---|---|
| Abstract | Background (hip fractures; grade drives treatment; the article's YOLO approach); method in two sentences; data and protocol; main numbers (OOF macro-F1 and accuracy mean ± SD, test AUC, accuracy, Dice against the article); deletion result; FracAtlas; conclusion | 250 words, structured |
| 1. Introduction | Clinical need (Garden and Evans grades decide fixation vs arthroplasty); deep-learning work so far classifies whole images or crops; the base article and HUSJA-UA; the gap: the grade is not decided from the fracture region itself, and no test shows what the decision uses; our four contributions | ~700 words |
| 2. Related work | Hip fracture detection and classification (Yang 2025, Xing 2024, Akbarian 2024, Jiménez-Sánchez 2022, González 2025); multi-task segmentation + classification in medical imaging (the chest CT work, BiLoG-Net); explainability by heat maps vs counterfactual tests | ~600 words |
| 3. Materials | HUSJA-UA (counts, six classes, licence), pooling of train + val, 5-fold patient split, released test set; FracAtlas hip subset and crop rule | ~400 words + Table 1 |
| 4. Method | 4.1 overview (Figure 1); 4.2 encoder–decoder; 4.3 region pooling with confidence; 4.4 region geometry (equations for the eight measurements; Figure 2 shows them on one x-ray); 4.5 head and loss; 4.6 teacher forcing and end-to-end training; 4.7 extensions examined (hierarchy, shared trunk, logit adjustment) | ~1,000 words |
| 5. Experiments | Recipe (Table 2); baselines and why each was chosen; metrics; thresholds; statistics; development protocol and freeze; reporting checklist (CLAIM 2024) | ~600 words |
| 6. Results | 6.1 comparison out of fold (Table 3, Figure 3 bar chart with CIs); 6.2 test set and the article (Table 4); 6.3 ablation (Table 5, Figure 5 per class); 6.4 explainability (Table 6, Figures 6–8); 6.5 FracAtlas (Table 7); 6.6 calibration | ~1,200 words |
| 7. Discussion | What the geometry adds (Garden I-II); why region pooling alone does not; why the test Dice is capped (Figure 4, outline-size shift); level with SegFormer-B2 and the backbone, and why the explainable decision still matters; threshold transfer on FracAtlas; clinical use (flagging the least confident 10%, which hold ~40% of errors) | ~800 words |
| 8. Limitations | Section 15 | ~250 words |
| 9. Conclusion | Three sentences | ~100 words |
| Declarations | Data availability (IEEE DataPort, FracAtlas figshare), code (GitHub), ethics (public de-identified data), funding, competing interests, author contributions | – |

**Tables:**
1. Dataset: classes × out-of-fold set / test set / FracAtlas.
2. Training settings of every model.
3. Out-of-fold comparison, 11 models, with Holm p.
4. Test set, with the article's row.
5. Ablation chain.
6. Explainability tests.
7. FracAtlas zero-shot.
- Supplementary: S1 per-class F1 for every model; S2 fold-0 development; S3 folds 1–4 check; S4 calibration; S5 every statistical test.

**Figures:**
1. Architecture (the picture of section 2.1, drawn properly).
2. The eight measurements drawn on one predicted outline.
3. Macro-F1 and accuracy with 95% intervals for all models.
4. Outline-size shift between training and test outlines (why Dice is capped).
5. Per-class recall: backbone, + region pooling, proposed.
6. Overlays of correct cases and typical errors.
7. Deletion test: example and bars.
8. Region height and area by grade (released vs predicted outlines); confusion matrices beside it.

---

## 14. Target journals (check the quartile in JCR at submission)

Quartiles change each June, and the third-party pages we could read today do not state the official JCR quartile reliably. The list gives what we could verify; the final choice must be checked in Clarivate JCR (through your university library) before submission.

| Journal | Publisher | Scope fit | What we could verify today |
|---|---|---|---|
| Physical and Engineering Sciences in Medicine | Springer | medical imaging + AI methods | SCIE; LetPub (crowd-sourced) lists JIF quartile Q3 in Biomedical Engineering and Q2 in Radiology |
| Journal of X-Ray Science and Technology | IOS Press / SAGE | radiograph and CT image analysis | OpenAlex-based quartiles Q2–Q3 (not JCR) |
| Current Medical Imaging | Bentham | medical image analysis | OpenAlex-based Q3 (not JCR) |
| Journal of Medical Imaging | SPIE | medical image computing | OpenAlex-based Q2–Q3 (not JCR) |
| BMC Medical Imaging | BMC (Springer Nature) | imaging AI, open access | SCIE, Radiology category, JIF about 3.9–4.4 by third-party pages; likely Q2, a reach target |
| Journal of Imaging Informatics in Medicine | Springer | imaging AI | JIF about 4.6–5.3 by third-party pages; likely Q1–Q2, a reach target |

Recommendation: write for **Physical and Engineering Sciences in Medicine** or **Journal of X-Ray Science and Technology** first (fit and likely Q3), with **BMC Medical Imaging** as the reach option. Each has an author guide whose length and figure limits the manuscript should follow from the start.

---

## 15. Honest limitations (the article states these)

1. The proposed model was chosen from the ablation chain after its results were seen. Mitigation: two new seeds after a written rule; folds 1–4 check already shows no development inflation.
2. Its gain over its own backbone and over SegFormer-B2 is not significant.
3. The test Dice is below the article's .77, explained by the annotation shift; the article's own method re-trained reaches the same level.
4. FracAtlas: the decision threshold does not transfer; FracAtlas has only 23 fractured hips.
5. One dataset for training, one hospital; no clinician reader study.
6. The released labels are single-reader; grade labels have known inter-observer variation (Garden I/II vs III/IV especially).
7. The test set is small (210 femurs), so test differences of a few femurs are not interpretable.

---

## 16. What happens next, step by step (if you choose Plan 1)

| Step | Work | Who | Time |
|---|---|---|---|
| 1 | Choose the article's name (section 6.4) | you | – |
| 2 | Write and commit the evaluation rule of section 10 | Claude | same day |
| 3 | Add the flag for "geometry without region pooling" with a unit test; add the four runs to `kaggle/runs.json` | Claude | same day |
| 4 | Launch the runs with Save Version: two seeds of the proposed model, geometry without pooling, SegFormer-B2 second seed, FracAtlas zero-shot | you | ≈ 11.7 h of Kaggle in five notebooks (`Analysis/22`) |
| 5 | File the results, statistics with Holm, the seed means, the deletion test on the proposed model | Claude | 1 day |
| 6 | Figures 1–8 and Tables 1–7 | Claude | 1–2 days |
| 7 | Manuscript draft, CLAIM 2024 checklist, cover letter | Claude, you review | 3–4 days |
| 8 | Literature search repeated on Scopus; journal checked in JCR | you (library access) | – |

**The one decision for you now** is still the open card (Plan 1, 2 or 3). This report is the detailed form of Plan 1.

---

## Sources
- González et al., Classification and segmentation of hip fractures in x-rays, Insights into Imaging 2025. https://doi.org/10.1186/s13244-025-01958-y
- Yang et al., Garden classification of femoral neck fracture using deep-learning algorithm, Scientific Reports 2025. https://doi.org/10.1038/s41598-025-27766-4
- Xing et al., A deep learning algorithm that aids visualization of femoral neck fractures and improves physician training, Injury 2024 (via PubMed). https://doi.org/10.1016/j.injury.2024.111997
- Akbarian et al., AI classification of hip fractures using the AO-OTA framework, Acta Orthopaedica 2024. https://doi.org/10.2340/17453674.2024.40949
- Jiménez-Sánchez et al., Curriculum learning for improved femur fracture classification, Medical Image Analysis 2022 (via PubMed). https://doi.org/10.1016/j.media.2021.102273
- BiLoG-Net, arXiv 2607.10188 (2026). https://arxiv.org/abs/2607.10188
- Multi-task learning for classification, segmentation, reconstruction, and detection on chest CT scans, arXiv 2308.01137. https://arxiv.org/abs/2308.01137
- Fan, Hu, Hu, SLG-Net, IEEE Access 2025 (the name clash). https://doi.org/10.1109/ACCESS.2025.3528380
- SMG-Net (crack segmentation, the second name clash). https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12629464/
- Menon et al., Long-tail learning via logit adjustment, ICLR 2021.
- Tejani et al., CLAIM 2024 update, Radiology: Artificial Intelligence 2024. https://pmc.ncbi.nlm.nih.gov/articles/PMC11304031
- Journal checks: LetPub (https://www.letpub.com/journal-selector/journal/11277), journalmetrics.org pages for the journals listed, scijournal.org and wos-journal.info pages for BMC Medical Imaging and Journal of Imaging Informatics in Medicine (third-party, not official JCR).
