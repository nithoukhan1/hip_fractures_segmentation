# Report 25: every question answered, step by step (MaskGeo-Net)

**Date:** 9 December 2026. **Step 53 of the project.**

**Article title (chosen by you, 9 December 2026):** *MaskGeo-Net: mask-guided region and geometry features for explainable femoral fracture classification and segmentation on radiographs.*

**What this report is.** You asked, after the briefing of report 24, for a deeper and plainer explanation of every part of the work, so that you can understand it fully, present it to your supervisor and defend it. This report answers your questions **in the order you asked them**, one section per question. Every number comes from a filed result. The source is named under each table.

**New material made for this report (no new training):**
- `results/analysis/P_full_tables/tables.md`: every model on every standard metric, out of fold and on the test set, per class, error types and the ablation chain with segmentation metrics. It is produced by `scripts/paper_full_tables.py`.
- `figures/explainer/`: nine new diagrams and charts. They are produced by `scripts/draw_explainer_figures.py`. They are drafts of the paper's method figures.

**How to read the names.** "MaskGeo-Net" is the proposed model; its run folders are `A3_geometry` (seed 2026), `A3_geometry_s3026` and `A3_geometry_s4026`. "The backbone" is the ConvNeXt U-Net, the network MaskGeo-Net is built on. "Out of fold" means predictions on the 1,043 training femurs, each made by a model that never saw that femur (section 3). "The test set" is the 210 femurs the dataset authors released for testing.

## Contents
1. The dataset and its classes
2. FracAtlas and the zero-shot test
3. Five-fold cross-validation: how, and on what basis
4. Why ten baselines, and why some beyond the article's
5. The metrics: what each one means, which matter most, and where we win
6. Paired statistics, Holm correction and three seeds under a rule fixed in advance
7. The region-deletion test
8. "Test outlines are 35–40% smaller": what it means
9. The architecture, drawn again clearly
10. The five changes one by one: region pooling, region geometry, the head, teacher forcing, end-to-end training
11. The framework end to end, and what "explainable" means here
12. The statistical tests: purpose, how they were done, whether to show them as a figure
13. "Reported without claims": out of fold versus test, and which metrics rank the models
14. The seed ensemble
15. The ablation, now with segmentation metrics, and the "extensions that did not help"
16. The explainability results, explained
17. FracAtlas: why the ResNet-34 U-Net looks good on some metrics, and the Dice
18. Against our other models: all tables
19. Visualisation: each figure, how it is made, Grad-CAM, and article-style comparisons
20. "The gain over the strongest networks is not significant": does it weaken us, can we leave it out?
21. Training setup: epochs, batch, optimiser, and why these values
22. The whole project in one story
23. The complete checklist: done and remaining
24. Plagiarism and AI-writing detectors
25. The next plan
26. Sources

---

## 1. The dataset and its classes

### 1.1 Where it comes from
- **Name:** HUSJA-UA femoral fracture dataset. "HUSJA" is Hospital Universitario de San Juan de Alicante (Spain), and "UA" is the University of Alicante.
- **Published by:** the authors of the base article (González et al. 2025), on IEEE DataPort, under the CC BY 4.0 licence. This licence lets anyone use it with credit.
- **Period and devices:** x-rays taken from 2010 to 2021, on five x-ray machines from three makers.
- **Annotation:** two radiologists (3 and 20 years of experience) drew a polygon around each fracture and gave it a location and a grade. Only the test images were also reviewed by a committee that added a third radiologist, a musculoskeletal specialist.

### 1.2 What one sample is
- The authors found each femur on every pelvis x-ray with a detector and cut it out. Each femur becomes one image, 1,024 × 1,536 pixels, in 8-bit grey.
- About one third of each crop is black. These are areas outside the original x-ray.
- One x-ray usually gives two femurs (left and right). 398 x-rays show a fractured femur together with the healthy other side.
- **We use the images at 512 × 768 pixels** (half size). This fits two GPUs and keeps every model on the same input.

### 1.3 The six classes and what they mean

| Class | What it is on the x-ray | Why it matters for treatment | Training femurs | Test femurs |
|---|---|---|---|---|
| No fracture | Healthy upper femur | – | 363 | 65 |
| Femoral neck, Garden I-II | Break in the narrow neck below the ball of the hip. The pieces are **not displaced** (still aligned) | Usually fixed with screws, keeping the patient's own hip | 57 | 16 |
| Femoral neck, Garden III-IV | Neck break with the pieces **displaced** (moved apart or rotated) | In older patients usually a hip replacement | 254 | 41 |
| Pertrochanteric, Evans I-II | Break through the bony bumps (trochanters) below the neck. **Stable**: few pieces, inner wall intact | Usually a sliding hip screw | 134 | 34 |
| Pertrochanteric, Evans III-V | Same region, **unstable**: more pieces or a broken inner wall | Usually an intramedullary nail | 199 | 42 |
| Subtrochanteric | Break just below the trochanters, in the shaft | Usually a nail; not graded in this dataset | 36 | 12 |
| **Total** | | | **1,043 femurs, 701 x-rays** | **210 femurs, 146 x-rays** |

**In one sentence:** the class combines **where** the break is (neck, trochanter region or below) and **how bad** it is (displaced or not, stable or not). That is why the paper says "classification", not "grading".

**Why the grades are hard:**
- **Garden I-II** is rare (57 femurs) and subtle: an undisplaced break can be a thin line. It is the weakest class for every model and for the base article.
- **Subtrochanteric** is the rarest (36 femurs). One test femur changes its recall by about 8 points.

### 1.4 Facts we found about the dataset (all go into the paper)
1. **The authors' validation set was not released.** The `val/` folder is empty. Other users reported the same on IEEE DataPort. This is why we use cross-validation (section 3).
2. **No patient identifiers** are released, only femur and x-ray numbers. So our folds are grouped by x-ray, not by patient (section 3.4).
3. **The test outlines are drawn smaller** than the training outlines for neck fractures (section 8).
4. **The outline's shape carries the grade.** Using only the released outlines and no image at all:
   - the outline's height separates Garden I-II from III-IV with an AUC of .81 on training and .84 on test;
   - the outline's area separates Evans I-II from III-V with an AUC of .80 and .75;
   - the outline's vertical position alone gives the right location for 80% of test femurs.

   This finding is the origin of MaskGeo-Net's region geometry (section 10.2).
5. **Most healthy femurs are the other side of a fractured patient.** This is why both femurs of one x-ray are always kept in the same fold.

---

## 2. FracAtlas and the zero-shot test

### 2.1 What FracAtlas is
FracAtlas is a public dataset of 4,083 musculoskeletal x-rays from hospitals in Bangladesh (Abedeen et al. 2023, *Scientific Data*). It has fracture labels and fracture outlines for hands, legs, hips and shoulders. It has **no** Garden or Evans grades.

### 2.2 What we took from it
We cut out every hip that could be cropped like a HUSJA-UA femur, with a fixed crop rule written before testing (report 11, section 8.4). This gave **148 hips: 23 fractured and 125 healthy**.

### 2.3 What "zero-shot" means
"Zero-shot" means **the model sees nothing from the new dataset before it is tested on it**:
- no FracAtlas image is used for training;
- no setting is tuned on FracAtlas, not even the decision threshold. Each model uses the threshold it chose on its own HUSJA-UA out-of-fold predictions;
- each model is used exactly as it was trained on HUSJA-UA: its five fold models are averaged.

The opposite would be "fine-tuning", where the model is trained a little more on the new data. That would show how well it **can adapt**, not how well it **generalises as it is**.

### 2.4 Was it only two classes?
**Yes, for the classification part.** FracAtlas says only whether a hip is fractured, not its location class or grade. So we test:
1. **fracture / no fracture**: accuracy, sensitivity, specificity, AUC, and sensitivity at a specificity of .90;
2. **the outline**: Dice on the 23 fractured hips (a missed fracture counts as 0).

The six-class part cannot be tested on FracAtlas. The paper says so.

### 2.5 Why it is defensible
1. **It is the strictest kind of external test.** Nothing is tuned on the target hospital. A model that passes it has learned something that transfers, not something that was fitted to the new data.
2. **It is what clinical deployment looks like.** A hospital buys a model and uses it as it is, with the threshold it came with.
3. **We report a threshold-free measure too.** AUC and "sensitivity at specificity .90" do not depend on the HUSJA-UA threshold. So we can separate two questions:
   - can the model **rank** fractured hips above healthy ones in a new hospital? (AUC)
   - does its **threshold** still work there? (accuracy, specificity)
4. **Every model gets exactly the same treatment**, including the article's method.
5. **We make no claim from it.** With 23 fractured hips, one hip moves the sensitivity by 4.3 points. So the paper reports FracAtlas as "external evidence", not as a win (section 13).

### 2.6 The results
Source: `results/analysis/P_fracatlas_table/fracatlas_table.md`.

| Rank | Model | Accuracy | Sensitivity | Specificity | AUC (95% CI) | Sensitivity at specificity 0.90 | Dice |
|---|---|---|---|---|---|---|---|
| 1 | SegFormer-B2, seed 3026 | **0.939** | 0.870 | 0.952 | **0.981** (0.963–0.999) | **1.000 (23 of 23)** | 0.479 |
| 2 | MaskGeo-Net (proposed), seed 3026 | 0.838 | **1.000** | 0.808 | 0.976 (0.954–0.998) | 0.957 (22 of 23) | **0.521** |
| 3 | MaskGeo-Net (proposed), seed 2026 | 0.797 | **1.000** | 0.760 | 0.974 (0.949–0.998) | 0.957 (22 of 23) | 0.510 |
| 4 | ConvNeXt U-Net (the backbone) | 0.635 | **1.000** | 0.568 | 0.972 (0.943–1.000) | 0.957 (22 of 23) | 0.485 |
| 5 | ResNet-34 DeepLabV3+ | 0.932 | 0.783 | **0.960** | 0.969 (0.944–0.994) | 0.957 (22 of 23) | 0.454 |
| 6 | MaskGeo-Net (proposed), seed 4026 | 0.912 | 0.957 | 0.904 | 0.967 (0.938–0.995) | 0.957 (22 of 23) | 0.490 |
| 7 | Ablation: geometry without region pooling | 0.541 | **1.000** | 0.456 | 0.967 (0.934–1.000) | 0.957 (22 of 23) | 0.481 |
| 8 | SegFormer-B2, seed 2026 | 0.905 | 0.957 | 0.896 | 0.967 (0.941–0.994) | 0.957 (22 of 23) | 0.518 |
| 9 | Full first design (hierarchy, shared trunk, logit adjustment) | 0.405 | **1.000** | 0.296 | 0.967 (0.926–1.000) | 0.913 (21 of 23) | 0.494 |
| 10 | ResNet-34 U-Net | 0.932 | 0.826 | 0.952 | 0.964 (0.932–0.996) | 0.913 (21 of 23) | 0.441 |
| 11 | EfficientNet-B4 classifier | 0.777 | 0.957 | 0.744 | 0.959 (0.904–1.000) | 0.957 (22 of 23) | – |
| 12 | DenseNet-121 classifier | 0.655 | 0.957 | 0.600 | 0.956 (0.913–0.999) | 0.957 (22 of 23) | – |
| 13 | ConvNeXt-Tiny classifier | 0.635 | 0.957 | 0.576 | 0.956 (0.909–1.000) | 0.913 (21 of 23) | – |
| 14 | YOLOv8s-seg 1024 (the article's method) | 0.595 | **1.000** | 0.520 | 0.922 (0.873–0.972) | 0.696 (16 of 23) | 0.471 |
| 15 | YOLO11s-seg 1024 | 0.561 | 0.957 | 0.488 | 0.886 (0.816–0.957) | 0.652 (15 of 23) | 0.474 |

*Mean of the three MaskGeo-Net seeds: accuracy .849, sensitivity .986, specificity .824, AUC .972, 22 of 23 at specificity .90, Dice .507.*

**What it says:**
- MaskGeo-Net **ranks** hips from another hospital as well as the best networks (AUC .97, 22 of 23 found at specificity .90).
- It **keeps its threshold** much better than its own backbone (specificity .82 versus .57) and than the article's method (.52). Its backbone and the article's method call almost half of the healthy FracAtlas hips "fractured".
- The article's method ranks clearly worse in the new hospital (AUC .92; only 16 of 23 at specificity .90).
- SegFormer-B2 transfers as well or slightly better. We say so.

Section 17 explains why the ResNet-34 networks look good on accuracy, and why Dice is about .5 for everyone.

---

## 3. Five-fold cross-validation: how, and on what basis

![Five-fold cross-validation](../figures/explainer/6_cross_validation.png)

*Figure 6. How the 1,043 training femurs are used five times, and where the released test set comes in.*

### 3.1 Why we need it
A model is normally built with three sets:
- a **training set** to learn from;
- a **validation set** to choose things: when to stop, which threshold, which design;
- a **test set**, used once at the end.

The authors' validation set (201 femurs) was not released. We had two options:
1. **Cut a new validation set** of about 200 femurs from the 1,043. That leaves fewer femurs for training, and 200 femurs is noisy: Garden I-II would have about 11 femurs, so one femur would move its recall by 9 points.
2. **Five-fold cross-validation**, which uses every femur for validation exactly once. We chose this.

### 3.2 How it works, step by step
1. **Split once.** The 1,043 training femurs are divided into five groups ("folds") of 208–209 femurs each. The split is saved in `splits/folds_v1.csv` and never changes. It was made with the fixed random seed 2026.
2. **Train five times.** Model 1 learns from folds 2–5 and predicts fold 1. Model 2 learns from folds 1, 3, 4 and 5 and predicts fold 2. And so on.
3. **Join the predictions.** Every femur now has exactly one prediction, from a model that never saw it. These 1,043 predictions are the **out-of-fold predictions**. They act as one validation set five times larger than a held-out one.
4. **Choose the threshold on them.** The fracture threshold is the cut-off on the fracture probability that maximises **Youden's index** (sensitivity + specificity − 1). It is chosen on the out-of-fold predictions only, never on the test set.
5. **Test.** Each of the five fold models also predicts the 210 test femurs. We report the test set two ways:
   - **"one model"**: the average of the five fold models' scores. This is comparable with the article's single model;
   - **"five-fold ensemble"**: the five models' probabilities averaged per femur, then one decision.
6. **No early stopping.** Every model trains for exactly 60 epochs and keeps its final weights. So nothing is chosen by looking at the fold the model predicts.

### 3.3 On what basis the folds were made
- **Grouped by x-ray.** Both femurs of one x-ray always fall into the same fold. Otherwise, the healthy left hip of a patient could be in training while the fractured right hip of the same x-ray is being tested.
- **Stratified by class.** Each fold has the same share of each class: Garden I-II has 11–12 femurs per fold and subtrochanteric 7–8. Without this, one fold could get almost no rare fractures.
- **Duplicates kept together.** The one pixel-identical image pair we found stays in one fold.
- **Checked on Kaggle.** Every Kaggle run recomputes a fingerprint of file names, classes and pixel hashes, which proves the data on Kaggle is the same as ours.

### 3.4 The one limitation, and the honest wording
Patient identifiers are not released, so we could **not** group the folds by patient. Two different x-rays of the same person could fall into different folds. This could make out-of-fold numbers slightly optimistic. Three facts keep this small:
1. it affects all models equally, so the **comparisons** between models stay fair;
2. the **test set** was separated by the authors, so test results are not affected;
3. our out-of-fold accuracy (88–89%) is close to our test accuracy (86–88%): there is no sign of a large leak.

**Never write "patient-level cross-validation".** Write: *"Folds were grouped by radiograph and stratified by class; patient identifiers are not released, so folds could not be grouped by patient."*

---

## 4. Why ten baselines, and why some beyond the article's

### 4.1 What the article compared
- **Its own method:** YOLOv8-seg in three sizes (nano, small, medium) and four image sizes. It chose **small at 1,024 pixels**.
- **Image classifiers:** VGG16, DenseNet121, InceptionV3, ResNet50V2 and EfficientNet-B4, trained in TensorFlow. These give a class only, without an outline.

### 4.2 Our ten baselines, in four families

| Family | Baseline | Why it is there |
|---|---|---|
| **The article's method** | 1. YOLOv8s-seg at 1,024 px | The article's final model, retrained by us under its protocol. The most important comparison |
| | 2. YOLOv8s-seg at 640 px | The article's second image size, and the Ultralytics default |
| | 3. YOLO11s-seg at 1,024 px | The newer version of the same family, which a reviewer will ask about |
| **Image classifiers** (as the article did) | 4. DenseNet-121 | One of the article's classifiers, among its best |
| | 5. EfficientNet-B4 | The article's other strong classifier |
| | 6. ConvNeXt-Tiny classifier | The same encoder as our model, without any segmentation. It shows what segmentation adds |
| **Segmentation networks with a class head** | 7. ResNet-34 U-Net | The classic medical segmentation network |
| | 8. ResNet-34 DeepLabV3+ | The other classic segmentation design |
| | 9. SegFormer-B2 | A modern transformer segmenter |
| | 10. ConvNeXt U-Net | **Our backbone.** MaskGeo-Net minus our changes. The fairest test of the changes |

### 4.3 Why we did not copy the article's list exactly
1. **VGG16, InceptionV3 and ResNet50V2 are from 2014–2016** and were weaker than DenseNet and EfficientNet in the article itself. A reviewer in 2027 will ask for **modern** networks, not old ones. Beating outdated networks proves little.
2. **We kept the article's two best classifiers** (DenseNet, EfficientNet), so the article's classifier comparison is still covered.
3. **YOLOv8 nano was dropped** because the article itself chose small as its final model. The nano model was weaker in the article's own tables.
4. **The article did not compare any segmentation network** other than YOLO. Our model segments, so it must be compared with the standard segmentation networks (U-Net, DeepLabV3+, SegFormer). Without them a reviewer would say: "your gain could just be from using a U-Net".
5. **The backbone is mandatory.** It is the only way to show that our five changes, not the encoder, make the difference.

**How to say it in the paper:** *"Baselines cover the base article's method (retrained under its protocol, plus its newer YOLO11 version), its two strongest image classifiers, a modern classifier with our encoder, and four segmentation networks with a classification head, including our own backbone."*

---

## 5. The metrics: what each one means, which matter most, and where we win

### 5.1 Each metric in plain words

**Fracture / no fracture (two classes):**
- **Sensitivity (recall for fracture):** of all fractured femurs, the share the model calls fractured. A missed fracture is the worst error clinically.
- **Specificity:** of all healthy femurs, the share the model calls healthy.
- **AUC (area under the ROC curve):** the chance that the model gives a random fractured femur a higher fracture score than a random healthy one. 1.0 is perfect, 0.5 is guessing. It does not depend on a threshold.

**Six classes:**
- **6-class accuracy:** the share of femurs given exactly the right class. **The article's main metric.** Its weakness: with imbalanced classes, it is dominated by the common classes.
- **Macro-F1:** the F1 score (the balance of precision and recall) computed for each of the six classes, then averaged with **equal weight**. Garden I-II (57 femurs) counts as much as "no fracture" (363). **This is the best single measure for imbalanced classes**, which is why it is our primary endpoint.
- **Cohen's kappa:** agreement between the model and the radiologists, corrected for the agreement expected by chance. It is the usual way to report agreement in radiology.
- **Balanced accuracy:** the average of the six per-class recalls.
- **Per-class recall:** for each class, the share of its femurs found. We report Garden I-II recall separately because it is the hardest class.

**Segmentation (the outline):**
- **Dice:** the overlap between the predicted and the true outline: 2 × (overlap) / (predicted area + true area). 1.0 is perfect.
  - **Dice (all fractures):** over every fractured femur; a missed fracture counts as 0. This is the strict version.
  - **Dice (detected):** only over the fractures the model found. This is how the article seems to report it (it does not say).
- **IoU (intersection over union):** overlap / union. It always ranks models the same way as Dice; it is reported because some readers expect it.

**Error types** (to explain where models fail):
- **detection:** a fracture missed or a healthy femur called fractured;
- **location:** right "fractured" decision, wrong region (for example neck instead of pertrochanteric);
- **grade:** right region, wrong grade (for example Garden I-II instead of III-IV).

### 5.2 Which metrics matter most, and why
These were fixed **before** the final runs (report 22):
1. **Classification, primary:** **macro-F1, out of fold.** It is fair to the rare classes and uses all 1,043 femurs.
2. **Classification, co-primary:** **6-class accuracy, out of fold.** It is the article's metric, so readers can compare.
3. **Segmentation:** **Dice (all fractures), out of fold.** It does not reward a model for skipping hard cases.
4. **Secondary:** AUC, sensitivity, specificity, kappa, balanced accuracy, Garden I-II recall, IoU.

### 5.3 Where we win (out of fold)

| Comparison | Macro-F1 | 6-class accuracy | AUC | Dice (all fractures) |
|---|---|---|---|---|
| Against the article's method (YOLOv8s-seg 1024) | **+.08 to +.09, significant in 3 of 3 seeds** | **+4.5 to +5.7 points, significant in 3 of 3** | **.996 vs .975, significant** | **.773 vs .740, significant** |
| Against the other two YOLO models | **significant, 3 of 3** | **significant, 3 of 3** | significant | significant |
| Against EfficientNet-B4 | **significant, 3 of 3** | **significant, 3 of 3** | higher | (no outline) |
| Against the ConvNeXt-Tiny classifier | **significant, 2 of 3** | **significant, 2 of 3** | higher | (no outline) |
| Against DenseNet-121 | higher, not significant | higher, not significant | higher | (no outline) |
| Against the ResNet-34 U-Net and DeepLabV3+ | higher, significant in 1 of 3 | **significant, 2 of 3** | higher | significantly higher |
| Against SegFormer-B2 | higher, not significant | level | level | higher in 2 of 3 seeds |
| Against the ConvNeXt U-Net (backbone) | level | level | level | level |

Sources: `results/analysis/P_rule_verdict/verdict.md` and the three `P_A3_geometry*_vs_baselines/stats.md` files.

**The count for the paper:** MaskGeo-Net is **numerically first on macro-F1 among all eleven models**. It is **significantly better than 5 of 10 baselines on macro-F1 and 7 of 10 on accuracy**, including the article's method in every seed. It is level with SegFormer-B2 and with its own backbone.

### 5.4 Which results make the idea most defensible
1. **Against the article: large and significant** on both macro-F1 and accuracy, out of fold, in every seed.
2. **Garden I-II recall** (the class the article itself calls weakest): .68 on seed 2026 versus .54 for the backbone and .51 for the article's method. The mean of three seeds (.64) is also above every baseline (the best baseline reaches .61).
3. **The decision really uses the fracture region** (section 7): 71–76% of correct decisions are lost when the region is blurred, versus 49% for the backbone. This is significant (p < .001) in both seeds tested.
4. **The threshold transfers to another hospital** better than the backbone's and the article's (FracAtlas specificity .82 versus .57 and .52).

The full tables of every model and every metric are in section 18.

---

## 6. Paired statistics, Holm correction and three seeds under a rule fixed in advance

### 6.1 What each part means
1. **Paired statistics.** Both models are judged on **the same femurs**, and we look at the femurs where they disagree. For example, for accuracy: on how many femurs is model A right and B wrong, and the reverse? Pairing removes the noise from "some femurs are just hard", so it detects real differences with fewer cases.
2. **Cluster bootstrap over x-rays.** Two femurs from one x-ray are not independent (same patient, same machine). So when we resample to get confidence intervals, we resample **whole x-rays** (2,000 times), not single femurs. This gives honest, slightly wider intervals.
3. **Holm correction.** We compare against **ten** baselines. If you run ten tests at the 5% level, the chance that at least one shows a false "win" is about 40% (1 − 0.95¹⁰). Holm's method controls this:
   - sort the ten p-values from smallest to largest;
   - multiply the smallest by 10, the next by 9, and so on down to 1;
   - keep each adjusted value at least as large as the one before it.

   A difference counts only if its **adjusted** p-value is below .05. This keeps the chance of any false win across the ten comparisons at 5%. Holm is always at least as powerful as the older Bonferroni method.
4. **Three seeds.** A "seed" is the number that starts the random parts of training: the initial weights of the new layers, the order of the images, and the random augmentations. Two trainings with different seeds give slightly different models. One lucky seed can look better than it is. So MaskGeo-Net was trained **three times** (seeds 2026, 3026, 4026), each time with all five folds.
5. **A rule fixed in advance.** Before the final runs, we wrote down and committed (report 22, in the repository with a date) exactly what counts as "significantly better":
   - the adjusted p-value is below .05 **in at least 2 of the 3 seeds**, and the mean difference is above 0;
   - for SegFormer-B2, which was also trained twice, the win must hold against **both** of its trainings.

   Because the rule existed before the results, nobody can say we chose the rule after seeing which one made us look good. Medicine calls this **pre-registration**.

### 6.2 Is it necessary to report?
- **Not every journal demands it**, but reviewers in medical imaging increasingly do. The CLAIM checklist (the Checklist for Artificial Intelligence in Medical Imaging, updated in 2024), which many radiology journals ask authors to fill in, asks how uncertainty and statistical significance were measured.
- **It is our strongest defence.** Without it, a reviewer can say: "your 1–2 point gain is noise". With it, we can show **which** gains are real (the article's method, YOLO11, EfficientNet, the ConvNeXt classifier) and which are not (the backbone, SegFormer), and that nothing was cherry-picked.
- **It costs nothing more.** It is already done for every comparison.

**So yes: report it.** It goes in one paragraph of the Methods ("Statistical analysis") and in the main results table, as a mark next to each significant difference.

### 6.3 How to defend it if asked
- *"Why Holm and not Bonferroni?"* Holm controls the same error and is never less powerful.
- *"Why not just report the best seed?"* Because a single seed can be lucky. We report the mean and the standard deviation of three seeds, and the significance rule needs agreement across seeds.
- *"Why resample x-rays and not femurs?"* Because two femurs from one x-ray share the patient and the machine, and treating them as independent would give intervals that are too narrow.
- *"Isn't the rule too strict?"* It is stricter than most papers in the field, which usually compare one run with one run without correction. That makes our wins more believable, not less.

---

## 7. The region-deletion test

![The region-deletion test](../figures/explainer/7_deletion_test.png)

*Figure 7. Panels a–c are drawings. Bars: correct fracture decisions lost when the predicted region is blurred (orange) and when an equal region elsewhere is blurred (grey).*

### 7.1 What it means
The question is simple: **does the model's decision really come from the fracture it outlined?** Many models draw an outline and also give a class, but the class may come from something else in the image (the other hip, the image edge, the size of the bone). The deletion test checks this directly.

### 7.2 How it works, step by step
1. Take every fractured femur that the model classified **correctly**.
2. Take the model's **own predicted fracture region** and enlarge it by 8 pixels (so the fracture's edges are covered too).
3. **Blur that region strongly** (a Gaussian blur with a width of 16 pixels). The blur removes the fracture line but keeps the local brightness, so no new edge or black hole appears. A black hole would be an unfair test, because the model has never seen one.
4. Run the model again on the blurred image. Count how many of the correct decisions become wrong.
5. **The control:** blur **the same shape and size somewhere else** on the bone, with similar brightness (at least 0.8 of the region's) and without touching the fracture region. Run the model again and count again.
6. **Compare.** If the decision collapses when the fracture region is blurred, but not when an equal region elsewhere is blurred, the decision **depends on the region**, not just on "any change to the image".
7. **Compare two models with paired statistics.** We ran the same test on the backbone (ConvNeXt U-Net), on the femurs that both models got right, with McNemar's test and a cluster bootstrap interval.

### 7.3 The results
Sources: `results/analysis/P_interp_s3026/interpretability.md`, `results/analysis/P_interp_s4026/interpretability.md`.

| Model | Correct decisions lost: region blurred | Correct decisions lost: equal region elsewhere |
|---|---|---|
| MaskGeo-Net, seed 3026 | **70.9%** (399 of 563) | 0.9% (5 of 563) |
| MaskGeo-Net, seed 4026 | **76.2%** (429 of 563) | 1.1% (6 of 563) |
| ConvNeXt U-Net (backbone) | 48.8% (274 of 562) | 1.4% (8 of 562) |

- **Paired difference against the backbone:** +21.5 points (95% interval 17.2 to 25.8) for seed 3026 and +27.0 points (22.7 to 31.5) for seed 4026; both p < .001.
- **On the test set** the same pattern holds: +14.2 and +21.9 points.

### 7.4 Why this approach and not only a heat map
- **Heat maps (Grad-CAM and similar)** show which pixels influence the output. But studies have shown that heat maps can look plausible even when the model relies on something else; some barely change when the model's weights are randomised (Adebayo et al. 2018).
- **The deletion test is counterfactual:** it asks "what would the model decide if the fracture were not there?". It **measures** dependence instead of showing a picture.
- The control region rules out the easy explanation "any blur confuses the model".
- Deletion tests come from the explainability literature: pixel flipping and region perturbation (Samek et al. 2017), deletion curves (Petsiuk et al. 2018) and remove-and-retrain (Hooker et al. 2019). **Our version adds two things:** a matched control region, and a paired statistical comparison between two models.

### 7.5 How to claim it as a contribution
Write it as **contribution 3, "evidence of what the decision uses"**, and be precise:
- **Do say:** *"Blurring the predicted fracture region removed 71–76% of correct fracture decisions, versus about 1% for a matched control region, and 22–27 points more than for the same network without region pooling and geometry (p < .001)."*
- **Do not say:** "the model is explainable" without the numbers, or "the model thinks like a radiologist".
- The novelty is **not** the idea of deletion itself; it is applying a controlled, paired deletion test to show that a fracture classifier's decision is tied to its own segmentation. Fracture papers we found show only heat maps.

---

## 8. "Test outlines are 35–40% smaller": what it means

![Outline-size shift](../figures/explainer/8_outline_size_shift.png)

*Figure 8. Median outline area as a share of the crop, training versus test, per class.*

### 8.1 In plain words
The radiologists drew an outline around each fracture. For **neck fractures**, the outlines in the **test set are 35–40% smaller** than the outlines in the training set, for the same kind of fracture.

| Class | Median outline area, training (% of crop) | Median outline area, test (% of crop) |
|---|---|---|
| Neck, Garden I-II | 2.9 | 1.9 |
| Neck, Garden III-IV | 4.8 | 2.9 |
| Pertrochanteric, Evans I-II | 5.4 | 5.7 |
| Pertrochanteric, Evans III-V | 8.6 | 7.6 |
| Subtrochanteric | 8.0 | 9.5 |

### 8.2 Why it happened
The most likely reason: **only the test set was reviewed by the committee** with the third, specialist radiologist. The committee seems to have drawn neck outlines more tightly, around the fracture line itself.

### 8.3 Why it matters
- Every model learns to draw outlines **the way the training outlines were drawn**. On the test set, models draw neck outlines **about 1.8–2 times** as large as the test outlines.
- A correct but "too generous" outline gets a lower Dice. So **every model's test Dice is capped**, including the article's own method retrained by us (.741, versus .77 in the article).
- It is **not** an error of our model. It is a difference between how training and test outlines were drawn. The paper shows it as a figure and explains it, instead of hiding the lower Dice.
- It also explains why we use **out-of-fold Dice** (training-style outlines on both sides) as the main segmentation result.

---

## 9. The architecture, drawn again clearly

![MaskGeo-Net architecture](../figures/explainer/1_architecture.png)

*Figure 1. Blue = the backbone we start from (ConvNeXt U-Net). Orange = what MaskGeo-Net adds. Read it in three rows.*

**Top row: segmentation (output 1).**
1. **Input:** one femur crop, 512 × 768 pixels.
2. **Encoder (ConvNeXt-Tiny, pretrained on ImageNet):** turns the image into feature maps at four scales. The deepest one, at 1/32 of the image size, is a 24 × 16 grid with 768 numbers per cell.
3. **Decoder (U-Net):** turns the features back into a full-size **fracture probability map** m: for each pixel, the probability that it belongs to the fracture.
4. **Output 1:** the **mask** = pixels where m ≥ 0.5. Its border is the outline.

**Middle row: what the classifier reads.**
- **Global context c (768 numbers):** the average of the deepest features over the whole image. This is what a normal classifier uses.
- **Module 1, region pooling r (768 numbers):** the features averaged **only inside the predicted fracture region** (section 10.1).
- **Module 2, region geometry e_g (64 numbers):** eight **measurements of the predicted outline**, passed through a small layer (section 10.2).

**Bottom row: classification (output 2).**
- **Module 3, the head:** c, r and e_g joined side by side (1,600 numbers) → one linear layer → six class probabilities (section 10.3).
- **Output 2:** the class, and the fracture probability.

**Training only (not drawn as boxes, shown as a note):** teacher forcing (section 10.4) and end-to-end training (section 10.5).

**Size:** 31.95 million parameters, versus 31.93 million for the backbone. The changes add only about 20,000 parameters.

---

## 10. The five changes one by one

For each change: what it is, how it works, where the idea comes from, what is new, and how to present it.

### 10.1 Change 1: region pooling ("look only where the fracture is")

![Region pooling](../figures/explainer/2_region_pooling.png)

*Figure 2. The feature grid, the predicted map shrunk to the same grid, and the weighted average.*

**What it is.** A second summary of the image, made only from the part of the image inside the predicted fracture region.

**How it works, step by step:**
1. Shrink the probability map m to the size of the deepest feature grid (24 × 16) by averaging. Each cell now holds "how much of this cell is fracture".
2. Multiply each cell's 768 features by that cell's weight, add them up, and divide by the sum of the weights. This is a **weighted average**: cells inside the fracture count fully, cells outside count almost nothing.
3. Normalise the result (LayerNorm), so its scale matches the global context.
4. Multiply by **q**, the model's confidence that there is a region at all (the mean of the 500 most probable pixels). If the model sees no fracture, q is near 0 and r is near 0, so an empty region cannot invent a fracture.
5. The result is r, 768 numbers. **It has no learned weights of its own.**

**Why only the deepest grid.** On fold 0 we tried pooling at several scales. Pooling at 1/32 gave +.052 macro-F1 over pooling elsewhere (+.056 with a second seed). The deepest features carry the meaning ("this is a displaced fracture"), while shallow features carry edges.

**Where it comes from.** Averaging features under a mask is known as **masked average pooling**. It is used in few-shot segmentation (for example PANet, Wang et al. 2019; SG-One, Zhang et al. 2020) and recently, in a soft form, for breast masses (BiLoG-Net, 2026).

**What is new.** Using the network's **own predicted fracture map**, trained in the same network, to decide a **hip-fracture class**. Hip-fracture papers we found classify from the whole image or from a box crop.

**How to present it.** One equation and one sentence: *"r = LN(Σ m̃ᵢ fᵢ / Σ m̃ᵢ) · q, where m̃ is the predicted map averaged to the feature grid."* Say that it adds no parameters.

### 10.2 Change 2: region geometry ("measure the fracture")

![Region geometry](../figures/explainer/3_region_geometry.png)

*Figure 3. The eight measurements, computed from the soft predicted map, then one small layer.*

**What it is.** Eight numbers that describe the **shape, size and position** of the predicted fracture region. They are computed with smooth formulas directly from the probability map.

**The eight measurements:**

| # | Measurement | What it captures | Linked clinical fact |
|---|---|---|---|
| 1 | q: confidence that a region exists | is there a fracture at all | detection |
| 2 | mean probability inside the region | how sure the outline is | – |
| 3 | log of the region's area | size | Evans III-V regions are larger |
| 4 | vertical position of the centre | where on the femur | neck is high, subtrochanteric is low |
| 5 | horizontal position of the centre | inner or outer side | location |
| 6 | height (4 × the vertical spread) | how tall | displaced neck fractures are taller (Garden III-IV) |
| 7 | width (4 × the horizontal spread) | how wide | – |
| 8 | orientation (correlation of the two directions) | the slant of the fracture | fracture line direction |

**How it works.**
1. Treat the probability map as a weight on each pixel.
2. The **centre** is the weighted average position of the pixels. The **spreads** and the **orientation** are the weighted second moments: how far the pixels spread vertically, horizontally and diagonally. These are the classical **image moments** (Hu 1962), the same mathematics used to describe shapes since the 1960s.
3. The eight numbers go through one small layer: linear 8 → 64, then a GELU (a smooth version of "keep positives"). This gives e_g, 64 numbers, using about 600 weights.

**Why "differentiable" matters.** Because the measurements are smooth formulas of the map, training can change the outline to make the measurements more useful for the class. The grading error therefore also teaches the segmentation.

**Where it comes from.** Shape features of a lesion are standard in radiomics, but there they are computed **after** segmentation by separate software and fed to a separate classifier. Our measurements were **chosen from our own dataset analysis before any model** (section 1.4, point 4): height for Garden, area for Evans, centre for location.

**What is new.** Computing the shape measurements **inside the network**, from its own soft map, trained end to end with the segmentation, for hip-fracture classification. We found no fracture paper that does this.

**How to present it.** A small figure of one outline with the centre, height, width and slant drawn on it, plus the table of eight measurements with their formulas in the supplement.

### 10.3 Change 3: the classification head ("read all three together")

![Classification head](../figures/explainer/4_classification_head.png)

*Figure 4. The three inputs joined, one linear layer, six probabilities, and the decision rule.*

**What it is.** The layer that turns the features into six class probabilities. The backbone's head reads only the global context c (768 numbers). MaskGeo-Net's head reads **c, r and e_g together**: 768 + 768 + 64 = 1,600 numbers.

**How it works:**
1. Join the three vectors side by side.
2. During training only, randomly switch off 20% of the numbers (dropout 0.2). This prevents the head from relying on a few numbers.
3. One linear layer: 1,600 → 6 numbers, then softmax → six probabilities that add up to 1.
4. **Decision, the same for every model in the study:**
   - fracture probability = 1 − P(no fracture);
   - fracture if it is at or above the out-of-fold Youden threshold;
   - if fracture: the class is the most probable of the five fracture classes.

**Why keep the global context.** Some information is outside the fracture: bone quality, the patient's age signs, the other structures. The head can still use it. The ablation shows that the region and the geometry are only useful together with it (section 15).

**What is new.** The head itself is standard (one linear layer). What is new is **what it reads**. Keep it simple on purpose: a simple head makes the test "does the decision come from the region?" meaningful.

### 10.4 Change 4: teacher forcing ("learn to read outlines before you can draw them")

![Training: teacher forcing and end-to-end](../figures/explainer/5_training.png)

*Figure 5. Left: the chance of using the true outline falls from 1 to 0 over the first 30 epochs. Right: how gradients flow from both losses.*

**The problem it solves.** At the start of training the decoder draws nonsense outlines. If the head learns from nonsense regions and nonsense measurements, it learns to ignore them, and never uses them later.

**What it is.** During training, the region pooling and the geometry sometimes use the **true outline** (from the radiologists) instead of the predicted one:
- at epoch 0 the chance of using the true outline is 1 (always);
- it falls in a straight line to 0 at epoch 30;
- from epoch 30 to 60, the head always uses the predicted outline, exactly as at test time.

**At test time** the true outline is never used. The model only uses its own prediction.

**Where it comes from.** "Teacher forcing" is from sequence models (Williams and Zipser 1989): while learning to predict the next word, the model is given the true previous word. Lowering that chance over time is called **scheduled sampling** (Bengio et al. 2015). We apply the same idea to outlines instead of words.

**What is new.** Using scheduled teacher forcing to train a classifier on its own **segmentation output**. It is a training trick, not the main novelty; present it as part of the method in one paragraph.

### 10.5 Change 5: end-to-end training ("one loss teaches both tasks")

**What it is.** The whole network learns from **two losses at once**:
- **segmentation loss:** binary cross-entropy + Dice loss between the predicted map and the true outline (weight 1);
- **classification loss:** cross-entropy between the six probabilities and the true class (weight 1).

The total loss is their sum. **Gradients are not stopped** between the two parts: the classification error flows back through the region pooling and the geometry into the decoder and the encoder. So the outline is shaped not only to match the radiologist, but also to be useful for the class.

**The check we made.** On fold 0 we also tried stopping the gradient (the head reads the outline but cannot change it). It scored +.019 macro-F1, below our fixed bar of +.02, so we kept the simpler end-to-end version.

**Where it comes from.** Multi-task learning with a shared encoder (Caruana 1997) is standard. What is specific to us is that the classification gradient reaches the segmentation **through the measurements of the outline**.

### 10.6 How to present the five changes in the paper
1. **One main figure** (figure 1 of this report, cleaned up): the backbone in one colour, the additions in another.
2. **Method section in five short subsections**, one per change, each with one equation or one sentence.
3. **One small figure** for the geometry (figure 3).
4. **The ablation table** right after the main results (section 15), showing what each change adds.
5. **Say plainly what is not new** (masked pooling, shape features, multi-task learning) and what is (their combination inside one hip-fracture network, from its own map, end to end, with a test that the decision uses it).

---

## 11. The framework end to end, and what "explainable" means here

### 11.1 The framework (from x-ray to decision to evidence)
1. **Input:** a femur crop, resized to 512 × 768.
2. **Augmentation (training only):** horizontal flip; small affine changes (scale 0.9–1.1, rotation up to 10°, shift up to 5%); brightness, contrast and gamma; mild noise or blur. No vertical flip, because the hip has an up and a down.
3. **Network:** encoder → decoder → outline → region pooling + geometry + global context → head.
4. **Outputs:** the fracture map and its mask; six class probabilities; the fracture probability.
5. **Decision:** fracture if the fracture probability is at or above the out-of-fold threshold; then the most probable fracture class.
6. **Evaluation:** out of fold on 1,043 femurs (primary); the test set (confirmation); FracAtlas (external).
7. **Explainability:** the outline, plus the deletion, oracle and risk–coverage tests.

### 11.2 What "explainable" means, and its purpose
"Explainable" here means two concrete things:
1. **The model shows its evidence.** Every decision comes with the outline of the fracture it found. A radiologist can check that outline in a second: if it surrounds the fracture, the decision is grounded; if it surrounds something else, the radiologist knows not to trust it.
2. **We prove that the evidence is used.** Showing an outline is not enough; the class could come from elsewhere. The deletion test (section 7), the oracle test and the risk–coverage test (section 16) **measure** whether the class depends on the outline.

**The purpose** is clinical trust and safety: a model whose decisions follow from a visible region is easier to check, and its errors are easier to catch.

---

## 12. The statistical tests: purpose, how they were done, and whether to show them as a figure

### 12.1 Which test for which metric

| Metric | Test | How it works in one sentence |
|---|---|---|
| 6-class accuracy | **McNemar's test** | Counts femurs where only A is right and where only B is right; if one count is much larger, the difference is real |
| Fracture detection | McNemar's test | The same, for fracture / no fracture |
| Macro-F1 | **Randomisation test** (5,000 swaps) | Randomly swaps the two models' predictions per x-ray 5,000 times; if the real difference is larger than almost all swapped differences, it is real |
| AUC | **DeLong's test** | A standard formula for comparing two AUCs on the same cases |
| Dice | **Wilcoxon signed-rank test** (Pratt version) | Compares the two models' Dice femur by femur, by ranks |
| All metrics | **Cluster bootstrap** (2,000 resamples of x-rays) | Gives the 95% confidence interval of each metric and each difference |
| All comparisons | **Holm correction** across the ten baselines | Section 6 |

**Benefit:** each test fits its metric and uses the pairing, so it is as sensitive as possible without false wins.

**How it was done:** all in our code (`scripts/run_stats.py`), after training, from the saved per-femur predictions. No extra training. The random seeds of the bootstrap and the randomisation are fixed, so the numbers are reproducible.

### 12.2 Should we show it as a figure? Yes, one figure

![Paired differences against the ten baselines](../figures/explainer/9_forest_macro_f1.png)

*Figure 9. Each line is the difference in macro-F1 between MaskGeo-Net and one baseline, with its 95% interval, for each of the three seeds. Filled dot = significant after Holm correction. Right of zero = MaskGeo-Net better.*

This kind of chart is called a **forest plot**. It is the clearest way to show many paired comparisons at once:
- the three YOLO models and EfficientNet are far to the right in every seed (clear wins);
- the ConvNeXt classifier and the ResNet segmenters are right of zero but closer;
- SegFormer and the backbone sit on zero (level).

Recommend it as a figure in the paper (or in the supplement if space is short), with the full p-values in a supplementary table.

---

## 13. "Reported without claims": out of fold versus test, and which metrics rank the models

### 13.1 Are all our results on validation and not on test?
**No. We have results on both, but they play different roles:**

| Data | Femurs | Role | Why |
|---|---|---|---|
| **Out of fold** (cross-validation) | 1,043 | **Primary**: all significance claims | Five times larger than the test set; same outline style on both sides; every model judged on the same femurs |
| **Released test set** | 210 | **Confirmation**, and the comparison with the article's published numbers | Small: one femur = 0.5 accuracy points; 16 Garden I-II femurs; outlines drawn in a different style (section 8) |
| **FracAtlas** | 148 hips | **External evidence** | Only 23 fractured hips; only two classes |

"Reported without claims" means: **we show the numbers, but we do not claim "significantly better" from them**, because these sets are too small to separate models that differ by a few femurs. We still run the tests and report the p-values.

**Is it defensible?** Yes, and it is standard. The out-of-fold set is not a "validation set used for tuning": no model was stopped, tuned or selected on its own fold. Every out-of-fold prediction comes from a model that never saw that femur. Many medical AI papers without a large test set use cross-validation as the main result.

### 13.2 The honest test-set picture (you must know this)
Source: `results/analysis/P_full_tables/tables.md`, tables B1 and B2.

| Model | Test, one model: accuracy | Test, one model: macro-F1 | Test, five-fold ensemble: accuracy | Test, five-fold ensemble: macro-F1 |
|---|---|---|---|---|
| YOLOv8s-seg 1024 (article's method, retrained) | 84.6% | .791 | **88.1%** | **.845** |
| SegFormer-B2, seed 2026 | **86.8%** | **.797** | **88.1%** | .804 |
| MaskGeo-Net, three-seed ensemble | – | – | 87.6% | .806 |
| MaskGeo-Net, mean of 3 seeds | 86.6% | .789 | 85.9% | .784 |
| ConvNeXt U-Net (backbone) | 86.0% | .776 | 86.7% | .779 |
| The article's published model | 86.19% | not reported | – | – |

*Ranked by the ensemble macro-F1; bold = best value of each column.*

**What this means:**
1. **As one model** (the fair comparison with the article's single model), MaskGeo-Net has a higher AUC (.998 vs .985) and higher accuracy (86.6% vs 84.6%) than the article's method, with equal macro-F1 (.789 vs .791). On this small set, SegFormer-B2 is slightly higher still (86.8%, .797) and the backbone's AUC is .999.
2. **As a five-fold ensemble**, the article's method retrained by us scores **higher** on the test set than MaskGeo-Net: macro-F1 .845 versus .784 (differences of .04 to .07 across our seeds). **The difference is not significant** (raw p .07 to .31; 1.0 after Holm). Even against our three-seed ensemble the difference (−.039) has p .31.
3. **Why YOLO gains so much from ensembling:** single YOLO models vary a lot (84.6% ± 2.1 accuracy across folds), so averaging five of them helps a lot (+3.5 points). MaskGeo-Net's single models are already stable, so ensembling adds little.
4. **The paper must report this**, and explain it: on 210 femurs, the two methods cannot be separated; out of fold, on five times more femurs, MaskGeo-Net is better in every seed (macro-F1 +.08 to +.09, p = .002 after Holm).

### 13.3 Which metrics should rank the models, and on which data
- **Rank on out of fold**, for both tasks:
  - **classification by macro-F1** (primary), with 6-class accuracy beside it;
  - **segmentation by Dice (all fractures)**.
- **On the test set**, compare with the article using **the article's own three metrics**: AUC, 6-class accuracy and Dice (detected). This is the only way to compare with numbers it published.
- **Do not rank on the test set alone.** It is too small, and its outlines are drawn differently.

---

## 14. The seed ensemble

**What it is.** The three trainings of MaskGeo-Net (seeds 2026, 3026 and 4026) are combined: for each femur, their fracture probabilities and class probabilities are averaged, and one decision is made.

**Is it our model?** Yes. It is only MaskGeo-Net, three times. No other network is mixed in.

**Was it done in training or in code?** **In code, after training.** `scripts/seed_ensemble.py` reads each training's saved predictions, averages them per femur, fits the threshold again on the averaged out-of-fold scores (the same rule as every model), and writes a new results folder. No GPU and no new training.
- Out of fold: each training's five fold models give one prediction per femur, so the ensemble averages 3 predictions per femur.
- On the test set: each training's five-fold ensemble is averaged, so 15 models in total.
- The outline (and so Dice) comes from the first training.

**Results:** out of fold 89.0% accuracy and .834 macro-F1; test 87.6% (184 of 210 femurs) and .806.

**How to report and defend it:**
- As a **secondary line**, clearly labelled "three-seed ensemble".
- **Not** for significance claims against single baselines, because three models against one is not a fair fight, and we say so.
- Its use: it shows the **ceiling** of the method if a user is willing to run three models, and it shows the result is not one lucky seed.

---

## 15. The ablation, now with segmentation metrics, and the "extensions that did not help"

### 15.1 What an ablation is
An ablation removes or adds one part at a time to see what each part contributes. Ours starts from a plain classifier and adds parts one by one. All rows are out of fold, seed 2026, same folds, same recipe.

### 15.2 The full ablation table (classification and segmentation)
Source: `results/analysis/P_full_tables/tables.md`, table E.

| Model | AUC | Sensitivity | Specificity | 6-class accuracy | Macro-F1 | Kappa | Balanced accuracy | Garden I-II recall | Dice (all fractures) | Dice (detected) | IoU (all fractures) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1. ConvNeXt-Tiny classifier (no segmentation) | 0.990 | 0.966 | 0.978 | 86.4% | 0.784 | 0.820 | 0.763 | 0.474 | – | – | – |
| 2. + decoder and mask loss = ConvNeXt U-Net (backbone) | 0.995 | 0.972 | **0.992** | 88.4% | 0.825 | 0.847 | 0.804 | 0.544 | 0.777 | **0.799** | 0.658 |
| 3. + region pooling only | **0.996** | 0.978 | 0.986 | 88.3% | 0.820 | 0.846 | 0.801 | 0.544 | 0.772 | 0.790 | 0.652 |
| 4. + region geometry only (no region pooling) | 0.993 | 0.978 | 0.981 | 87.4% | 0.811 | 0.835 | 0.806 | 0.632 | **0.779** | 0.796 | **0.660** |
| 5. + region pooling + region geometry = MaskGeo-Net (proposed, seed 2026) | **0.996** | 0.981 | 0.972 | **88.9%** | **0.838** | **0.854** | **0.825** | **0.684** | 0.777 | 0.792 | 0.657 |
| 6. + location-then-grade hierarchy (extension) | 0.994 | 0.979 | 0.986 | 87.8% | 0.823 | 0.840 | 0.813 | 0.649 | 0.770 | 0.786 | 0.651 |
| 7. + shared grade trunk (extension) | 0.994 | **0.982** | 0.986 | 88.0% | 0.820 | 0.842 | 0.805 | 0.614 | 0.769 | 0.783 | 0.651 |
| 8. + logit adjustment = full first design (extension) | **0.996** | 0.972 | 0.983 | 87.0% | 0.806 | 0.829 | 0.802 | 0.614 | 0.774 | 0.796 | 0.655 |

### 15.3 What it shows
1. **Row 1 → 2: segmentation helps classification.** Adding the decoder and the outline loss raises macro-F1 by +.042 (significant). The model learns better features when it must also draw the fracture.
2. **Row 3: region pooling alone does not help** (.820).
3. **Row 4: geometry alone does not help** (.811). The oracle test (section 16) shows why: in this model the head **ignores** the measurements. Giving it the true outline changes **zero** decisions.
4. **Row 5: the two together help** (.838), and Garden I-II recall rises to .68 (39 of 57 found, versus 31 for the backbone). The region features tell the head where to look; the measurements tell it how big and how tall; neither is enough alone.
5. **Dice stays level along the whole chain** (.769 to .779). This is expected and is itself a finding: the new parts change **how the class is decided**, not how well the outline is drawn, and they **do not harm the segmentation**.

### 15.4 Why the earlier summary showed only two metrics, and is the full version defensible?
Report 24 showed only macro-F1 and accuracy to keep the table short, because the changes target classification. **For the paper, the full table above is better**: a reviewer will ask "did adding classification parts hurt the segmentation?", and the Dice columns answer "no". Use the full version (it can be trimmed to AUC, accuracy, macro-F1, Garden I-II recall and Dice).

### 15.5 What the "extension" rows mean
Our **first** design (called the full first design) had three more parts. Each was tested on top of MaskGeo-Net, and each made it slightly worse:
- **Location-then-grade hierarchy (row 6):** instead of choosing among six classes at once, the network decides in steps: fracture or not, then neck / pertrochanteric / subtrochanteric, then the grade within that location. The probabilities are multiplied along the path. It mirrors how a radiologist reasons, but splitting the decision made each step learn from fewer examples.
- **Shared grade trunk (row 7):** one shared small network that judges "mild or severe" for both neck and pertrochanteric fractures, on the idea that displacement looks alike in both. It did not: the two grading systems measure different things.
- **Logit adjustment (row 8):** a known trick for rare classes (Menon et al. 2021): during training, each class's score is shifted by the log of how common it is, so rare classes are pushed up. Here it made the common classes worse more than it helped the rare ones.

**Why report them:** it shows the final design was not picked from untested ideas, and it saves other researchers from repeating them. Reviewers see negative results as honesty. In the paper they go under "Extensions examined", in two or three sentences, with this table.

---

## 16. The explainability results, explained

You said you did not understand the explainability results. Here they are again, one test at a time, each with its question, its method and its answer.

### 16.1 Region deletion: "does the decision depend on the fracture region?"
Section 7. **Answer: yes, strongly.** 71–76% of correct decisions fail when the region is blurred, versus about 1% when an equal region elsewhere is blurred. That is 22–27 points more than the backbone.

### 16.2 Oracle outline: "does the head really read the outline?"
- **Method:** give the head the **true** outline (from the radiologists) instead of the predicted one, and see whether decisions change. "Oracle" means "an answer we could not have in practice, used only to test".
- **Logic:** if the head reads the outline, a better outline should give better decisions. If it ignores the outline, nothing changes.
- **Result** (source: `results/analysis/P_interp_oracle_risk/interpretability.md`):

| Model | Correct decisions, out of fold: own outline → true outline | p |
|---|---|---|
| MaskGeo-Net, seed 2026 | 927 → 937 | .087 |
| MaskGeo-Net, seed 3026 | 915 → 933 | < .001 |
| MaskGeo-Net, seed 4026 | 923 → 929 | .26 |
| Geometry only, no region pooling (ablation row 4) | 912 → 912 | 1.0 (**zero** decisions change) |

- **What it says:** MaskGeo-Net's head **uses** the outline: better outlines give better decisions in every seed. The model with geometry alone **ignores** it. This explains why region pooling and geometry are only useful together.

### 16.3 Risk–coverage: "is the model's confidence useful?"
- **Method:** sort all decisions by the model's confidence. Look at the 10% least confident. What share of all the errors is among them?
- **Logic:** if confidence is meaningful, the uncertain cases should hold many of the errors. Clinically, those cases could go to a second reader.
- **Result:** the 10% least confident hold **39–43% of all errors** (38.8%, 42.2%, 42.5% for the three seeds), versus 35.5–36.1% for the backbone. Setting those 10% aside lowers the error rate from about 11–12% to about 7.5%.

### 16.4 Calibration: "does 90% sure mean right 90% of the time?"
- **Method:** the expected calibration error (ECE) compares the stated confidence with the actual accuracy.
- **Result:** like the other networks trained with our recipe, MaskGeo-Net is over-confident (ECE .097). A single correction factor (temperature scaling, temperature 2.64, fitted out of fold) brings it to .045. It changes no decision.

### 16.5 How to say it in one paragraph
*"The class follows the segmented fracture. Blurring the predicted region removed 71–76% of correct fracture decisions, against about 1% for a matched control region and 49% for the backbone (paired difference +21.5 and +27.0 points, p < .001). Given the reference outline, the head made more correct decisions in all three seeds, whereas a head with geometry but no region pooling changed no decision. The 10% least confident decisions contained 39–43% of all errors."*

---

## 17. FracAtlas: why the ResNet-34 U-Net looks good on some metrics, and the Dice

### 17.1 Why the ResNet-34 networks have high accuracy and specificity
- In our FracAtlas set, **125 of 148 hips are healthy (84%)**. A model that calls **fewer** hips fractured will be right on most healthy hips, so its **accuracy and specificity are high** almost automatically.
- The ResNet-34 U-Net does exactly that: specificity .952 and accuracy .932, **but it misses 4 of the 23 fractures** (sensitivity .826). DeepLabV3+ misses 5 (.783). Clinically, a missed hip fracture is the worse error.
- On the measures that do not depend on the threshold, it is **not** better: AUC .964 (MaskGeo-Net .967–.976), 21 of 23 at specificity .90 (MaskGeo-Net 22 of 23).
- It also has the **lowest Dice** of all segmenters (.441).
- **In short:** its threshold happens to sit on the cautious side for FracAtlas. That is a different trade-off, not a better model. This is why we look at AUC and sensitivity at a fixed specificity, not accuracy alone, on an imbalanced set.

### 17.2 Is Dice reported on FracAtlas?
**Yes** (last column of the table in section 2.6). It is about **.5 for every model** (.44 to .52); MaskGeo-Net averages .507, near the top.

**Why so low for everyone:** FracAtlas outlines are drawn in a different style from HUSJA-UA outlines (a different team, a different protocol, a different idea of how much of the fracture to include). A model trained on one style cannot match another style well, however good it is. It is the same effect as in section 8, but stronger. So FracAtlas Dice is reported, but the paper says it measures **style agreement** as much as quality.

---

## 18. Against our other models: all tables

All from `results/analysis/P_full_tables/tables.md`. Decisions at each model's own out-of-fold threshold. Classifiers draw no outline, so they have no Dice.

*Reading aid (added 9 December): rows are ranked from best to worst and the best value of each column is in **bold**. Model tables are ranked by macro-F1; the FracAtlas table by AUC; the error table by the number of errors; the ablation keeps its build-up order.*

### 18.1 Out of fold (1,043 femurs): the main table

| Rank | Model | AUC | Sensitivity | Specificity | 6-class accuracy | Macro-F1 | Kappa | Balanced accuracy | Garden I-II recall | Dice (all fractures) | Dice (detected) | IoU (all fractures) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | MaskGeo-Net, seed 2026 | 0.996 | 0.981 | 0.972 | 88.9% | **0.838** | 0.854 | **0.825** | **0.684** | 0.777 | 0.792 | 0.657 |
| 2 | MaskGeo-Net, three-seed ensemble (secondary) | **0.997** | 0.976 | 0.983 | **89.0%** | 0.834 | **0.855** | 0.817 | 0.614 | 0.775 | 0.794 | – |
| 3 | MaskGeo-Net, mean ± SD of 3 seeds | 0.996 ± 0.000 | 0.977 ± 0.010 | 0.978 ± 0.012 | 88.4% ± 0.6 | 0.829 ± 0.008 | 0.847 ± 0.007 | 0.815 ± 0.011 | 0.637 ± 0.054 | 0.773 ± 0.005 | 0.791 ± 0.005 | 0.653 ± 0.004 |
| 4 | MaskGeo-Net, seed 4026 | 0.996 | 0.966 | **0.992** | 88.5% | 0.827 | 0.848 | 0.803 | 0.579 | 0.768 | 0.795 | 0.649 |
| 5 | ConvNeXt U-Net (backbone) | 0.995 | 0.972 | **0.992** | 88.4% | 0.825 | 0.847 | 0.804 | 0.544 | 0.777 | 0.799 | 0.658 |
| 6 | ConvNeXt U-Net, second training | 0.994 | 0.971 | 0.989 | 88.3% | 0.825 | 0.846 | 0.811 | 0.614 | **0.778** | **0.802** | **0.660** |
| 7 | MaskGeo-Net, seed 3026 | 0.996 | **0.985** | 0.970 | 87.7% | 0.821 | 0.839 | 0.817 | 0.649 | 0.774 | 0.785 | 0.653 |
| 8 | SegFormer-B2, seed 2026 | 0.994 | 0.976 | 0.970 | 87.9% | 0.817 | 0.841 | 0.810 | 0.579 | 0.766 | 0.784 | 0.644 |
| 9 | SegFormer-B2, seed 3026 | 0.993 | 0.968 | 0.981 | 86.8% | 0.802 | 0.826 | 0.797 | 0.526 | 0.766 | 0.792 | 0.646 |
| 10 | DenseNet-121 classifier | 0.992 | 0.962 | 0.983 | 86.8% | 0.802 | 0.825 | 0.787 | 0.579 | – | – | – |
| 11 | ResNet-34 U-Net | 0.990 | 0.969 | 0.970 | 86.3% | 0.800 | 0.820 | 0.802 | 0.614 | 0.748 | 0.772 | 0.626 |
| 12 | ResNet-34 DeepLabV3+ | 0.990 | 0.959 | 0.964 | 86.2% | 0.800 | 0.818 | 0.798 | 0.596 | 0.749 | 0.781 | 0.629 |
| 13 | ConvNeXt-Tiny classifier | 0.990 | 0.966 | 0.978 | 86.4% | 0.784 | 0.820 | 0.763 | 0.474 | – | – | – |
| 14 | EfficientNet-B4 classifier | 0.990 | 0.954 | 0.975 | 84.8% | 0.755 | 0.798 | 0.740 | 0.386 | – | – | – |
| 15 | YOLOv8s-seg 640 px | 0.975 | 0.935 | 0.970 | 82.6% | 0.751 | 0.772 | 0.765 | 0.544 | 0.746 | 0.798 | 0.630 |
| 16 | YOLOv8s-seg 1024 px (the article's method, retrained) | 0.975 | 0.925 | 0.970 | 83.2% | 0.744 | 0.779 | 0.738 | 0.509 | 0.740 | 0.800 | 0.625 |
| 17 | YOLO11s-seg 1024 px | 0.974 | 0.928 | 0.956 | 82.2% | 0.719 | 0.765 | 0.717 | 0.386 | 0.743 | 0.800 | 0.628 |

**Note on "Dice (detected)":** YOLO's Dice (detected) is high (.800) because YOLO **misses more fractures** (sensitivity .925), and the missed, harder ones are left out of that average. Dice (all fractures), which counts misses as 0, shows the true picture (.740). This is why Dice (all fractures) is our main segmentation metric.

### 18.2 Test set, one model and five-fold ensemble
See section 13.2 for the summary and the full tables B1 and B2 in `results/analysis/P_full_tables/tables.md`. Key lines:

| Model | One model: AUC | One model: accuracy | One model: macro-F1 | One model: Dice (detected) | Ensemble: accuracy | Ensemble: macro-F1 |
|---|---|---|---|---|---|---|
| SegFormer-B2, seed 2026 | .997 | **86.8%** | **.797** | .735 | **88.1%** | .804 |
| YOLOv8s-seg 1024 (article's method, retrained) | .985 | 84.6% | .791 | .741 | **88.1%** | **.845** |
| MaskGeo-Net, mean of 3 seeds | .998 | 86.6% | .789 | .745 | 85.9% | .784 |
| ConvNeXt U-Net (backbone) | **.999** | 86.0% | .776 | .746 | 86.7% | .779 |
| DenseNet-121 classifier | .997 | 84.8% | .749 | – | 85.7% | .760 |
| MaskGeo-Net, three-seed ensemble | – | – | – | – | 87.6% | .806 |
| The article's published model (one selected run) | .981 | 86.19% | not reported | **.77** | – | – |

*Ranked by the one-model macro-F1; bold = best value of each column. The article's Dice is from one selected run and its counting of missed fractures is not stated.*

### 18.3 Per class, out of fold (recall / F1)

| Rank | Model | No fracture recall / F1 | Neck Garden I-II recall / F1 | Neck Garden III-IV recall / F1 | Pertroch. Evans I-II recall / F1 | Pertroch. Evans III-V recall / F1 | Subtrochanteric recall / F1 |
|---|---|---|---|---|---|---|---|
| 1 | MaskGeo-Net, seed 2026 | **0.97 / 0.97** | **0.68 / 0.70** | 0.91 / 0.91 | **0.81 / 0.79** | 0.85 / 0.85 | 0.72 / 0.81 |
| 2 | MaskGeo-Net, seed 4026 | **0.99 / 0.97** | 0.58 / 0.69 | 0.90 / 0.90 | 0.80 / 0.76 | **0.85 / 0.86** | 0.69 / 0.78 |
| 3 | ConvNeXt U-Net (backbone) | **0.99 / 0.97** | 0.54 / 0.62 | 0.91 / 0.91 | 0.79 / 0.75 | **0.84 / 0.86** | **0.75 / 0.84** |
| 4 | ConvNeXt U-Net, second training | **0.99 / 0.97** | 0.61 / 0.67 | **0.92 / 0.92** | 0.77 / 0.74 | 0.82 / 0.85 | 0.75 / 0.81 |
| 5 | MaskGeo-Net, seed 3026 | **0.97 / 0.97** | 0.65 / 0.66 | 0.90 / 0.90 | 0.76 / 0.74 | 0.84 / 0.84 | 0.78 / 0.81 |
| 6 | SegFormer-B2, seed 2026 | 0.97 / 0.96 | 0.58 / 0.62 | 0.91 / 0.91 | 0.77 / 0.75 | 0.86 / 0.85 | 0.78 / 0.80 |
| 7 | SegFormer-B2, seed 3026 | 0.98 / 0.96 | 0.53 / 0.56 | 0.87 / 0.89 | 0.75 / 0.74 | 0.84 / 0.85 | 0.81 / 0.82 |
| 8 | DenseNet-121 classifier | 0.98 / 0.96 | 0.58 / 0.64 | 0.89 / 0.89 | 0.76 / 0.74 | 0.81 / 0.83 | 0.69 / 0.75 |
| 9 | ResNet-34 U-Net | 0.97 / 0.96 | 0.61 / 0.60 | 0.87 / 0.89 | 0.78 / 0.75 | 0.79 / 0.83 | 0.78 / 0.78 |
| 10 | ResNet-34 DeepLabV3+ | 0.96 / 0.94 | 0.60 / 0.62 | 0.89 / 0.90 | 0.77 / 0.74 | 0.79 / 0.82 | 0.78 / 0.77 |
| 11 | ConvNeXt-Tiny classifier | 0.98 / 0.96 | 0.47 / 0.57 | 0.92 / 0.89 | 0.76 / 0.74 | 0.80 / 0.83 | 0.64 / 0.71 |
| 12 | EfficientNet-B4 classifier | 0.98 / 0.95 | 0.39 / 0.47 | 0.91 / 0.88 | 0.71 / 0.72 | 0.79 / 0.81 | 0.67 / 0.70 |
| 13 | YOLOv8s-seg 640 px | 0.97 / 0.93 | 0.54 / 0.52 | 0.81 / 0.86 | 0.72 / 0.70 | 0.73 / 0.80 | 0.81 / 0.71 |
| 14 | YOLOv8s-seg 1024 px (the article's method, retrained) | 0.97 / 0.92 | 0.51 / 0.49 | 0.83 / 0.88 | 0.72 / 0.72 | 0.79 / 0.82 | 0.61 / 0.64 |
| 15 | YOLO11s-seg 1024 px | 0.96 / 0.91 | 0.39 / 0.42 | 0.86 / 0.88 | 0.75 / 0.72 | 0.74 / 0.79 | 0.61 / 0.59 |

(Ranked by macro-F1; bold = the best F1 of each class.)

**Reading:** the gains are in the **hard grading classes**, Garden I-II and Evans I-II, exactly where the region geometry was meant to help.

### 18.4 Error types

| Rank | Model | Errors, out of fold | Detection | Location | Grade | Errors, test ensemble | Detection | Location | Grade |
|---|---|---|---|---|---|---|---|---|---|
| 1 | MaskGeo-Net, seed 2026 | **116** | 23 | **33** | 60 | 30 | 7 | 6 | 17 |
| 2 | MaskGeo-Net, seed 4026 | 120 | 26 | 37 | **57** | 27 | 5 | 4 | 18 |
| 3 | ConvNeXt U-Net (backbone) | 121 | 22 | 34 | 65 | 28 | **1** | 7 | 20 |
| 4 | ConvNeXt U-Net, second training | 122 | 24 | 38 | 60 | 31 | 4 | 7 | 20 |
| 5 | SegFormer-B2, seed 2026 | 126 | 27 | 34 | 65 | **25** | 2 | 7 | 16 |
| 6 | MaskGeo-Net, seed 3026 | 128 | **21** | 39 | 68 | 32 | 6 | 6 | 20 |
| 7 | DenseNet-121 classifier | 138 | 32 | 39 | 67 | 30 | 4 | 9 | 17 |
| 8 | SegFormer-B2, seed 3026 | 138 | 29 | 39 | 70 | 27 | 8 | 5 | **14** |
| 9 | ConvNeXt-Tiny classifier | 142 | 31 | 43 | 68 | 32 | 3 | 9 | 20 |
| 10 | ResNet-34 U-Net | 143 | 32 | 38 | 73 | 28 | 5 | 5 | 18 |
| 11 | ResNet-34 DeepLabV3+ | 144 | 41 | 36 | 67 | 29 | 10 | 5 | **14** |
| 12 | EfficientNet-B4 classifier | 159 | 40 | 44 | 75 | 40 | 12 | 8 | 20 |
| 13 | YOLOv8s-seg 1024 px (the article's method, retrained) | 175 | 62 | 37 | 76 | **25** | 6 | **2** | 17 |
| 14 | YOLOv8s-seg 640 px | 181 | 55 | 44 | 82 | 34 | 8 | 5 | 21 |
| 15 | YOLO11s-seg 1024 px | 186 | 65 | 45 | 76 | 31 | 6 | 4 | 21 |

**Reading:** the article's method makes almost three times as many **detection** errors as MaskGeo-Net (62 versus 23). MaskGeo-Net also makes fewer **grade** errors than its backbone (57–68 across the three seeds, 60 for seed 2026, versus 65). On the test set, the article's model made 29 errors (8 / 6 / 15).

---

## 19. Visualisation: each figure, how it is made, Grad-CAM, and article-style comparisons

### 19.1 The figures planned for the paper

| # | Figure | Shows | Made how | Defensible? |
|---|---|---|---|---|
| 1 | Architecture | The network, backbone and additions in two colours | Drawn (figure 1 of this report, to be polished) | Required in every method paper |
| 2 | Region geometry | The eight measurements on one real predicted outline | From one saved prediction; a short Kaggle run | Yes: makes the idea concrete |
| 3 | Example overlays | X-ray, true outline (green), predicted outline (orange), decided class; correct cases of each class and typical errors | Kaggle figures run | Yes: this is what the article shows, and reviewers expect it |
| 4 | Grad-CAM beside the outline | Where the network's features respond, next to its outline | Kaggle figures run | Yes, as a familiar picture; the deletion test is the proof (section 19.2) |
| 5 | Main results with intervals | Macro-F1 and accuracy, all models, 95% intervals | From saved results (done) | Yes |
| 6 | Forest plot of paired differences | Figure 9 of this report | Done | Yes |
| 7 | Deletion test | One example (original, region blurred, control blurred) and the bars | Example from the Kaggle figures run; bars done | Yes: the key evidence |
| 8 | Confusion matrices | MaskGeo-Net versus the article's method, six classes | From saved predictions | Yes: the article shows them too |
| 9 | ROC curves | Fracture / no fracture, all models | From saved predictions | Yes: the article shows them too |
| 10 | Outline-size shift | Figure 8 of this report | Done | Yes: explains the Dice gap honestly |

**Which are in code and which are separate:** the numbers in every chart come from the saved results of the runs (in the repository), and the charts are drawn by scripts. Figures that show real x-rays, predicted outlines or Grad-CAM need the trained weights and a GPU, so they will be made in **one short Kaggle "figures" run** (no training, about 20–30 minutes). The weights are already on your PC in `FracAtlas_kaggle_geometry/weights/A3_geometry/`.

### 19.2 Grad-CAM: yes, add it, but as a picture, not as the proof
- **What it is:** Grad-CAM (Selvaraju et al. 2017) colours the image by how much each area pushed the network towards its decision. It is the most familiar explanation picture in medical AI papers.
- **Does it add value? Yes, visually.** Readers and reviewers recognise it, and it is easy to see when it lands on the fracture.
- **But it is not proof on its own.** Heat maps can look right even when the model relies on something else (Adebayo et al. 2018). That is why our main evidence is the deletion test.
- **The best way to use it:** show Grad-CAM **for the backbone and for MaskGeo-Net side by side**, on the same x-rays, next to the outline. We can also add one number: the **share of the Grad-CAM heat that falls inside the predicted region**, for both models, over all fractured femurs. If MaskGeo-Net's heat sits more inside the region, the picture and the deletion test agree.

### 19.3 Article-style comparisons
The base article shows example images with outlines, confusion matrices and ROC curves. **We will show all three**, with our model and the article's method retrained by us side by side. This lets a reader compare directly with the article's figures, and it shows that we evaluated the article's method with the same care as ours.

---

## 20. "The gain over the strongest networks is not significant": does it weaken us, can we leave it out?

### 20.1 Does it make the idea weak?
**It makes the accuracy claim modest, not the paper weak.** The paper's value does not rest on "we beat everything". It rests on four results that are all true and all measured:
1. a large, significant win over **the article's method** and the other published family (YOLO), in every seed;
2. **equal** accuracy to the strongest modern networks, at the same size and cost;
3. a decision that **demonstrably comes from the segmented fracture** (22–27 points more than the backbone);
4. better behaviour on **the hardest class** and on **another hospital's threshold**.

Being level with a strong modern network while adding verified explainability is a normal and publishable result in Q2–Q4 journals.

### 20.2 What if we do not report it, or remove those baselines?
**Please do not.** Here is why:
1. **It would be selective reporting.** Leaving out a comparison because it is not significant is a recognised questionable research practice ("selective reporting" or "cherry-picking"). Reporting guidelines such as CLAIM ask for complete and transparent reporting of the models compared and their results.
2. **Reviewers will ask for exactly these baselines.** A reviewer will always ask "what about a plain U-Net with the same encoder?" If it is missing, they will ask for it; if it is there and level, the paper has already answered the question.
3. **The backbone cannot be removed.** It is the ablation that shows what our changes add. Without it, nothing shows that the changes matter.
4. **The numbers are in the repository**, which is public. Anyone could find the missing rows.
5. **Honesty is a strength in review.** A paper that says "level with the strongest networks, better on X and Y, and here is the proof that the decision is grounded" is more convincing than one claiming large gains that a reader doubts.

**How to write it:** *"MaskGeo-Net was numerically best on macro-F1 among all eleven models and significantly better than five of the ten baselines, including the base article's method in all three seeds. Against SegFormer-B2 and its own backbone, differences were not significant; its contribution over these networks lies in a decision grounded in the segmented fracture region (section x) and in better transfer of its decision threshold to an external hospital."*

---

## 21. Training setup: epochs, batch, optimiser, and why these values

### 21.1 One recipe for all non-YOLO models

| Setting | Value | Why |
|---|---|---|
| Input size | 512 × 768 pixels (half the released size) | Fits two GPUs with a batch of 16; keeps the femur's shape |
| Optimiser | AdamW | The standard optimiser for ConvNeXt and transformers |
| Learning rate | 0.0002 | A common value for fine-tuning pretrained encoders with AdamW |
| Weight decay | 0.05 | ConvNeXt's own recommended value |
| Schedule | 2 warm-up epochs, then cosine decay to 0 | Warm-up avoids damaging the pretrained weights at the start; cosine is the standard decay |
| Epochs | 60 | Long enough for the training loss of every model to level off (about 834 training femurs per fold) |
| Weights kept | Final epoch (no early stopping) | Without a validation set, choosing the "best epoch" on the predicted fold would leak information |
| Batch size | 16 | The largest that fits for every model |
| Precision | Mixed (16-bit) | Faster on Kaggle's GPUs with no loss of accuracy |
| Losses | Outline: binary cross-entropy + Dice (weight 1). Class: cross-entropy (weight 1) | Standard for segmentation and for classification |
| Augmentation | Horizontal flip; scale 0.9–1.1, rotation ±10°, shift ±5%; brightness, contrast, gamma; mild noise or blur | Mild changes that keep anatomy realistic; no vertical flip |
| Pretrained weights | ImageNet (each encoder's standard version) | Transfer learning, as in the article |
| Seeds | Base seed + fold number (2026, 3026, 4026) | Reproducible |
| Hardware | Kaggle, two T4 GPUs; about 2.5 hours per five-fold run | Background "Save Version" runs |

MaskGeo-Net adds only its new head inputs and teacher forcing over epochs 0–30 (its head, like the baselines' heads, uses dropout). **Every other setting is identical** to the baselines.

### 21.2 YOLO models
They were trained as close to the article as its description allows: the same model (YOLOv8 small) and image size (1,024, plus 640), Ultralytics version 8.4.219, 100 epochs, batch 8, and the Ultralytics default settings, because the article does not report its own hyper-parameters. This is the fairest way to compare with the article: its method under its own framework, not forced into our recipe. Our retrained version reproduced the article's mean test accuracy (84.6% versus 84.4%).

### 21.3 Were all experiments the same?
**Yes, by design.**
- Same folds, same 1,043 femurs, same test set.
- Same recipe for every non-YOLO model, with no per-model tuning. No model, including ours, got extra tuning.
- Same decision rule (out-of-fold Youden threshold) for every model.
- Same metrics and statistics, computed by the same code.

### 21.4 Why these hyper-parameters, and how to defend them
- **We did not tune them for our model.** They are standard published values for ConvNeXt fine-tuning, chosen once at the start and used for every network. This prevents the criticism "you tuned your model more than the baselines".
- **The only choices made on data** were MaskGeo-Net's design choices (pooling at 1/32, end-to-end versus stopped gradient). They were made on fold 0 during development, with a pre-set bar of +.02 macro-F1, and the final evaluation uses all five folds and three seeds.

### 21.5 How to report it in the paper
One table in the Methods (or the supplement) like 21.1, plus one sentence: *"All non-YOLO models shared one training recipe without per-model tuning; YOLO models were trained under the base article's protocol."* Include the code and the fold file in the public repository.

---

## 22. The whole project in one story

1. **The problem.** Hip fractures in older people are common and the type decides the operation. The base article (González et al. 2025) released the HUSJA-UA dataset and a YOLOv8 model that outlines the fracture and gives one of six classes. Its weak point is the grade, especially undisplaced neck fractures.
2. **What we found in the data** (before any model): the validation set was missing; patient numbers were missing; the test outlines were drawn smaller; and the outline's shape (height, area, position) already predicts the grade.
3. **The plan.** Rebuild a solid evaluation (five-fold cross-validation, ten baselines including the article's method retrained), then design a model that grades from its own outline.
4. **Many ideas tried, honestly.** Over two weeks we built and tested several candidate methods (reports 09 to 19). Several did not beat the backbone and were reported as such. This history is why the final evaluation rule is strict.
5. **The final model, MaskGeo-Net.** A ConvNeXt U-Net whose classifier also reads the features inside its predicted fracture region and eight measurements of that region, trained end to end with teacher forcing.
6. **The results.**
   - Out of fold: macro-F1 .829 ± .008, accuracy 88.4%, AUC .996, Dice .773.
   - Significantly better than 5 of 10 baselines on macro-F1 and 7 of 10 on accuracy, including the article's method in every seed; level with SegFormer-B2 and the backbone.
   - The decision depends on the fracture region (deletion test).
   - Better threshold transfer to FracAtlas than its backbone and the article's method.
   - On the small test set: level overall; higher AUC and single-model accuracy than the article's published model; the retrained YOLO ensemble scores higher on test macro-F1, not significantly.
7. **The paper.** A method paper with an honest, thorough evaluation, for a Q2–Q4 journal.

---

## 23. The complete checklist: done and remaining

### 23.1 Done
- [x] Deep reading of the base article; dataset analysis (report 01)
- [x] Literature search: nobody else has published on HUSJA-UA
- [x] Splits: five folds grouped by x-ray, stratified, fingerprinted
- [x] Ten baselines trained, including the article's method retrained (accuracy reproduced)
- [x] Candidate methods built and tested; failures reported (reports 09–19)
- [x] Full review and choice of the paper's plan (report 20); article blueprint (report 21)
- [x] Evaluation rule fixed before the final runs (report 22)
- [x] Final runs: three seeds, the geometry-only ablation, a second SegFormer seed, FracAtlas (report 23)
- [x] Statistics, explainability tests, FracAtlas table (report 23)
- [x] Briefing and defence guide (report 24)
- [x] Name and title chosen: MaskGeo-Net (9 December)
- [x] All comparison tables with every metric (`results/analysis/P_full_tables/`)
- [x] Explanatory diagrams and the forest plot (`figures/explainer/`)
- [x] This explanation (report 25)

### 23.2 Remaining until the manuscript is complete

| # | Task | Needs | Time estimate |
|---|---|---|---|
| 1 | Choose the target journal and read its author guide (length, figures, reference style, AI policy) | Your decision; I prepare a short list | 0.5 day |
| 2 | **Kaggle figures run:** example overlays, Grad-CAM for MaskGeo-Net and the backbone, the deletion example, the geometry example on a real outline | Upload the weights folder as a Kaggle dataset; one background run (no training) | 1 day |
| 3 | Confusion matrices and ROC curves from saved predictions | Code only | 0.5 day |
| 4 | Geometry-consistency check (does the chosen class follow the outline's height and area?) | Code only, from saved files | 0.5 day |
| 5 | Polish all figures to journal style | Code | 1 day |
| 6 | Write the manuscript: introduction, related work, methods, results, discussion, limitations, conclusion | Your writing with my drafts and checks | 3–4 days |
| 7 | Supplement: full tables, training settings, fold details, extensions examined | Code + writing | 1 day |
| 8 | CLAIM checklist filled in | Writing | 0.5 day |
| 9 | Supervisor review and corrections | Your supervisor | – |
| 10 | Similarity check (iThenticate through your university), final proofreading, cover letter, submission | You | 1 day |

**About 8–10 working days** to a submittable manuscript, plus your supervisor's review time.

---

## 24. Plagiarism and AI-writing detectors

Your plan to use a "standard strategy" here is right in spirit. Here is the honest and safe way to do it:

1. **Write in your own words.** Use my drafts as notes and structure, then rewrite each paragraph yourself. Your own voice and your own judgement are what the journal is buying.
2. **Cite every source properly**, including when you paraphrase. Paraphrasing without a citation is still plagiarism.
3. **Run a similarity check** (iThenticate, usually free through your university library) before submission. Fix any long overlaps, especially in the Methods, where sentences about standard methods often look alike.
4. **Disclose AI assistance as the journal requires.** Most publishers (Springer Nature, Elsevier, IEEE, Wiley, MDPI) now allow AI tools for language and drafting help, but require a statement in the Methods or Acknowledgements, and do not allow an AI to be listed as an author. Not disclosing is the real risk, not the use itself.
5. **Do not try to "beat" AI detectors.** I will not help disguise text to evade them. Those tools are unreliable, and "humanising" tools can introduce errors. The safe path is points 1–4: real authorship, proper citation and an honest disclosure statement. Then a detector score does not matter, because the journal already knows what tools you used and why.

---

## 25. The next plan

**In order:**
1. **You:** read this report and tell me anything still unclear.
2. **You:** choose 2–3 target journals (I can prepare a short list with scope, impact level, open-access fee and AI policy).
3. **Me:** build the Kaggle figures notebook (overlays, Grad-CAM for both models with the "heat inside the region" number, the deletion example, the geometry example). **You:** upload the weights folder from your PC as a Kaggle dataset and launch one Save Version run.
4. **Me:** confusion matrices, ROC curves and the geometry-consistency check from saved files.
5. **Me:** the full manuscript draft, section by section, with every number traced to its file. **You:** rewrite in your own words and send it to your supervisor.
6. **You:** similarity check, disclosure statement, submission.

**No more model training is needed.** The remaining work is figures, writing and submission.

---

## 26. Sources

- González G, Galant J, Salinas JM, et al. Classification and segmentation of hip fractures in x-rays: highlighting fracture regions for interpretable diagnosis. *Insights into Imaging* 2025;16:86. doi 10.1186/s13244-025-01958-y.
- HUSJA-UA femoral fracture dataset, IEEE DataPort: https://ieee-dataport.org/documents/husja-ua-femoral-fracture
- Abedeen I, et al. FracAtlas: a dataset for fracture classification, localization and segmentation of musculoskeletal radiographs. *Scientific Data* 2023;10:521. https://www.nature.com/articles/s41597-023-02432-4
- Tejani AS, et al. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 update. *Radiology: Artificial Intelligence* 2024. https://pmc.ncbi.nlm.nih.gov/articles/PMC11304031
- Williams RJ, Zipser D. A learning algorithm for continually running fully recurrent neural networks. *Neural Computation* 1989.
- Bengio S, Vinyals O, Jaitly N, Shazeer N. Scheduled sampling for sequence prediction with recurrent neural networks. NeurIPS 2015. https://arxiv.org/abs/1506.03099
- Hu MK. Visual pattern recognition by moment invariants. *IRE Transactions on Information Theory* 1962.
- Wang K, et al. PANet: few-shot image semantic segmentation with prototype alignment. ICCV 2019.
- Zhang X, et al. SG-One: similarity guidance network for one-shot semantic segmentation. *IEEE Transactions on Cybernetics* 2020.
- Caruana R. Multitask learning. *Machine Learning* 1997.
- Menon AK, et al. Long-tail learning via logit adjustment. ICLR 2021.
- Selvaraju RR, et al. Grad-CAM: visual explanations from deep networks via gradient-based localization. ICCV 2017.
- Adebayo J, et al. Sanity checks for saliency maps. NeurIPS 2018.
- Samek W, et al. Evaluating the visualization of what a deep neural network has learned. *IEEE Transactions on Neural Networks and Learning Systems* 2017.
- Petsiuk V, Das A, Saenko K. RISE: randomized input sampling for explanation of black-box models. BMVC 2018.
- Hooker S, et al. A benchmark for interpretability methods in deep neural networks. NeurIPS 2019.
- Holm S. A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics* 1979.
- DeLong ER, DeLong DM, Clarke-Pearson DL. Comparing the areas under two or more correlated ROC curves. *Biometrics* 1988.
- Liu Z, et al. A ConvNet for the 2020s (ConvNeXt). CVPR 2022.
- Our own reports: 01 (dataset analysis), 11 (FracAtlas crops), 22 (evaluation rule), 23 (results), 24 (briefing); result folders named under each table.
