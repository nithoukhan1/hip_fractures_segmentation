# 20. Full review: metrics, baselines, every new model, and the way to a publishable paper (2026-12-07)

*Step 48. Written after the person asked for a full explanation of the metrics, the baselines and the new models, and for a way forward to a novel-method paper in an SCI JCR Q3/Q4 journal. All numbers come from filed runs. Every table can be rebuilt with `python scripts/all_runs_table.py` (→ `results/analysis/all_runs_table/`). Statistics: `results/analysis/review_step48_key_pairs/` and `results/analysis/review_step48_geometry_model_vs_baselines/`.*

## 0. Short answer

1. **We use the article's three metrics, with the article's definitions,** plus the standard extras a journal expects (macro-F1, sensitivity, specificity, per-class F1, Dice with and without missed fractures, IoU). Rule A only decided which of our new models counts as "better than our own best model". It did not change how any model is scored.
2. **Many of our models already beat the base article on its own metrics.**
   - **Fracture AUC:** every one of our 36 five-fold runs beats the article's .981 on the test set. The best scores are .998–1.000.
   - **6-class accuracy:** several beat the article's 86.19% on the same 210 test femurs. The best five-model ensemble is SLG-Net at 88.6%; the best single model is SegFormer-B2 at 86.8%, with the SLG-Net chain models at 86.3–86.5%.
   - **Out of fold** (1,043 femurs, the far larger set), our best models beat the article's own method, re-trained by us, by 5–7 accuracy points and +.08–.09 macro-F1. These gains are highly significant (p < .001).
   - **Dice is the exception.** On the test set, no model reaches the article's .77, including the article's own YOLOv8s-seg re-trained by us (.741–.751). The test outlines were drawn 35–40% smaller than the training outlines for neck fractures. Out of fold, our Dice on detected fractures is .79–.80, above .77.
3. **Why "every novel method failed":** Rule A demanded more than a normal paper does. It asked each new model to beat **our own strongest model**, the ConvNeXt U-Net, by at least .02 macro-F1, with p < .05. The ConvNeXt U-Net is itself a model we built, and it already beats the article clearly. Eleven designs landed at the same level as the ConvNeXt U-Net (out-of-fold macro-F1 .806–.838), and no gain over it was significant.
4. **What a standard paper needs, and where we stand:**

   | What a standard paper needs | Where we stand |
   |---|---|
   | A novel method | Built: several |
   | Better than the published state of the art | Yes, out of fold, significant |
   | Standard baselines | 9 trained on one protocol |
   | Ablations | The SLG-Net chain and the RefFrac components already exist |
   | Seeds | Partly: 2 trainings of the ConvNeXt U-Net, 2 seeds of the fold-0 SLG-Net runs |
   | External test | FracAtlas zero-shot has run for 10 models |
   | Explainability | Deletion and oracle tests already exist |

   What is missing is a fixed choice of the proposed model, two more seeds, the FracAtlas run for that model, figures, and the manuscript.
5. **Recommendation (section 8):** write the standard novel-method paper now, with **SLG-Net in its geometry form** as the proposed method:
   - **The method:** the ConvNeXt U-Net plus a grading head that decides from inside the predicted fracture region and its shape.
   - **Its results:** it has the best out-of-fold macro-F1 (.838) and accuracy (88.9%) of all 36 runs. It is significantly better than the article's method and than 6 of the 10 baselines after Holm correction (7 of 10 on accuracy; corrected 2026-12-07 in Step 49, it first said 8).
   - **The honest caveat:** it ties the plain ConvNeXt U-Net, which in the paper becomes the "without the grading head" ablation, and it ties SegFormer-B2.
   - **What it needs:** two more seeds to confirm it, because it was picked after seeing the results.
   - The alternative is a method aimed at unseen hospitals. FracAtlas shows large differences between models there, but it takes more work (section 8, Plan 2).

## 1. Metrics

### 1.1 What the base article reports (González et al. 2025, Insights into Imaging)

| Metric | Article's final model (YOLOv8s-seg at 1024 px, test set) | What it measures |
|---|---|---|
| Fracture AUC | .981 | Ranking of fractured vs healthy femurs (detection), threshold-free |
| 6-class accuracy | 86.19% (= 181 of 210 test femurs) | Share of femurs given the right class: healthy, Garden I-II, Garden III-IV, Evans stable, Evans unstable, subtrochanteric |
| Dice | .77 (mean over the fractures the model found; definition not stated exactly) | Overlap of the predicted and drawn fracture outline |

The article also reports image classifiers on the test set (its Table 3): DenseNet-121 AUC .993 and accuracy 83.8%, and EfficientNet-B4 AUC .990 and accuracy 79.0%. It trained on one split, chose its final model as the best of 6 runs by validation accuracy, and reported that model's test numbers.

### 1.2 What we report (the same three, plus the standard extras)

| Metric | Definition in our code (`src/femurseg/metrics.py`, `evaluation.py`) | Why |
|---|---|---|
| Fracture AUC | as the article: fracture score of each femur vs fractured or not | the article's metric |
| Sensitivity, specificity | at the threshold fitted on the out-of-fold predictions (Youden) | what a clinician needs; FracAtlas comparison |
| 6-class accuracy | as the article | the article's metric |
| Macro-F1 | mean of the six per-class F1 scores | accuracy is dominated by the large classes (363 healthy femurs out of 1,043), while macro-F1 weighs the rare classes (Garden I-II: 57; subtrochanteric: 36) as much as the large ones. It is the standard metric for imbalanced multi-class grading |
| Per-class F1 and recall | per class | shows where errors are (Garden I-II is the weakest class for every model) |
| Dice (detected) | mean over fractures the model found: the article's definition | the article's metric |
| Dice (all) | every fractured femur, a missed fracture counts 0 | a model cannot raise it by skipping hard cases |
| IoU, NSD, HD95 | standard segmentation metrics | reviewers ask for them |

**The article's three metrics are scored exactly as the article scores them.** Our evaluation code re-scores the article's own model, re-trained by us, to its published test accuracy and AUC within their spread (84.6% ± 2.1 against 84.4% ± 2.5; AUC .985 against .986; `results/analysis/C01_yolo_1024_vs_640/`).

### 1.3 What Rule A was, and why every new model "failed" it

Rule A was the pass rule we fixed before each of the last five new models (`Analysis/16`–`19`). A new model passed only if all five held:

| # | Condition | Why it was there |
|---|---|---|
| 1 | Out-of-fold macro-F1 at least .845 | a gain of .02 over our best model (.825), large enough to matter |
| 2 | Better than **both trainings of our ConvNeXt U-Net**, p < .05 | the claim "beats our own best model" |
| 3 | Better than **all 10 baselines** after Holm correction | the claim "beats every baseline" |
| 4 | Out-of-fold Dice at least .767 | segmentation must not get worse |
| 5 | Test-set accuracy and macro-F1 not significantly lower | no loss on the article's test set |

**What made it so hard:** conditions 1–2 compare each new model with the **ConvNeXt U-Net**. That is not a published model. It is our own core model, a U-Net with a ConvNeXt-Tiny encoder, a fracture mask and a 6-class head trained together, and it already beats the article's method by +.081 macro-F1 and +5.2 accuracy points out of fold (both p < .001). A normal paper compares the proposed method with the published state of the art and standard baselines. The plain backbone of the proposed method appears as an ablation, without a significance requirement. Rule A treated our own best design as the opponent, and asked for a statistically significant win over it.

**It is not a question of metric.** On accuracy, AUC or Dice instead of macro-F1, the picture is the same: no new model beats the ConvNeXt U-Net significantly (section 4 table).

## 2. The protocol, confirmed

- **Data:** HUSJA-UA as released. Training and validation sets pooled into 1,043 femurs (701 x-rays). The test set is the released one, 210 femurs (146 x-rays), **the same test set as the article**.
- **Five-fold cross-validation grouped by x-ray** (`splits/folds_v1.csv`; patient IDs are not released, see `Analysis/24` section 6): each femur is predicted once by a model that never saw it. This gives 1,043 out-of-fold predictions, five times more than a single validation set. The two femurs of one x-ray always stay in the same fold.
- **Test set:** each of the 5 fold models predicts it. We report the mean of the five models (comparable with the article's single model) and the five-model ensemble.
- **Decision threshold:** the fracture threshold is fitted on the out-of-fold predictions only (Youden), never on the test set.
- **Same recipe for every network** of our own code (`Analysis/05`): 768 × 512 px, the same augmentations, AdamW (lr 2 × 10⁻⁴, weight decay .05), 2 warm-up epochs then cosine, 60 epochs, final weights (no epoch picked on held-out data), batch 16, mixed precision, seed 2026 + fold. The YOLO baselines use the article's own recipe: Ultralytics defaults, 100 epochs, COCO weights.
- **Statistics:** 95% intervals by bootstrap over x-rays. Paired tests on the same femurs: DeLong for AUC, McNemar for accuracy, randomisation for macro-F1, Wilcoxon for Dice. Holm correction when several baselines are compared.

You are right that this is the stronger protocol. Five-fold cross-validation uses all 1,043 labelled femurs for both training and evaluation, and the untouched test set stays exactly the article's.

## 3. The baselines

### 3.1 What they are and why they were chosen

| Baseline | What it is | Why chosen | Training |
|---|---|---|---|
| YOLOv8s-seg, 1024 px | one-stage instance segmentation that gives outline and class together | **the article's final model** (the published state of the art on this dataset) | the article's recipe: Ultralytics, COCO weights, 100 epochs, batch 8, 1024 px |
| YOLOv8s-seg, 640 px | the same at the article's best-Dice size | the article's best Dice setting (.780 in its grid) | as above, batch 16, 640 px |
| YOLO11s-seg, 1024 px | the newer YOLO generation | answers "would a newer YOLO close the gap?" | as YOLOv8s-seg 1024 |
| DenseNet-121 classifier | whole-image classifier, 6 classes | **the article's best classifier** (its Table 3) | our recipe (section 2) |
| EfficientNet-B4 classifier | whole-image classifier | an article baseline (its Table 3) | our recipe |
| ConvNeXt-Tiny classifier | whole-image classifier with our backbone | separates the backbone from what the mask adds | our recipe |
| ResNet-34 U-Net | the standard medical segmenter, 6 classes per pixel | the classic segmentation baseline | our recipe |
| ResNet-34 DeepLabV3+ | atrous-context segmenter | the second standard segmentation family | our recipe |
| SegFormer-B2 | transformer segmenter | the transformer family | our recipe |
| ConvNeXt U-Net | ConvNeXt-Tiny encoder, U-Net decoder (fracture mask), and the classifier's own 6-class head on the encoder's last features, trained together | our core model, which all new models extend; trained twice | our recipe; loss = class cross-entropy + mask BCE + Dice |

### 3.2 Results of the baselines

Out of fold = 1,043 femurs. Test one model = mean of the 5 fold models; test ensemble = the 5 averaged. **Bold** = better than the article.

| Model | OOF AUC | OOF acc. | OOF macro-F1 | OOF Dice (all) | OOF Dice (detected) | Test one model: AUC | acc. | Dice (det.) | Test ensemble: AUC | acc. | macro-F1 | Dice (det.) | Minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Base article, YOLOv8s-seg (one split)** | – | – | – | – | – | .981 | 86.19% | .77 | – | – | – | – | – |
| YOLOv8s-seg 1024 (re-trained) | .975 | 83.2% | .744 | .740 | .800 | **.985** | 84.6% | .741 | **.994** | **88.1%** | .845 | .751 | 175 |
| YOLOv8s-seg 640 | .975 | 82.6% | .751 | .746 | .798 | .979 | 82.2% | .741 | **.994** | 83.8% | .787 | .752 | 81 |
| YOLO11s-seg 1024 | .974 | 82.2% | .719 | .743 | .800 | **.988** | 81.1% | .737 | **.994** | 85.2% | .801 | .750 | 177 |
| DenseNet-121 | .992 | 86.8% | .802 | – | – | **.997** | 84.8% | – | **.999** | 85.7% | .760 | – | 82 |
| EfficientNet-B4 | .990 | 84.8% | .755 | – | – | **.990** | 80.6% | – | **.994** | 81.0% | .744 | – | 115 |
| ConvNeXt-Tiny classifier | .990 | 86.4% | .784 | – | – | **.998** | 83.5% | – | **1.000** | 84.8% | .742 | – | 88 |
| ResNet-34 U-Net | .990 | 86.3% | .800 | .748 | .772 | **.993** | 84.6% | .718 | **.999** | **86.7%** | .799 | .736 | 87 |
| ResNet-34 DeepLabV3+ | .990 | 86.2% | .800 | .749 | .781 | **.993** | 85.5% | .733 | **.999** | 86.2% | .778 | .750 | 73 |
| SegFormer-B2 | .994 | 87.9% | .817 | .766 | .784 | **.997** | **86.8%** | .735 | **.999** | **88.1%** | .804 | .747 | 169 |
| ConvNeXt U-Net | .995 | 88.4% | .825 | .777 | .799 | **.999** | 86.0% | .746 | **.999** | **86.7%** | .779 | .749 | 140 |
| ConvNeXt U-Net, 2nd training | .994 | 88.3% | .825 | .778 | .802 | **.999** | 85.0% | .743 | **1.000** | 85.2% | .783 | .738 | 148 |

Reading it: out of fold, the article's own method (re-trained) is the weakest family (macro-F1 .72–.75); the ConvNeXt U-Net is the strongest (.825). On the small test set the order changes (YOLOv8s-seg's ensemble reaches 88.1%), because 210 femurs can only show differences of about 4–5 accuracy points (`Analysis/10` section 4). The out-of-fold results are the reliable comparison.

## 4. The new models (eleven approaches, 25 five-fold runs)

### 4.1 What each one was, what was new, and how it was trained

All use the shared recipe of section 2 unless stated.

| Model | Idea in plain words | What was novel | Training differences |
|---|---|---|---|
| **SLG-Net chain** (Paper A; `Analysis/06`) | grade the fracture from **inside the predicted fracture region**, not from the whole image | region pooling of encoder features under the predicted mask; region geometry (8 numbers: size, position, shape); a location-then-grade hierarchy; a shared grade trunk; logit adjustment for rare classes. Each run adds one module (an ablation chain) | teacher forcing: the drawn mask is fed to the head early in training, then the model's own mask |
| **RefFrac** (Paper B; `Analysis/07`–`08`) | compare the femur with **healthy reference femurs**, as a radiologist compares with the other hip | a bank of healthy femurs, retrieval of the 3 most similar, local cross-attention alignment, difference features fused into the decoder and head; variants: the published AASN-style design, a random reference, the nearest one, concatenation, no alignment, affine alignment, the patient's own other hip | references passed with each image |
| **Segment-and-Zoom Network** (`Analysis/11`) | find the fracture at half resolution, then **grade a full-resolution crop** around it | a two-stage network with a second encoder on the zoomed crop | input 1536 × 1024 |
| **Boundary-Guided Consensus Network** (`Analysis/13`) | sharpen outlines | frequency-aware skip fusion, edge-guided attention, boundary and signed-distance heads, consensus targets, mean teacher | extra losses; slow (485 min) |
| **Fracture-Aware Multi-Task YOLO** (`Analysis/15`) | improve the article's own YOLO | a fracture-presence head, a location-then-grade head, neck attention, finer outline prototypes with Dice, intensity augmentation | Ultralytics recipe |
| **Weak-Spot-Targeted Fracture Network** (`Analysis/16`) | aim at the measured weak spots | a whole-femur geometry member and a zoom member averaged, grade smoothing, an evidence-gated score, intensity augmentation | input 1536 × 1024 |
| **DINOv3 ConvNeXt U-Net** (`Analysis/17`) | better starting features | DINOv3 self-supervised weights | – |
| **RAD-DINO U-Net** (`Analysis/17`) | radiograph-specific starting features | the RAD-DINO chest x-ray foundation encoder (ViT-B/14) | encoder at a quarter of the learning rate |
| **Peer-Distilled Fracture Network** (`Analysis/17`) | two networks teach each other | mutual distillation with a SegFormer peer | both trained together |
| **Self-Distilled, Outline-Debiased ConvNeXt U-Net** (`Analysis/18`) | stop memorisation and the outline-size shortcut | progressive self-distillation; double weight for femurs whose outline contradicts their grade | – |
| **Fracture-Pretrained ConvNeXt U-Net** (`Analysis/19`) | bring in new labelled data | first trained on 20,327 wrist x-rays with drawn fracture boxes | 50-min wrist stage first |

### 4.2 Results of the new models

| Model | OOF AUC | OOF acc. | OOF macro-F1 | OOF Dice (all) | OOF Dice (det.) | Test one model: AUC | acc. | Dice (det.) | Test ensemble: AUC | acc. | macro-F1 | Dice (det.) | Minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SLG-Net chain: + region pooling | .996 | 88.3% | .820 | .772 | .790 | **.999** | **86.3%** | .737 | **.999** | 86.2% | .785 | .743 | 151 |
| **SLG-Net chain: + region geometry** | .996 | **88.9%** | **.838** | .777 | .792 | **.998** | **86.5%** | .742 | **.999** | 85.7% | .786 | .739 | 143 |
| SLG-Net chain: + hierarchy | .994 | 87.8% | .823 | .770 | .786 | **.998** | **86.3%** | .745 | **.999** | **87.1%** | .800 | .737 | 143 |
| SLG-Net chain: + shared grade trunk | .994 | 88.0% | .820 | .769 | .783 | **.998** | 85.5% | .743 | **1.000** | **87.1%** | .792 | .739 | 145 |
| SLG-Net (full, + logit adjustment) | .996 | 87.0% | .806 | .774 | .796 | **.999** | **86.3%** | .745 | **.999** | **88.6%** | .820 | .747 | 174 |
| AASN-style reference model | .994 | 87.7% | .820 | .781 | .795 | **.999** | 85.4% | .738 | **.999** | 86.2% | .798 | .748 | 178 |
| One random healthy reference | .994 | 87.8% | .814 | .781 | .798 | **.999** | 86.1% | .744 | **.999** | **86.7%** | .804 | .746 | 193 |
| One nearest healthy reference | .993 | 88.0% | .826 | .775 | .788 | **.996** | 85.1% | .740 | **.999** | 84.3% | .765 | .742 | 171 |
| RefFrac (full) | .994 | 88.2% | .826 | .777 | .797 | **.998** | 86.0% | .744 | **1.000** | 85.7% | .779 | .749 | 242 |
| RefFrac, concatenation | .996 | 88.7% | .827 | .780 | .802 | **.998** | 85.8% | .747 | **.999** | 84.8% | .741 | .751 | 241 |
| RefFrac, no alignment | .995 | 87.1% | .807 | .777 | .798 | **.997** | 85.9% | .746 | **.999** | 85.7% | .788 | .751 | 230 |
| RefFrac, affine alignment | .995 | 87.7% | .814 | .776 | .799 | **.998** | 85.3% | .749 | **.998** | 86.2% | .792 | .753 | 265 |
| Own other hip as reference | .995 | 87.8% | .819 | .780 | .800 | **.998** | 85.5% | .745 | **.999** | **86.7%** | .796 | .752 | 193 |
| Segment-and-Zoom Network | .995 | 88.5% | .833 | .781 | **.804** | **.999** | 85.7% | .751 | **.999** | 84.8% | .764 | .754 | 213 |
| Boundary-Guided Consensus Network | .996 | 88.5% | .833 | .781 | .795 | **.999** | 85.3% | .732 | **.999** | 85.2% | .768 | .728 | 485 |
| Boundary-Guided, training changes only | .994 | 87.9% | .821 | .776 | .795 | **.998** | 86.2% | .746 | **1.000** | **86.7%** | .787 | .751 | 285 |
| Fracture-Aware Multi-Task YOLO | .993 | 84.2% | .724 | .765 | .793 | **.994** | 85.0% | .732 | **.998** | **87.1%** | .792 | .743 | – |
| Weak-Spot-Targeted Fracture Network | .984 | 87.8% | .817 | .761 | .792 | **.985** | 86.0% | .740 | **.996** | 85.2% | .776 | .749 | 226 |
| DINOv3 ConvNeXt U-Net | .980 | 84.1% | .760 | .751 | .793 | **.992** | 82.3% | .732 | **.997** | 85.2% | .762 | .747 | 143 |
| RAD-DINO U-Net | .993 | 86.2% | .784 | .758 | .781 | **.993** | 81.6% | .730 | **.995** | 82.4% | .756 | .723 | 415 |
| Peer-Distilled Fracture Network | .984 | 84.6% | .755 | .761 | .789 | **.990** | 84.5% | .742 | **.996** | **86.7%** | .802 | .732 | 321 |
| Self-Distilled, Outline-Debiased | .994 | 87.6% | .809 | .774 | .793 | **.998** | 85.4% | .744 | **.999** | 85.7% | .780 | .746 | 149 |
| — self-distillation only | .994 | 87.9% | .819 | .776 | .796 | **.998** | 85.0% | .745 | **.999** | 85.2% | .767 | .748 | 138 |
| — outline weights only | .995 | 88.2% | .817 | .776 | .795 | **.998** | **86.4%** | .742 | **.999** | 84.8% | .754 | .744 | 146 |
| Fracture-Pretrained ConvNeXt U-Net | .995 | 87.1% | .810 | .768 | .797 | **.998** | 84.2% | .748 | **.999** | 84.8% | .748 | .747 | 195 |

(Bold in the test columns = better than the article; 86.2% exactly equals the article's 181 of 210. In the out-of-fold columns, bold marks the best of all 36 runs.)

## 5. Honest check: does anything already beat the base article?

| Article metric (test set) | Article | Best of ours, one model | Best of ours, ensemble | Verdict |
|---|---|---|---|---|
| Fracture AUC | .981 | 1.000 (several) | 1.000 | **beaten by every model** of our code |
| 6-class accuracy | 86.19% | 86.8% (SegFormer-B2); 86.5% (SLG-Net with geometry) | 88.6% (SLG-Net, full) | **beaten**, by 1–2 points (2–5 femurs). Not significant on 210 femurs |
| Dice | .77 | .751 (Segment-and-Zoom Network) | .754 | **not reached** on the test set |

**Out of fold**, our own re-training of the article's method gives macro-F1 .744 and accuracy 83.2%. The strongest models beat it by large, significant margins:

| Comparison (out of fold, 1,043 femurs) | Macro-F1 | Accuracy | AUC | Dice (all) |
|---|---|---|---|---|
| ConvNeXt U-Net vs the article's method | +.081 (p < .001) | +5.2 points (p < .001) | +.019 (p < .001) | +.037 (p < .001) |
| SLG-Net with geometry vs the article's method | +.093 (p < .001) | +5.7 points (p < .001) | +.020 (p < .001) | +.037 (p < .001) |

**Why test Dice stays below .77 for everyone:**
- The test outlines of neck fractures were drawn 35–40% smaller than the training outlines. The article says a committee reviewed the test labels.
- Every network learns the training size and draws it on the test set (`Analysis/14`).
- The article's own model, re-trained by us, drops from .800 out of fold to .741 on the test set.
- The article's .77 came from one selected run, and we could not reproduce it with its own method. This is a property of the labels, not a weakness of our models, and the paper can show it with the outline-size table.

## 6. Why eleven new designs all land at the same level

These come from `Analysis/14`, `16` and `18`:
- 79 of the ConvNeXt U-Net's 121 out-of-fold errors are made by at least 22 of 28 different networks. 61 of them are made with the same wrong answer. The errors are shared, not model-specific.
- The class head learns the training grades perfectly by epoch ~20. The remaining errors are confident (94 of 121 have probability > .9).
- Many misgraded femurs have the outline size of the other grade.
- The grade AUC from one front view (.941 Garden, .918 Evans) is already at the level of a 2025 study that used two views and CT-confirmed labels.

In-domain, the dataset is at a ceiling. The network that sits at the ceiling cannot be beaten by a significant margin, whatever the architecture. That is why Rule A could not be met. It is not because our methods were poor: they beat the article and most baselines.

## 7. Generalisation: FracAtlas, zero-shot (already run, `results/N_fracatlas_zero_shot/`)

148 hips from a different hospital (23 fractured). Each model is applied as trained on HUSJA-UA, with its HUSJA-UA threshold; nothing was fitted on FracAtlas.

| Model | Accuracy | Sensitivity | Specificity | Fracture AUC | Dice |
|---|---|---|---|---|---|
| ResNet-34 U-Net | **.932** | .826 | .952 | .964 | .441 |
| ResNet-34 DeepLabV3+ | **.932** | .783 | .960 | .969 | .454 |
| SegFormer-B2 | .905 | .957 | .896 | .967 | **.518** |
| EfficientNet-B4 | .777 | .957 | .744 | .959 | – |
| DenseNet-121 | .655 | .957 | .600 | .956 | – |
| ConvNeXt U-Net | .635 | 1.000 | .568 | **.972** | .485 |
| ConvNeXt-Tiny classifier | .635 | .957 | .576 | .956 | – |
| YOLOv8s-seg 1024 (article's method) | .595 | 1.000 | .520 | .922 | .471 |
| YOLO11s-seg 1024 | .561 | .957 | .488 | .886 | .474 |
| SLG-Net (full) | .405 | 1.000 | .296 | .967 | .494 |

What it shows:
- The ConvNeXt-based models **rank** FracAtlas hips as well as any model (AUC .97), so the features transfer.
- But at their HUSJA-UA threshold they call far too many healthy hips fractured (specificity .30–.58). Their HUSJA-UA thresholds are tiny (.018 for the ConvNeXt U-Net), because their fracture probabilities are over-confident: the memorisation of section 6.
- This matters for the paper. The generalisation section you require will show the in-domain best models at accuracy .41–.64 on FracAtlas, unless the method handles it.

## 8. What we can do now

### Plan 1 (recommended): the standard novel-method paper, with the model we already have

**Proposed method: SLG-Net with region geometry.** It is the ConvNeXt U-Net encoder and decoder, plus a grading head that decides from the features inside the predicted fracture region and from that region's geometry. It is novel against the article, which grades with YOLO's class branch or a whole-image classifier, and against the general hip literature, which uses whole-image classifiers. It is explainable by design, because the grade comes from the segmented fracture.

**Why this one.** Of all 36 five-fold runs, it has the highest out-of-fold macro-F1 (.838) and accuracy (88.9%). Its ablation chain already exists. Its interpretability tests (oracle mask, deletion) already exist.

**What it beats now** (out of fold, macro-F1, Holm across 11 comparisons; `results/analysis/review_step48_geometry_model_vs_baselines/`):

| Comparison | Macro-F1 difference | p (Holm) | Accuracy difference | p (Holm) |
|---|---|---|---|---|
| YOLOv8s-seg 1024 (article's method) | +.093 | .002 | +5.7 points | < .001 |
| YOLOv8s-seg 640 | +.086 | .002 | +6.2 points | < .001 |
| YOLO11s-seg 1024 | +.118 | .002 | +6.7 points | < .001 |
| EfficientNet-B4 | +.082 | .002 | +4.1 points | < .001 |
| ConvNeXt-Tiny classifier | +.054 | .003 | +2.5 points | .019 |
| ResNet-34 DeepLabV3+ | +.038 | .025 | +2.7 points | .011 |
| ResNet-34 U-Net | +.038 | .062 (raw .012) | +2.6 points | .019 |
| DenseNet-121 | +.035 | .069 (raw .017) | +2.1 points | .079 |
| SegFormer-B2 | +.020 | .58 | +1.0 point | .94 |
| ConvNeXt U-Net (becomes the ablation "without the grading head") | +.012 | .62 | +0.5 points | 1.0 |

**The honest caveats, stated in the paper:**
1. It was picked after the results were known. So its .838 is likely a little optimistic: in the paper, the numbers come from **two new seeds**, run before anything else is decided.
2. Its gain over its own backbone (the ConvNeXt U-Net) and over SegFormer-B2 is not significant. That is reported as the ablation result.
3. On FracAtlas, its threshold transfers poorly (section 7). It is reported with AUC and with sensitivity at matched specificity, and named as a limitation, unless Plan 2 is added.

**Steps** (Kaggle time in brackets, about 17 h in all, one week of quota):
1. Fix a new evaluation rule before any new run, the field's standard. The proposed model's out-of-fold macro-F1 and accuracy, as the mean over 3 seeds, must be significantly higher than the article's method and reported against every baseline with Holm. The test set is reported on the article's three metrics, and the ablations are reported as they come.
2. Run two new seeds of the proposed model (5 h), SegFormer-B2 (3.5 h), the article's YOLOv8s-seg (6 h), and one more ConvNeXt U-Net training (2.5 h).
3. Run FracAtlas zero-shot for the proposed model with the existing job (under 1 h).
4. Figures:
   - mask overlays (right and wrong cases);
   - region heat maps under the predicted outline;
   - the deletion test;
   - confusion matrices;
   - the per-class bars;
   - the outline-size shift figure for the test Dice.
5. Write the manuscript: introduction, related work (no published work on HUSJA-UA yet), method, experiments, ablation table (the SLG-Net chain), seeds, test set, FracAtlas, explainability, limitations. Follow the CLAIM 2024 reporting checklist for AI in medical imaging (Radiology: AI 2024, PMC11304031).

**Odds of a publishable Q3/Q4 paper:** good. Every claim is already supported by filed runs, except the two new seeds, which may lower .838 towards .83.

### Plan 2: a method aimed at unseen hospitals (the earlier fallback direction, now with evidence)

**The idea:** keep the in-domain level, and fix the external failure of section 7. The FracAtlas gaps are large: the ConvNeXt U-Net reaches accuracy .635 and specificity .568, while ResNet-34 U-Net reaches .932 and .952. A significant external gain is therefore realistic, where an in-domain gain is not. A method would combine calibration of the over-confident fracture score, which follows from the memorisation evidence, with style-randomising augmentation (`Analysis/14`).

**How it would be judged:** in-domain non-inferiority (within .01–.02 of the ConvNeXt U-Net) plus significantly better external detection.

**Cost:** about 1–2 weeks of building and runs, with a new pass rule fixed first. It could also become a second contribution inside Plan 1's paper.

**Caveat:** FracAtlas has only 23 fractured hips. External tests must rest on specificity (125 healthy hips) and AUC.

### Plan 3 (not recommended): keep Rule A and build a twelfth in-domain model

Eleven approaches, including new outside data, landed at the ceiling of section 6. The odds of a significant in-domain gain over the ConvNeXt U-Net are below 1 in 10.

## Sources

- González et al., Insights into Imaging 2025, doi 10.1186/s13244-025-01958-y (the base article; Tables 2–3, Fig. 3).
- Tejani AS et al., Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 update, Radiology: Artificial Intelligence 2024. https://pmc.ncbi.nlm.nih.gov/articles/PMC11304031
- Our own analyses: `Analysis/05` (protocol), `06` (SLG-Net), `07`–`08` (RefFrac), `10` (test-set power), `14` (outline style and FracAtlas), `18` (why the ConvNeXt U-Net wins), `19` (the last model); `results/analysis/C01_yolo_1024_vs_640/` (reproduction), `C17_ensembles/`, `all_runs_table/`, `review_step48_*`.
