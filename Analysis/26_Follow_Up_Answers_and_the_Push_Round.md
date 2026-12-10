# Report 26: your follow-up questions, and one planned round to push MaskGeo-Net further

**Date:** 9 December 2026. **Step 54 of the project.**

**What this report does.**
1. It answers each of your follow-up questions on report 25, with evidence from our own runs, the base article and the literature (sections 1–8).
2. It sets out one planned "push round" of four parallel Kaggle runs. The aim is to make MaskGeo-Net clearly better than its backbone and SegFormer-B2. The pass rule is written here **before** any run (section 9).

**The short version.**
- **Image size.** 512 × 768 is not smaller than the article's sizes: YOLO's "1024" means the long side, so it is about 683 × 1024. Our earlier larger-size test (768 × 1152) gave sharper outlines but worse grading. The article's own grid also got worse above 1024. One run in the push round still tests the larger size, because MaskGeo-Net reads its own outline and might gain where the backbone did not.
- **Epochs.** There is no "minimum 100" rule. Our training already fits the training set completely by about epoch 30, and the learning-rate schedule ends at epoch 60. The article used 100 epochs but kept the epoch with the best **validation** loss, which needs the validation set that was not released. One run in the push round tests 100 epochs.
- **SegFormer-B2 and the backbone.** Being level with them is the honest weak point. Today MaskGeo-Net's advantages over those two networks are **not** accuracy. They are a decision that is shown to depend on the fracture region, better rare-class recall, and a threshold that transfers better than the backbone's. That is why a push round is reasonable.
- **The push round.** Four runs, launched together, about 14 GPU hours in total:
  1. attention pooling over the outline (new module);
  2. an outline-shape encoder (new module);
  3. 100 epochs;
  4. the larger image size.
- **The pass rule** is fixed now (section 9). If no run passes, we write the paper with the current MaskGeo-Net, as you said.
- **The honest odds** are low: about 1 in 10 per candidate. Eleven earlier methods did not beat the backbone, and even 20 networks averaged together did not beat it significantly. Section 9.2 gives the evidence. The round is still worth one try, because it is cheap and two of the four runs test things that were never tried.

---

## 1. Why 512 × 768 pixels, and should we test other sizes?

### 1.1 What "640" and "1024" mean in the article
The article trained YOLOv8 at image sizes 320, 640, 1024 and 1536. In Ultralytics YOLO, the image size is **the longest side**. Each image is resized so that its longest side has that length, then padded into a square. Our crops are 1024 wide × 1536 tall, so:

| Setting | Image the network really sees (width × height) |
|---|---|
| YOLO "640" (the Ultralytics default) | about 427 × 640, padded to 640 × 640 |
| **Ours, all non-YOLO models** | **512 × 768** |
| YOLO "1024" (the article's final model) | about 683 × 1024, padded to 1024 × 1024 |
| YOLO "1536" | 1024 × 1536 (the full released size) |

So **our size sits between the article's two best sizes** (640 and 1024). It is not a "small" size.

### 1.2 Why we chose it
1. **Every model fits the same input on Kaggle's T4 GPUs** with an effective batch of 16 (largest memory use 11.2 GB, for the ConvNeXt U-Net; report 05). Using one size for all models keeps the comparison fair.
2. **Multiples of 32.** Encoders halve the image five times, so 512 × 768 gives a clean 16 × 24 grid at the deepest level.
3. **It keeps the crop's shape** (2 : 3) with no padding. YOLO's square padding wastes about a third of each input.

### 1.3 What the evidence says about larger sizes

| Evidence | What it shows |
|---|---|
| **The article's own grid** (YOLOv8-small, mean of 6 seeds, test set) | Accuracy 82.0% at 640, **84.4% at 1024**, 81.9% at 1536. Dice **.780 at 640**, .761 at 1024, .755 at 1536. Bigger was **not** better above 1024 for accuracy, nor above 640 for Dice |
| **Our earlier test** (ConvNeXt U-Net at 768 × 1152, fold 0, two seeds; report 11 section 7.5) | Macro-F1 **.786 versus .817** at our usual size (−.031); Dice **+.018**. The larger size gave sharper outlines but worse grading |
| **Our segment-and-zoom network** (a full-resolution crop around the fracture added to the usual view; report 11) | Tied with the backbone over five folds (.833 versus .825, p = .53) |
| **Literature, chest x-rays** | Sabottke and Spieler (2020) found the best AUC between 256 and 448 pixels for most findings, with subtle findings (nodules) gaining most from higher resolution. Wollek et al. (2023) found 1024 best on the same dataset (mean AUC 84.2% versus 82.7% at 256). Fractures were not tested in either. The effect depends on the task, so it has to be measured, not assumed |

### 1.4 Should we test it? Yes, once, for a specific reason
The backbone did not gain from 768 × 1152. But MaskGeo-Net is different: **it classifies partly from the shape of its own outline**, and the larger size made outlines better (+.018 Dice). So the larger size could help MaskGeo-Net even though it did not help the backbone. This is a real, testable hypothesis, so it is candidate 4 in the push round (section 9).

**Fairness rule:** if MaskGeo-Net at 768 × 1152 passes, the backbone and SegFormer-B2 must also be retrained at 768 × 1152 before we claim anything. Otherwise a reviewer would say the gain comes from the size, not from the method.

---

## 2. Why 60 epochs, is it defensible, and would 100 help?

### 2.1 What the article did
- **YOLOv8:** 100 epochs, keeping **the checkpoint with the best validation loss** (report 01, section 1.6). It effectively stops at its best epoch, chosen on the validation set.
- **Its classifiers:** 100 epochs with Adam, halving the learning rate whenever validation stopped improving for 5 epochs.

Both use the validation set to decide when the model is best. **That validation set was not released**, so we cannot do the same without leaking information from the folds we test on (report 25, section 3).

### 2.2 "At least 100 epochs" is not a rule
The right number of epochs depends on the dataset size, the batch, the learning-rate schedule and whether the model has converged. What matters is that **training is complete**. Ours is complete, for three reasons:
1. **The learning rate reaches zero at epoch 60.** It warms up for 2 epochs, then follows a cosine curve down to 0. Epoch 60 is the planned end of the schedule, not a cut-off in the middle of training.
2. **The training set is fully learnt long before epoch 60.** Average training losses over the five folds of MaskGeo-Net (from `results/A3_geometry/folds/*/train_curve.csv`):

| Epoch | Class loss (cross-entropy) | Outline loss (Dice part) | Teacher-forcing probability |
|---|---|---|---|
| 1 | 1.337 | .907 | .97 |
| 10 | .140 | .266 | .67 |
| 20 | .034 | .142 | .33 |
| 30 | .006 | .080 | 0 |
| 40 | .002 | .052 | 0 |
| 60 | **.0007** | .038 | 0 |

   A class loss of .0007 means the training femurs are classified almost perfectly. Training longer can only fit them even more closely; it cannot add information about the held-out femurs.
3. **Report 18 found the same for the backbone:** its classifier had memorised the training grades by about epoch 20.

For the paper: *"All networks were trained for a fixed 60 epochs with a cosine schedule to zero, without early stopping, because no validation set was released; the classification training loss was below 0.006 by epoch 40 in every fold."*

### 2.3 Would 100 epochs help?
The evidence above says probably not much, and longer training on noisy labels can even hurt. But it is cheap to measure, so **it is candidate 3 in the push round**:
- 100 epochs, the same cosine schedule stretched to 100;
- teacher forcing stretched in proportion (1 to 0 over epochs 0–50).

The same fairness rule applies: if it passes, the backbone and SegFormer-B2 are retrained with 100 epochs before any claim.

---

## 3. Why YOLO and the other models have different epochs and batch sizes, and should they be the same?

### 3.1 Why they differ
1. **YOLO is the article's method, so it follows the article's protocol: 100 epochs.** Ultralytics' default schedule (3 warm-up epochs, then a linear decay; mosaic augmentation switched off for the last 10 epochs) is built around a run of about 100 epochs. Cutting YOLO to 60 epochs would weaken the article's method, which would be unfair to it.
2. **YOLO's batch of 8:** each YOLO fold ran on **one** T4 GPU at 1,024 pixels, two folds in parallel. That fits a batch of 8.
3. **Our models' batch of 16** is the effective batch. Two networks (EfficientNet-B4 and SegFormer-B2) did not fit 16 at once, so they use 8 images per step and add two steps together. The optimiser still sees 16 images per update (report 05).
4. **Different frameworks have different defaults.** YOLO uses Ultralytics' own optimiser choice (AdamW, learning rate 0.001111 for our run size) and its own augmentation. Our models use one shared recipe.

### 3.2 Did we check that YOLO is trained well? Yes, in the way that matters
Our retrained YOLOv8s-seg at 1,024 reached **84.6% test accuracy (mean of five fold models)**, against the article's **84.4% (mean of its six seeds)**. So our YOLO baseline performs **at the article's published level**. This is the strongest possible check that the article's method was not weakened.

We did not try YOLO with a batch of 16 or with 60 epochs. Neither is needed: the goal for this baseline is "the article's method as published", and that is reproduced.

### 3.3 Should all models use the same epochs and batch?
- **Within one family, yes, and they do:** all non-YOLO models share one recipe, and all YOLO models share the article's protocol.
- **Across families, no:** a "same number of epochs for everyone" rule would force YOLO away from its published recipe or force our models into a recipe made for a different framework. Reviewers accept "each method trained under its own published protocol" when the reproduced numbers match the original, as ours do.
- **How to write it:** *"YOLO models were trained under the base article's protocol (100 epochs, Ultralytics defaults) and reproduced its published test accuracy; all other networks shared one recipe (60 epochs, AdamW, cosine schedule, effective batch 16) without per-model tuning."*

---

## 4. Should we report SegFormer-B2's good FracAtlas result?

**Yes.** It does not make our model indefensible, and hiding it would.
1. **It is a fact in our own table.** Leaving out a baseline's good result is selective reporting, and reviewers check external tables especially closely.
2. **FracAtlas is "external evidence, no claim"** (report 25, section 13). With 23 fractured hips, one hip moves the sensitivity by 4.3 points. SegFormer's seed 3026 finds all 23 at specificity .90, against 22 for every MaskGeo-Net seed. That is **one hip**.
3. **MaskGeo-Net's FracAtlas point is against its own backbone and the article's method**, not against every network. Its threshold transfers much better (specificity .82 versus .57 for the backbone and .52 for the article's method), with the same ranking ability (AUC .97).
4. **How to write it:** *"In the external test, MaskGeo-Net ranked hips as well as the best networks (AUC .97) and kept its decision threshold far better than its backbone and the base article's method; SegFormer-B2 transferred equally well or slightly better."*

---

## 5. MaskGeo-Net is level with SegFormer-B2 and its backbone: does that make it weak, and what is its real benefit?

### 5.1 The honest answer
- **On accuracy and macro-F1 alone, MaskGeo-Net is not significantly better than SegFormer-B2 or its own backbone.** In the ranked out-of-fold table (report 25, section 18.1), seed 2026 is first, but seed 3026 ranks below the backbone. Its mean (.829) is above the backbone (.825) by less than the run-to-run variation.
- **This is the main weakness of the paper as it stands**, and you are right to be concerned. A reviewer could ask: "if the accuracy is the same, why use this model?"

### 5.2 What MaskGeo-Net gives today that the backbone and SegFormer-B2 do not

| Benefit | Evidence | Strength |
|---|---|---|
| **The decision demonstrably depends on the segmented fracture** | Region deletion: 71–76% of correct decisions lost versus 49% for the backbone; +21.5 and +27.0 points, p < .001 in both seeds tested | **Strong, significant** |
| **Better on the rarest grade** (Garden I-II, undisplaced neck) | Recall .64 mean of 3 seeds versus .54 and .61 for the two backbone trainings and .58 / .53 for SegFormer | Consistent, but not tested for significance (57 femurs) |
| **Its decision threshold transfers to another hospital better than the backbone's** | FracAtlas specificity .82 versus .57 | Clear, but only 148 hips; SegFormer-B2 is as good |
| **Same size and cost as the backbone** | 31.95 million versus 31.93 million parameters | Fact |
| **Much better than the article's method** | +.08 to +.09 macro-F1, significant in every seed | **Strong, significant** |

### 5.3 Is it still publishable?
Yes, as an explainable method paper for a Q3–Q4 journal: equal accuracy plus a verified, region-grounded decision. For a stronger Q2 claim, we need a real accuracy gain over the backbone and SegFormer-B2. **That is exactly what the push round tries to get**, under a rule fixed now so that the result is believable either way.

---

## 6. Ablation rows 6–8: what they are, and should we report them?

**What they are.** Our **first** design, before MaskGeo-Net, had three more parts. Each was tested on top of MaskGeo-Net, one at a time, and each made it slightly **worse**:

| Row | Part | What it does in plain words | Macro-F1 (MaskGeo-Net = .838) |
|---|---|---|---|
| 6 | Location-then-grade hierarchy | Decides in steps: fracture or not, then where (neck, pertrochanteric, subtrochanteric), then the grade at that place; the step probabilities are multiplied | .823 |
| 7 | Shared grade trunk | One small shared network judges "mild or severe" for both neck and pertrochanteric fractures | .820 |
| 8 | Logit adjustment | During training, pushes rare classes up by their frequency (Menon et al. 2021) | .806 |

**Should we report them? Yes, briefly, in the supplement or as two lines under the ablation table**, under the heading "Extensions examined". Reasons:
1. They show that MaskGeo-Net's final design was **tested against more complex alternatives**, not chosen blindly.
2. They are genuine negative results that save other researchers time.
3. They were run, and they are in our public repository. Leaving them out would look like hiding results.

**What to write:** *"Three extensions of the first design (a location-then-grade hierarchy, a shared grade trunk and logit adjustment) each lowered out-of-fold macro-F1 (.823, .820, .806 versus .838) and were not kept."*

---

## 7. Tables: best value in bold and rows sorted by rank (done)

Done for **every results table**:
- `results/analysis/P_full_tables/tables.md` (rebuilt by `scripts/paper_full_tables.py`):
  - **Tables A, B1, B2** (out of fold, test one model, test ensemble): ranked by macro-F1, best first, with a Rank column; the best value of each column in **bold**.
  - **Table C** (per class): ranked by macro-F1; bold = the best F1 of each class.
  - **Table D** (error types): ranked by errors, fewest first; bold = fewest.
  - **Table E** (ablation): build-up order kept (it is a sequence), best value in bold.
- `results/analysis/P_fracatlas_table/fracatlas_table.md` (rebuilt by `scripts/fracatlas_table.py`): ranked by AUC, best value in bold.
- **Report 25** tables replaced with these ranked, bold versions (sections 2.6, 13.2, 15.2, 18.1–18.4).

Two things become visible in the ranked tables, and the paper must handle them honestly:
1. **Out of fold:** MaskGeo-Net seeds rank 1st, 4th and 7th; the backbone ranks 5th. The mean ± SD row is the fair summary.
2. **On the test set:** SegFormer-B2 ranks first as one model, and the retrained YOLOv8 ranks first as an ensemble (report 25, section 13.2).

**In the paper itself**, journals prefer bold for the best value (red is often lost in print), so we will use bold, and the table note will say so.

---

## 8. Figures to the standard of an SCI journal

### 8.1 What journals require (artwork guidelines)
- **File types:** vector PDF, EPS or SVG for diagrams and charts; TIFF for images.
- **Resolution:** at least 300 dpi for photographs and x-rays, and 600–1,200 dpi for line art if it is not vector. Springer, the publisher of the base article's journal, asks for 1,200 dpi line art, 300 dpi halftones and 600 dpi combinations. Elsevier asks for 1,000, 300 and 500.
- **Size:** made at the final printed width: single column about 84–90 mm, double column about 170–180 mm.
- **Text:** fonts embedded, 7–9 pt at the final size, the same font in every figure.
- **Colour:** must work in greyscale and for colour-blind readers, and must not carry meaning by colour alone (use labels or patterns too).

### 8.2 The plan for each figure

| # | Figure | Tool | Status |
|---|---|---|---|
| 1 | **Architecture** | **draw.io** (diagrams.net), exported as vector PDF | **Editable draft ready:** `figures/drawio/maskgeo_net_architecture.drawio`. Open it at app.diagrams.net (File → Open from device) and edit text, colours or layout. Export with File → Export as → PDF, or SVG |
| 2 | Region geometry on a real predicted outline | Kaggle figures run, then matplotlib (vector) | Planned |
| 3 | Example overlays: x-ray, true outline, predicted outline, decided class; correct cases and typical errors | Kaggle figures run | Planned |
| 4 | Grad-CAM, MaskGeo-Net beside the backbone, with "share of heat inside the outline" | Kaggle figures run | Planned |
| 5 | Forest plot of paired differences (report 25, figure 9) | matplotlib, vector PDF at 174 mm | Draft done; restyle to journal size |
| 6 | Deletion test: one real example and the bars | Kaggle figures run plus matplotlib | Bars done; example planned |
| 7 | Confusion matrices: MaskGeo-Net and the article's method | matplotlib from saved predictions | Planned |
| 8 | ROC curves, all models | matplotlib from saved predictions | Planned |
| 9 | Outline-size shift | matplotlib, vector | Draft done; restyle |

The images in `figures/explainer/` were made to **explain** the method to you; they are drafts, not final artwork. Once you choose the journal, I will redo every chart as a vector PDF at the journal's exact width and font size, and you can polish the architecture in draw.io.

---

## 9. The push round: what we try, why, and the rule fixed in advance

> **Results (10 December 2026, report 27):** three of the four candidates were run; none passes the rule below, so MaskGeo-Net stays unchanged. The 100-epoch candidate has no results yet.

### 9.1 What has already been tried (so we do not repeat it)
Eleven methods have been trained and judged against the backbone since 28 November; none was significantly better:
- segment-and-zoom (full-resolution crop);
- a larger input (fold 0 only);
- a larger encoder, ConvNeXt-S (fold 0 only);
- the Boundary-Guided Consensus Network;
- the Fracture-Aware Multi-Task YOLO;
- the Weak-Spot-Targeted Fracture Network;
- DINOv3 and RAD-DINO encoders;
- peer distillation;
- self-distillation with outline debiasing;
- wrist-fracture pre-training;
- the reference-bank and other-hip comparisons;
- the hierarchy, shared trunk and logit adjustment.

### 9.2 Why the room above the backbone is small (the honest part)
1. **Averaging 20 of our trained networks** gives out-of-fold macro-F1 .842, only +.016 over the backbone, and not significant (p = .089; report 16). A single new model must beat what 20 networks together did not.
2. **79 of the backbone's 121 errors are made by at least 22 of our 28 runs** (report 18). These are mostly grades that every network disagrees with.
3. **Radiologists themselves disagree on these grades.** Pairwise agreement on the four Garden types between six surgeons was κ .28–.73, average .49 (Cazzato et al. 2022). Between eight readers on x-rays it was κ .18–.43 (BMC Surgery 2022, "Does Garden type I incomplete femoral neck fracture really exist in older adults?"). On the three-group version (I+II, III, IV), agreement was .76–.90. Part of our "errors" are therefore label noise, which no model can learn away.
4. **To be significant against the backbone**, a gain of about **+.025 macro-F1** is needed. The 95% interval of the seed-2026 difference was ±.024.

So the realistic odds are about **1 in 10 for each candidate**, and roughly **1 in 5 that the round gives a confirmed win**. The round is still worth running because it is cheap, it runs in parallel, and two candidates target something no earlier method targeted: **how the outline is read**.

### 9.3 The four candidates
All four are MaskGeo-Net seed 2026, with five folds and the same folds, and differ in **one** thing only. The code was checked on the CPU, end to end, and **MaskGeo-Net itself is unchanged bit for bit** (same weights and outputs as the merged code, checked today).

| # | Kaggle run | What changes | Why it might help (the weak spot it targets) | Origin in the literature | Expected time |
|---|---|---|---|---|---|
| 1 | `A3A_attention_pool` | **Mask-guided attention pooling.** Module 1 today averages the features inside the outline into **one** summary. The candidate adds **4 learned "queries"** that each look inside the outline (soft masked attention), so the head gets several region summaries, for example the fracture line, a displaced fragment and the cortex. About 0.2 million extra weights | Grade errors (60 of 116): displacement and instability are local details; one average can blur them | Masked attention of Mask2Former (Cheng et al. 2022), used for lesion-level classification in the Pixel-Lesion-Patient Network (2023, liver CT). Not used for fracture grading in anything we found | about 2.5 h |
| 2 | `A3S_shape_encoder` | **Outline-shape encoder.** Module 2 today measures the outline with 8 fixed numbers. The candidate adds a small network that reads the outline **itself** (at 1/4 size, with position channels) and learns 64 more shape numbers, for example two separate pieces, a jagged border or a gap. About 70,000 extra weights | Grade errors where the outline has the right size but the wrong pattern (report 18: misgraded femurs had the outline size of the other grade, so size alone is not enough) | Learned shape descriptors from masks (CoordConv, Liu et al. 2018, for position); an extension of our own differentiable geometry | about 2.5 h |
| 3 | `A3_geometry_e100` | **100 epochs** instead of 60 (cosine schedule and teacher forcing stretched in proportion) | Your question in section 2; tests whether a longer schedule helps | Standard practice (the article used 100) | about 4 h |
| 4 | `A3_geometry_1152` | **768 × 1152 input** instead of 512 × 768 | Your question in section 1; sharper outlines may help the geometry more than they helped the backbone | Resolution studies (section 1.3) | about 5.5 h |

**Total: about 14.5 GPU hours**, about half of a usual weekly Kaggle allowance. All four can be launched at once, as in Step 51.

**Considered and not chosen:**
- weight averaging during training (EMA), which is known to help with noisy labels (Morales-Brotons et al. 2024). It changes the training recipe, so it would also require retraining the baselines, and it is not a contribution of the method;
- test-time flipping, which applies to every model equally, so it gives no relative gain;
- a larger encoder, which already failed on fold 0;
- another pre-training source, which already failed with wrist fractures.

### 9.4 The pass rule, fixed before any run

**Stage 1, the screen** (one seed, 2026; five folds; out of fold; 1,043 femurs). A candidate **passes** only if **all four** hold:
1. **macro-F1 ≥ .850.** That is +.025 over the backbone's .825: the size of gain that can be significant. It is also +.012 over MaskGeo-Net's own seed 2026, which is more than one seed-to-seed SD (.008);
2. **the paired randomisation test against the backbone** (5,000 swaps of whole x-rays) gives **p < .05** for macro-F1;
3. **6-class accuracy ≥ 88.4%** (the backbone's), so that macro-F1 does not rise at accuracy's expense;
4. **Dice (all fractures) ≥ .767** (the backbone's .777 minus .010), so that segmentation is not damaged.

**Stage 2, the confirmation** (only for candidates that pass stage 1; at most the best two):
1. two more seeds (3026 and 4026), with the deletion and oracle tests;
2. **if the candidate changes the recipe** (candidates 3 and 4), the backbone and SegFormer-B2 are retrained **with the same recipe** (seed 2026), and the comparison is made against those;
3. **the final claim uses the rule of report 22, unchanged:** significantly better after Holm correction across the ten baselines **in at least 2 of 3 seeds**, against the backbone and SegFormer-B2, on macro-F1.

**What happens next:**
- **A candidate passes stage 2:** it becomes MaskGeo-Net (the module is added to the method), and every table, figure and statistic is rebuilt.
- **None passes stage 1 or stage 2:** the current MaskGeo-Net stays, and the candidates are reported in the supplement as "extensions examined". This is what you asked for: try, and if it fails, continue with the current idea.
- **Stop rule:** at most **two** push rounds. A second round happens only if a round-1 candidate gets close (macro-F1 ≥ .840), and then it targets what that candidate improved.

**Why four candidates do not "cheat" the statistics:** screening four candidates raises the chance that one passes stage 1 by luck. Stage 2 removes that luck: it needs **two new seeds** to agree, under the rule of report 22.

### 9.5 What you do to launch (after merging the pull request)
1. In the Kaggle launcher notebook, set `BRANCH = "main"` and `RUN` to each of the four names in turn: `A3A_attention_pool`, `A3S_shape_encoder`, `A3_geometry_e100` and `A3_geometry_1152`.
2. For each one: Save Version → Save & Run All (Commit). The four can run at the same time. Only the usual dataset input is needed; FracAtlas is not needed for the screen.
3. When they finish, put the four result zips in `results\_inbox\` on your PC, as usual. I file them, apply the rule above, and report.

---

## 10. Sources
- González G, et al. *Insights into Imaging* 2025;16:86 (the base article; training details summarised in our report 01, sections 1.6–1.9).
- Sabottke CF, Spieler BM. The effect of image resolution on deep learning in radiography. *Radiology: Artificial Intelligence* 2020;2(1):e190015. https://pmc.ncbi.nlm.nih.gov/articles/PMC8017385
- Wollek A, et al. Higher chest x-ray resolution improves classification performance. arXiv 2306.06051 (2023). https://arxiv.org/abs/2306.06051
- Cazzato G, et al. Femoral neck fracture: the reliability of radiologic classifications. *BMC Musculoskeletal Disorders* 2022. https://pmc.ncbi.nlm.nih.gov/articles/PMC8787877/
- Does Garden type I incomplete femoral neck fracture really exist in older adults? *BMC Surgery* 2022 (doi 10.1186/s12893-022-01722-9). https://link.springer.com/article/10.1186/s12893-022-01722-9
- Cheng B, et al. Masked-attention mask transformer for universal image segmentation (Mask2Former). CVPR 2022.
- Liver tumor screening and diagnosis in CT with pixel-lesion-patient network. MICCAI 2023 (arXiv 2307.08268). https://arxiv.org/abs/2307.08268
- Liu R, et al. An intriguing failing of convolutional neural networks and the CoordConv solution. NeurIPS 2018.
- Morales-Brotons D, Vogels T, Hendrikx H. Exponential moving average of weights in deep learning: dynamics and benefits. *Transactions on Machine Learning Research* 2024 (arXiv 2411.18704). https://arxiv.org/abs/2411.18704
- Menon AK, et al. Long-tail learning via logit adjustment. ICLR 2021.
- Springer Nature artwork guidelines and Elsevier artwork guidelines (figure formats and resolution; check the chosen journal's own page before submission).
- Our reports: 01 (article and dataset), 05 (training recipe and batch), 11 (resolution and segment-and-zoom screens), 16 (20-network average), 18 (systematic errors), 22 (evaluation rule), 25 (explanations).
