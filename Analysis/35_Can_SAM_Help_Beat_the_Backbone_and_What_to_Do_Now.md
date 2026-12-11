# Report 35: can SAM or another frontier segmentation model help MaskGeo-Net beat its backbone on HUSJA-UA, and what to do now

**Date:** 11 December 2026 · **Step:** 63
**Your questions (11 December, 16:46):**
- What are the results of the two SegFormer runs on our main dataset?
- We must beat the backbone on the main dataset, not only on the generalisation dataset. What should we do now?
- Can we use SAM or another frontier segmentation model, how, and how do we make it novel?
- For SCI JCR Q2–Q4 we need a novel method with state-of-the-art results.

---

## 0. The short answer, in plain words

1. **On the main dataset, both SegFormer runs were worse than the backbone.**
   - MaskGeo-Net on SegFormer-B2: .791.
   - SegFormer-B2 with a plain head: .805.
   - Our ConvNeXt backbone: .825.
   - MaskGeo-Net on ConvNeXt: .838, all seed 2026.
2. **SAM cannot make MaskGeo-Net significantly better than its backbone on HUSJA-UA, and we can prove that from tests we have already run.** SAM, MedSAM and SAM 2 are segmentation models: all they can give MaskGeo-Net is a better fracture outline. We have already given MaskGeo-Net the **perfect outline**, the one drawn by the dataset's own annotators (the "oracle test"). No model, SAM included, can draw a better one. With the perfect outline, MaskGeo-Net reaches .845, .834 and .837 in the three seeds. To be significantly better than its backbone it needs .850, .847 and .845. So **even a perfect segmenter falls short in all three seeds.** SAM would be spending GPU hours to reach, at best, a result we already know is not enough.
3. **SAM as a feature extractor (encoder) is also unlikely to help.**
   - A comparison of natural-image foundation models on medical classification found that only DINOv2 beat ImageNet pretraining consistently. SAM did not ([Huix et al. 2023](https://arxiv.org/abs/2310.19522)).
   - We have already tried two foundation encoders: RAD-DINO, which was trained on chest x-rays, and DINOv3. Both were **significantly worse** than our backbone (.784 and .760, report 17).
4. **Why nothing moves the in-domain number.** 62 femurs are wrong in at least 90% of all our 38 strong networks, MaskGeo-Net and the backbone alike.
   - They are the decisions that specialists themselves disagree on from a single front (AP) view: Garden I-II against III-IV, stable against unstable Evans types.
   - Reader agreement for Garden on AP views is only kappa .03–.56.
   - The best recent Garden study needed AP **and lateral** views plus **CT-confirmed labels** to reach 89.6% on the simpler two-class question ([Yang et al., Scientific Reports 2025](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12708817/)).

   HUSJA-UA has AP views only, and no CT. That limit belongs to the data, not to MaskGeo-Net.
5. **What we already have on the main dataset is publishable, and it is what Q2–Q4 papers normally report.**
   - **State of the art:** MaskGeo-Net is significantly better than the published method on this dataset (the base article's YOLOv8, +.084 macro-F1, every seed) and than 4 other baselines.
   - **Against the backbone:** it is ahead on the mean of every classification measure, and ahead on the **test set in all 3 seeds**. It is not significantly ahead, and the paper says so honestly.
   - **Plus significant advantages:** region dependence (deletion test) and an unseen hospital (FracAtlas).
6. **My recommendation: stop pushing, and write the paper.** Section 5 lists the honest claims. If you still want a SAM run, section 4 gives the one design worth trying, its novelty and a pass rule fixed now, with odds of about 1 in 20.

---

## 1. Step 1: the two SegFormer runs on the main dataset (HUSJA-UA, 1,043 training femurs, out of fold, seed 2026)

Rows are ranked by macro-F1, and the best value in each column is in bold.

| Model | Macro-F1 | Accuracy | Balanced accuracy | Garden I-II recall | Dice |
|---|---|---|---|---|---|
| MaskGeo-Net (ConvNeXt), the proposed model | **.838** | **88.9%** | **.825** | **.684** | **.777** |
| ConvNeXt U-Net, our backbone | .825 | 88.4% | .804 | .544 | **.777** |
| SegFormer-B2 (original) | .817 | 87.9% | .810 | .579 | .766 |
| SegFormer-B2 with plain head (new) | .805 | 86.8% | .797 | .579 | .764 |
| MaskGeo-Net on SegFormer-B2 (new) | .791 | 86.2% | .775 | .526 | .765 |

On the main dataset, the SegFormer trunk made MaskGeo-Net worse, not better (report 34).

---

## 2. Step 2: what SAM, SAM 2, MedSAM and MedSAM2 are, in plain words

| Model | What it does | Trained on | What it needs at use time |
|---|---|---|---|
| SAM (Meta, 2023) | Cuts out the object you point at | 11 million natural photos | A prompt: a click or a box around the object |
| SAM 2 (Meta, 2024) | SAM for images and videos | Photos and videos | A prompt |
| MedSAM ([Ma et al., Nature Communications 2024](https://www.nature.com/articles/s41467-024-44824-z.pdf)) | SAM retrained for medicine | 1.57 million medical image-mask pairs, 10 modalities including x-ray | A **box** around the target |
| MedSAM2 ([Ma et al. 2025](https://arxiv.org/html/2504.03600v1)) | SAM 2 for 3D scans and medical video | CT, MRI, PET, ultrasound, endoscopy (no plain x-ray) | A box |

**Three facts that matter for us.**
1. **They are segmenters, not classifiers.** None of them knows what Garden or Evans grades are. They outline a region; they do not grade it.
2. **They need a prompt.** At test time nobody draws a box for them, so the box must come from another model. In our case that is MaskGeo-Net's own predicted mask.
3. **Thin, faint targets such as fracture lines are their weak point.** They do best on whole organs with clear edges. A fracture region is drawn differently by each annotator (report 14: the outline style explains 78.5% of the Dice variation, and the network only 0.3%).

---

## 3. Step 3: why SAM cannot reach significance on HUSJA-UA (measured)

### 3.1 The perfect-outline test is the upper limit for any segmenter

MaskGeo-Net makes its decision from the predicted fracture outline (region pooling and geometry). The **oracle test** replaces the predicted outline with the true outline drawn by the annotators. This is the best outline any model could ever produce, SAM included.

| Seed | MaskGeo-Net, own outline | MaskGeo-Net, **perfect** outline | Backbone | Needed for significance (backbone + .025) | Perfect outline enough? |
|---|---|---|---|---|---|
| 2026 | .838 | .845 | .825 | .850 | **no** |
| 3026 | .821 | .834 | .822 | .847 | **no** |
| 4026 | .827 | .837 | .820 | .845 | **no** |

**Reading.** A better outline adds at most +.007 to +.013. The gap to significance is +.012 to +.026. Even a perfect segmenter cannot close it in any seed. SAM can only approach the perfect outline, never exceed it, so a SAM-based MaskGeo-Net cannot pass. This was measured on our own models, not guessed.

### 3.2 SAM as the encoder

- **Literature.** Among natural-image foundation models (SAM, SEEM, DINOv2, BLIP, OpenCLIP), only DINOv2 consistently beat ImageNet pretraining on medical classification ([Huix et al. 2023](https://arxiv.org/abs/2310.19522)). Newer work uses SAM's frozen encoder only to point a standard classifier at a region ([Gu et al. 2025](https://arxiv.org/abs/2505.06217v1)). That is the same thing MaskGeo-Net's region pooling already does.
- **Our own tests.**

  | Encoder | Pretraining | Macro-F1 |
  |---|---|---|
  | ConvNeXt-Tiny (backbone) | ImageNet | **.825** |
  | RAD-DINO | chest x-rays | .784 (significantly lower) |
  | DINOv3 | natural images | .760 (significantly lower) |

  SAM's ViT-B encoder also needs 1024 × 1024 input and is about 3 times larger than ConvNeXt-Tiny. On our 1,043 femurs, the evidence points to the same result.

### 3.3 The 62 shared errors

| Type of the 62 femurs that at least 90% of networks get wrong | Femurs |
|---|---|
| Evans stable against unstable | 22 |
| Neck against pertrochanteric | 17 |
| No fracture against fracture | 10 |
| Garden I-II against III-IV | 9 |
| Subtrochanteric | 4 |

- These are not segmentation failures. They are grade decisions that need a second view or CT.
- Every model we trained keeps 59–62 of them: 55 five-fold runs across CNN and transformer trunks, foundation encoders, fracture pretraining, self-supervised pretraining and noise-robust training.
- Fixing all the non-shared errors and taking a vote of all 38 networks still gives only .844 (report 30).

---

## 4. Step 4: if you still want SAM, the one design worth trying

**Name (working):** MaskGeo-Net with self-prompted MedSAM refinement.

**Modules, in plain words.**
1. **MaskGeo-Net draws a first fracture mask**, exactly as now.
2. **Self-prompt.** A box is drawn around that mask, with a 10% margin. No human box is needed, so this works on new x-rays.
3. **MedSAM refines the outline** inside the box. Its encoder is frozen and only its small mask decoder is fine-tuned on our training folds.
4. **Region pooling and geometry are computed from the refined outline**, and the class head decides.

**Novelty.** A segmentation foundation model is placed inside the classification loop and prompted by the classifier's own mask. The grade is then read from the foundation-refined region. I found no published fracture-grading work that does this. The closest work uses SAM only for segmentation or for attention maps.

**Pass rule, fixed now (the same as report 30, section 7):**
- out-of-fold macro-F1 at least .850;
- p < .05 against the seed-matched backbone;
- at least +.010 over MaskGeo-Net seed 2026;
- accuracy at least 88.4% and Dice at least .767.

**Honest odds: about 1 in 20.** The perfect-outline test caps the gain at +.007 for seed 2026 (.845 < .850). So it can pass only if MedSAM's outline helps the decision in a way the annotators' outline does not, and nothing we have measured suggests that.

**Cost.**
- About 2 days to build and test. MedSAM weights are public and the image encoder runs at 1024 × 1024.
- About 4–5 hours on Kaggle T4 × 2 per seed.

---

## 5. Step 5: what the paper can honestly claim on the main dataset now

| Claim | Evidence | Strength |
|---|---|---|
| **Beats the published state of the art on HUSJA-UA** (the base article's YOLOv8 method) | +.084 macro-F1, significant in every seed; accuracy +5.1 points | **significant, 3 of 3 seeds** |
| Beats 4 other trained baselines on macro-F1 and 7 of 10 on accuracy | report 29 | **significant, every seed** |
| Ahead of its own backbone on classification (three-seed mean) | macro-F1 .829 against .822; balanced accuracy .815 against .804; Garden I-II recall .637 against .585 | numerically higher, not significant |
| Ahead of its own backbone on the HUSJA-UA test set | single model .782, .788, .797 against .776, .761, .758 | **higher in 3 of 3 seeds**, not tested (16 Garden I-II femurs) |
| Decision depends on the fracture region (explainability) | deletion test +15.3, +19.0 (ConvNeXt), +16.0 (SegFormer) points | **significant** |
| Fewer false alarms in an unseen hospital | FracAtlas, 3 of 4 seed-matched pairs | **significant**, secondary |
| Equal segmentation quality | Dice .773 against .778 | comparable |

**How Q2–Q4 papers are judged.** Reviewers ask that a new method:
- beats the **published** state of the art on the dataset (we do, significantly);
- has an ablation of its parts (we have it: MaskGeo-Net without region pooling, report 23);
- explains its decisions (we do, measured).

Most published papers do not test significance against their own backbone at all. They report the mean. We report it honestly and add significance where it exists. That is stronger than most papers, not weaker.

---

## 6. What to do now

1. **Recommended:** write the paper with the claims of section 5. The first steps are the journal list, the figures run on Kaggle (overlays, Grad-CAM, deletion example), and the manuscript.
2. **If you want one more try first:** the SAM design of section 4, with its pass rule and odds as above.

Sources:
- [Huix et al. 2023, natural-image foundation models for medical classification](https://arxiv.org/abs/2310.19522)
- [Gu et al. 2025, adapting a segmentation foundation model for medical image classification](https://arxiv.org/abs/2505.06217v1)
- [Ma et al. 2024, MedSAM, Nature Communications](https://www.nature.com/articles/s41467-024-44824-z.pdf)
- [Ma et al. 2025, MedSAM2](https://arxiv.org/html/2504.03600v1)
- [Yang et al. 2025, Garden classification, Scientific Reports](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12708817/)
- [Zero-shot evaluation of SAM in 2D medical imaging](https://arxiv.org/pdf/2305.00109)
- [MedicoSAM](https://arxiv.org/pdf/2501.11734)
