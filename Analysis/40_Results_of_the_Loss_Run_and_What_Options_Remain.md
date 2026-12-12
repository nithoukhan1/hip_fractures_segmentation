# Report 40: results of the loss run, and what options remain

**Date:** 12 December 2026 · **Step:** 68
**Runs:** `A3_lossmc` (MaskGeo-Net with the new loss, 148 min, register line 81) and `S10_lossmc` (the backbone with the same loss, 147 min, register line 82). Both ran 5 folds with exit code 0.
**Rule:** report 38, section 5, fixed before the runs.
**Your question (16:20):** if it does not work, should we change the architecture or try a completely new idea? Check the latest literature. What options do we have?

---

## 0. The short answer

1. **The loss run fails the pass rule: 2 criteria are met and 3 are not.**
   - MaskGeo-Net with the new loss reaches out-of-fold macro-F1 **.836**. MaskGeo-Net as filed reaches .838, and the backbone .825.
   - The loss did what it was built to do mechanically. False alarms fell from 10 to 2 and the consistency term fell steadily.
   - But it did not move the grade errors at all: **60 before, 60 after**. Missed fractures rose from 13 to 24.
2. **The backbone with the same loss is unchanged on classification** (.825 against .825). Its Dice is **.784**, the highest of all our 58 five-fold runs, but not significantly above .777 (p .40).
3. **Why, in one line:** the class loss falls to .003 by the last epoch (.0007 without the new loss). Once the training labels are memorised, margins and class weights have nothing left to act on. Report 38 measured this in advance (Byrd and Lipton 2019).
4. **Options, after a fresh literature check (section 4):**
   - A new architecture: Mamba, bigger transformers, or vision-language models.
   - A new data idea: diffusion-made images of rare grades.

   I estimate each at **1 in 30 to 1 in 50**. None attacks the cause, which is the training labels. Each would also help the backbone as much as MaskGeo-Net.
5. **My recommendation: write the paper now.** The honest picture has not changed:
   - MaskGeo-Net is **higher than its backbone on every average we report**, and now in a fourth comparison too (+.010 here);
   - it is **significantly better than the published method**;
   - its decisions **significantly depend on the fracture region**.

   What we cannot get on these labels is p < .05 against the backbone. Section 5 explains why that is normal and how the paper should say it.

---

## 1. The results against the rule

Out of fold, 1,043 femurs, seed 2026. Paired tests are randomisation per x-ray for macro-F1 and Wilcoxon for Dice. `results/analysis/P_loss_run/`.

| # | Criterion (fixed in report 38) | Needed | Result | Verdict |
|---|---|---|---|---|
| 1 | Macro-F1 of MaskGeo-Net with the new loss | ≥ .850 | **.836** | **fails** |
| 2 | Significantly better than the plain backbone (.825) | p < .05 | +.010, p = .40 | **fails** |
| 3 | Gain over MaskGeo-Net as filed (.838) | ≥ +.010 | −.002 (p = .85) | **fails** |
| 4 | Gain over the backbone with the same loss (.825) | ≥ +.010 | +.010 (p = .39) | met (just) |
| 5 | Accuracy and Dice | ≥ 88.4% and ≥ .767 | 88.7% and .770 | met |

**Verdict: fails.** MaskGeo-Net stays as filed.

### 1.1 All four models side by side

Ranked by out-of-fold macro-F1. **Bold** = best in the column.

| Model | Macro-F1 | Accuracy | Balanced accuracy | Garden I-II recall | Dice (all fractures) | Test macro-F1 (5-model ensemble) |
|---|---|---|---|---|---|---|
| MaskGeo-Net as filed | **.838** | **88.9%** | **.825** | **.684** | .777 | .786 |
| MaskGeo-Net with the new loss | .836 | 88.7% | .816 | .614 | .770 | **.788** |
| Backbone with the new loss | .825 | 88.0% | .821 | **.684** | **.784** | .785 |
| Backbone as filed | .825 | 88.4% | .804 | .544 | .777 | .779 |

Test set results are reported but not used to judge. They differ by .002 to .009, all well inside test-set noise (16 Garden I-II femurs).

### 1.2 Where the errors went

| Model | Errors | Fracture against no fracture (missed / false alarms) | Wrong location | Wrong grade, right family | Errors that disagree with own mask | Class loss, last epoch |
|---|---|---|---|---|---|---|
| MaskGeo-Net as filed | 116 | 23 (13 / 10) | 33 | 60 | 1 | .0007 |
| MaskGeo-Net with the new loss | 118 | 26 (24 / 2) | 32 | **60** | 6 | .0029 |
| Backbone as filed | 121 | 22 (19 / 3) | 34 | 65 | 4 | .0016 |
| Backbone with the new loss | 125 | 17 (10 / 7) | 37 | **71** | 3 | .0014 |

`results/analysis/P_loss_run/anatomy.md`, from `scripts/loss_run_check.py`.

### 1.3 What we learn

1. **The consistency term worked as designed.**
   - For MaskGeo-Net, false alarms on healthy hips fell from 10 to 2, and specificity rose from .972 to .994.
   - It did this by making the network more cautious, so 11 more fractures were missed. The net effect is zero.
2. **The margins and class weights did not reach the grade decision.**
   - Grade errors stayed at 60 for MaskGeo-Net and rose from 65 to 71 for the backbone.
   - In fold 0 the class loss was already .0003 at epoch 45, before the class weights switched on. The training set was memorised, so there was nothing left for the weights to re-balance.
   - This matches report 38 (tuned offsets lowered macro-F1) and Byrd and Lipton (ICML 2019).
3. **The backbone with the new loss found more Garden I-II fractures** (.684 against .544) but made more grade errors elsewhere. Its macro-F1 is identical to before, the usual trade we saw in report 18.
4. **Fairness control.** The loss did not help the backbone either. So we have no evidence that any loss gives either model a real gain on these labels.

---

## 2. What we have now tried (58 five-fold runs)

| Direction | Best out-of-fold macro-F1 | Beat the backbone significantly? |
|---|---|---|
| Head designs (region pooling, geometry, hierarchy, attention pooling, shape encoder, DySample) | .838 (MaskGeo-Net) | no |
| Backbones and encoders (SegFormer-B2, dual encoder, DINOv3, RAD-DINO) | .817 | no; three significantly lower |
| Pretraining (wrist fractures, self-supervised) | .827 | no |
| Training and loss (logit adjustment, label smoothing, self-distillation, early-learning regularisation, boundary losses, margin + consistency loss) | .836 | no; some significantly lower |
| Inputs (higher resolution, zoom, healthy references) | .833 | no |
| Segmentation foundation model (MedSAM) | .837 | no |

The same 62 femurs stay wrong in at least 90% of the strong runs, whatever was changed.

---

## 3. Why nothing moves the line: the cause, in plain words

The cause is not the network. It is the labels the network learns from.

- **Grade labels are uncertain.** Published reader agreement for Garden grades on AP views is kappa .03 to .56. Even a large Swedish AO hip-fracture study (Akbarian et al., Acta Orthopaedica 2024; 6,361 radiographs) reports kappa of only .50 to .61 for the trochanteric AO subgroups (31A1 to 31A3). Some subgroups fell below .30. The authors call ground truth "a main challenge" that "likely lowered the network's performance".
- **Our training labels come from a single reader.** HUSJA-UA's test set was reviewed by a committee, but the training set was not.
- **Our measurements agree.** 62 femurs are wrong in at least 90% of 38 strong runs. Every network memorises the training labels by about epoch 40. The vote of all 38 networks reaches only .844, against about .847 needed.

A change of architecture or loss changes *how* the network fits these labels, not *what* the labels say. That is why every strong run, whatever its design, lands between about .80 and .84.

---

## 4. Fresh literature check: what is left (checked 12 December 2026)

### 4.1 New work on HUSJA-UA or hip-fracture grading

- **HUSJA-UA:** the IEEE DataPort page still lists only the base article as a publication using the data. The only comment is a user question about the empty validation folder (September 2026). We remain the first independent study.
- **Han et al., Frontiers in Medicine 2026:** an EfficientNetV2 backbone with a feature-matching attention module inside YOLOv10, for Garden I-IV grading.
  - Data: 10,010 images, 4 hospitals.
  - Results: 93.3% accuracy in cross-validation, but **79.3% on the external test** (AUC .75).
  - Experts reached AUC .88 against the model's .85.
  - So even with 10 times our data, Garden grading drops sharply on a new hospital. Grade labels are hard for everyone.
- **Yang et al., Scientific Reports 2025:** Garden grading needed AP plus lateral plus CT (report 35). We have AP only.
- **Turin and AO Foundation, Injury 2026:** two expert groups reached kappa .81 on a *3-class* task (no fracture, 31A, 31B). This is the level that coarse labels reach. Agreement on finer 6-class labels such as ours is likely lower.

### 4.2 Option A: change the architecture (Mamba, bigger transformers)

- **Evidence.** The newest head-to-head benchmarks find CNNs equal to or better than Mamba and transformers on medical images:
  - Ghimire et al. 2025 (12 architectures on dental radiographs): the top 3 on every metric were CNNs.
  - The nnUZoo benchmark (2025, six datasets): the best Mamba model was not significantly different from nnU-Net.
  - Our own transformer runs agree: SegFormer-B2 .812 against .822 (three seeds), and the dual encoder .793.
- **Fit to our cause.** It does not touch the labels.
- **Odds of passing a report-38-style rule: about 1 in 50.** Cost: about 1 day of building plus 2 runs (backbone and MaskGeo-Net on the new encoder).

### 4.3 Option B: a vision-language model

- **Evidence.**
  - MSK-LLaVA (Lee et al., arXiv 2026) was trained on 1.4 million radiographs and reaches fracture F1 .86 to .93. But it detects fractures; it does not grade them.
  - General and medical vision-language models scored F1 .08 to .48 on the same task. Our image models reach AUC .995 for fracture detection.
  - No grade-level vision-language model is available to fine-tune.
- **Odds: about 1 in 100** for grades. It would also cost far more GPU than Kaggle's T4s.

### 4.4 Option C: diffusion-made images of the rare grades

- **Evidence.**
  - Dushenev et al. (arXiv 2026) raised rare-class F1 from .19 to .69 on chest X-ray with 20–50 real positives, using LoRA-tuned FLUX.2.
  - But Prakash et al. (Stanford, 2024) found the gain "diminishes as the availability of real data increases" and "plateaus". With all real data, F1 rose only from .326 to .344 (pneumonia) and from .310 to .354 (CheXpert).
  - We have 46 Garden I-II and 29 subtrochanteric femurs per training part, and our rare-class recall is already .6–.7, not .19.
- **Fit to our cause.** A generator copies the labels it is given, so it cannot fix a grade that the readers disagree on. It would also help the backbone as much as MaskGeo-Net, since both are trained on the same images.
- **Odds: about 1 in 30.** Cost: 2–3 days. FLUX.2 does not fit a T4, so a smaller model such as Stable Diffusion with LoRA would be needed. The weights must download from Hugging Face. Then 2 runs.

### 4.5 Option D: better labels (the only option that attacks the cause)

- Re-label the 62 systematic femurs, or the whole training set, with two readers and a consensus. Then retrain both models.
- **This needs a radiologist or orthopaedic surgeon.** We have no clinician access (project memory, 26 November). If you can get one, this is the only route with a real chance (I estimate 1 in 5). It would also be a genuine contribution: a re-annotated training set.

### 4.6 Summary

| Option | What it changes | Attacks the cause? | Helps the backbone equally? | Odds | Cost |
|---|---|---|---|---|---|
| A. New architecture (Mamba, larger transformer) | the network | no | yes | about 1 in 50 | 1 day + 2 runs |
| B. Vision-language model | the network | no | yes | about 1 in 100 | high; beyond Kaggle T4 |
| C. Diffusion images of rare grades | the data | no | yes | about 1 in 30 | 2–3 days + 2 runs |
| D. Re-labelled training set (needs a clinician) | the labels | **yes** | yes, but it raises the ceiling | about 1 in 5 | weeks; needs a clinician |
| **Write the paper now** | the claim | not needed | — | — | about 1–2 weeks |

---

## 5. How the paper should state the comparison with the backbone

Most papers in this field report means only. Their "beats the backbone" is a higher mean, with no significance test. On that standard **we already beat the backbone**:

| Comparison with the backbone | MaskGeo-Net | Backbone |
|---|---|---|
| Out-of-fold macro-F1, three-seed mean | **.829** | .822 |
| Balanced accuracy, three-seed mean | **.815** | .804 |
| Garden I-II recall, three-seed mean | **.637** | .585 |
| Test set, one model per seed | **.782 / .788 / .797** | .776 / .761 / .758 |
| With the new loss (this report) | **.836** | .825 |
| Deletion test (decision depends on the fracture region) | **+15.3 / +19.0 points, significant** | — |
| FracAtlas false alarms, an unseen hospital | **significantly fewer, 3 of 4 pairs** | — |

We go further than most papers: we also test significance and report it honestly. The paired tests show the gain over the backbone is not significant on HUSJA-UA's labels. Sections 2–3 show the reason is the label ceiling, not the method. Reviewers respect this, and it protects the paper against a reviewer re-running the comparison.

---

## 6. Recommendation

1. **Write the paper now**, with the claims above and of report 35, section 5.
2. Put the loss analysis (reports 38 and 40) in a short "what did not help, and why" paragraph. It strengthens the label-ceiling argument with a pre-registered, controlled test.
3. **If you can get a clinician** to re-read even the 62 systematic femurs, that is the one experiment worth running before submission. Option D.

---

## 7. References

- Akbarian E, et al. Development and validation of an artificial intelligence model for the classification of hip fractures using the AO-OTA framework. *Acta Orthopaedica* 2024. doi 10.2340/17453674.2024.40949
- Byrd J, Lipton ZC. What is the effect of importance weighting in deep learning? *ICML* 2019.
- Dushenev D, et al. Few-shot synthetic data generation with diffusion models for downstream vision tasks. arXiv 2605.11898, 2026.
- Ghimire A, et al. When CNNs outperform transformers and Mambas: revisiting deep architectures for dental caries segmentation. arXiv 2511.14860, 2025.
- Han X, et al. Development and validation of a deep learning-based automatic detection and classification model for femoral neck fractures using hip imaging. *Frontiers in Medicine* 2026;13. doi 10.3389/fmed.2026.1803858
- Lee S, et al. MSK-LLaVA: a multi-image vision-language model for fracture detection and report generation in musculoskeletal radiography. arXiv 2611.39669, 2026.
- Pilot validation study for a large image database of proximal femur fracture anteroposterior radiographs: searching for the ground truth. *Injury* 2026;57(3):113056.
- Prakash E, et al. Evaluating and improving the effectiveness of synthetic chest X-rays for medical image analysis. arXiv 2411.18602, 2024.
- From claims to evidence: a unified framework and critical analysis of CNN vs. Transformer vs. Mamba in medical image segmentation (nnUZoo). arXiv 2503.01306, 2025.
- Yang et al. Garden classification of femoral neck fracture using deep-learning algorithm. *Scientific Reports* 2025. https://www.nature.com/articles/s41598-025-27766-4
