# 14. Research for a new direction after the Dice attempt

Date: 2026-12-03. Written after the Boundary-Guided Consensus Network failed its pass rule (`Analysis/13` section 14). The person chose "Research a new direction first". No training is started until the person picks a direction.

---

## Short answer

1. **On these outlines, Dice cannot be raised by a better network.** On our own predictions, the femur explains **78.5%** of the variation in Dice and the network only **0.3%**. That holds across all 24 mask-producing networks we trained. They all fail on the same femurs.
2. **The test set and FracAtlas use different outline styles.** The test outlines of neck fractures are **35–39% smaller** than the training outlines, and our models draw outlines **2.2 to 3.3 times larger** than the FracAtlas ones. No training method can learn a style that is not in its training labels. The literature says the same: networks copy the style of the reader who drew their training labels.
3. **The large differences between models are in fracture detection on unseen hospitals, not in outlines.** On FracAtlas, models trained on the same HUSJA-UA data range from **.30 to .96 specificity**. A method that makes detection robust to a new hospital has real room to beat every baseline.
4. **Recommendation:** a robust hip fracture network for unseen hospitals, built on published single-source domain generalisation methods. Its claim is: it beats all our baselines on the external test, and it is not worse in-domain. A foundation-encoder arm would run in parallel.
   - Estimated chance of passing: about 1 in 2.
   - Main weakness: we have only one external set, FracAtlas (23 fractured and 125 healthy hips, plus about 170 healthy FracAtlas hip images we have never opened, up to two hips each).
5. **The safe alternative** is to write the paper with what we have: the benchmark, the label-limit finding and the explainability results. It makes no claim of beating our baselines.

---

## 1. What our own data says (step by step)

### Step 1: who decides a femur's Dice, the femur or the network?

We took the outline Dice of every fractured femur out of fold (680 femurs) from all 24 networks that draw masks. Those are the seven mask baselines, the second ConvNeXt U-Net run, the SLG-Net chain, the RefFrac variants, the segment-and-zoom network, and both new-method runs. We then split the spread of Dice into a part due to the femur, a part due to the network, and the rest.

| Source of the spread in Dice | Share |
|---|---|
| **The femur** (some femurs are hard for every network) | **78.5%** |
| **The network** (some networks are better overall) | **0.3%** |
| The rest (a network does better on some femurs than others) | 21.2% |

Supporting numbers:
- The ConvNeXt U-Net and its identical retraining agree femur by femur with correlation .89. With the full new method it is .91, and with SegFormer-B2 it is .75.
- The average network scores .774. If we could pick the best network for each femur, the score would be .853. That choice cannot be made without the answer, so it is not a usable method.
- 54 femurs (7.9%) score below .6 averaged over all 24 networks, and 214 score at least .85.

**Meaning:** the outline that the reader drew for that femur sets the Dice, not the network. This is why seven different approaches all landed between .770 and .784.

### Step 2: are the training and test outlines drawn the same way?

The median size of the reference outline, in pixels of the 1024 × 1536 image:

| Class | Training outlines | Test outlines | Test ÷ training | What our model draws on the test set |
|---|---|---|---|---|
| Neck, Garden I-II | 46.0k | 29.8k | **0.65** | 50.0k |
| Neck, Garden III-IV | 75.6k | 45.8k | **0.61** | 78.5k |
| Pertrochanteric, Evans I-II | 85.5k | 88.8k | 1.04 | 86.7k |
| Pertrochanteric, Evans III-V | 135.3k | 120.1k | 0.89 | 136.6k |
| Subtrochanteric | 126.2k | 150.0k | 1.19 | 122.3k |

**Meaning:** on neck fractures, the committee that reviewed the test outlines drew them about a third smaller. Our models draw the training size. This is the whole test-set loss on neck fractures. It cannot be learnt from the training labels, and fitting it on the test set would be cheating.

### Step 3: what happens on another hospital (FracAtlas, already filed)

| | Result |
|---|---|
| Outline Dice on the 23 fractured hips | .44–.53 for all seven mask networks. The femur again explains 67.5% of the spread and the network 1.3% |
| Size of our outline compared with the FracAtlas outline | **2.2 to 3.3 times** larger (ConvNeXt U-Net 2.9); FracAtlas draws tight outlines around the fracture line |
| **Specificity** at each model's own HUSJA-UA threshold (125 healthy hips) | **.30 to .96**: SLG-Net .30, YOLO .49–.52, ConvNeXt U-Net .57, classifiers .58–.74, SegFormer-B2 .90, ResNet-34 U-Net .95, DeepLabV3+ .96 |
| Sensitivity (23 fractured hips) | .78 to 1.00. The high-specificity segmenters pay with lower sensitivity (.78–.83), so part of the spread is where the threshold falls; the threshold-free AUC still ranges .89–.97 |

**Meaning:** on another hospital, Dice again measures the outline style. But **detection differs a lot between models**. Models trained on the same data, with the same folds, range from .30 to .96 specificity. This is where a method can make a large, provable difference.

---

## 2. What the literature says

### 2.1 Networks copy the reader's style

- Vincent et al., "The worrisome impact of an inter-rater bias on neural network training" (arXiv 2019), and "Impact of individual rater style on deep learning uncertainty in medical imaging segmentation" (arXiv 2021). A network trained on one reader's outlines reproduces that reader's systematic bias (from the titles and abstracts; not read in full).
- Zepf et al., "That Label's Got Style: Handling Label Style Bias for Uncertain Image Segmentation" (ICLR 2023). Different label styles are a separate source of disagreement. A model can only reproduce a style it was trained on, and handling it needs style labels.
- For us, the training set has one reader per image and no reader identity, and the test set has a different style. So a Dice gain against the test outlines is limited by the labels, not by the method. This agrees with Steps 1 and 2.

### 2.2 Single-source domain generalisation: training on one hospital so that it works on others

| Method | Venue | Idea | Reported gain on unseen domains |
|---|---|---|---|
| Causality-inspired augmentation, with global intensity non-linear augmentation and interventional pseudo-correlation augmentation (Ouyang et al.) | IEEE Transactions on Medical Imaging 2023 | Random shallow conv nets change intensity and texture but keep shape. Blending two such views breaks spurious background cues | Dice +9.0 (CT to MRI, abdomen), +9.0 (cardiac MRI), +13.8 (prostate across centres) over plain training; +1.3 to +5.7 over the best earlier method |
| Random amplitude spectrum synthesis (Qiao et al.) | MICCAI 2024 | Random changes to the Fourier amplitude, stronger at high frequencies, plus random masking and shuffling | Dice +8.2 to +13.7 over plain training; +2.3 to +4.1 over the best earlier domain generalisation method |
| Random frequency filtering (RaffeSDG) | arXiv 2024 | Random filtering in the frequency domain | Same family, same direction (not checked in detail) |

Caveats: these gains are for segmentation across scanners or modalities (CT, MRI, fundus). None of these papers is on fracture radiographs. Our shift is milder in image terms (X-ray to X-ray) but includes a different patient mix and crop. The gain we can expect is smaller than the published numbers.

### 2.3 Fracture models fail on new hospitals

- "Bidirectional Domain Shift Failure in Radiograph Fracture Classification Across Out-of-Distribution Pediatric and Mixed-Age Multi-Region Data" (Applied Sciences 2026). Its title and abstract report that fracture classifiers fail when tested on data from elsewhere (not read in full).
- Our FracAtlas zero-shot test shows the same pattern for hip fractures: the thresholds set on HUSJA-UA do not transfer for most models (Step 3).
- Nobody has published single-source domain generalisation for hip fracture radiographs that we could find. With HUSJA-UA as the source, this would be the first.

### 2.4 Foundation encoders for X-rays

- RAD-DINO (Pérez-García et al., Microsoft Research; arXiv 2401.10815, 2024) is an image-only encoder pretrained on large chest X-ray collections. It is reported to transfer well to new tasks and to be robust.
- Its value for hip radiographs is not shown. It would be an arm of the experiment, not a promise.

### 2.5 A second external dataset

We searched for a second public adult hip fracture set with labels. None was confirmed:
- MTDDH (Scientific Data 2025) has children under 40 months with no fractures, so it is not suitable.
- The CGMH pelvis dataset on Kaggle gives no details on its page.
- PENGWIN 2024 and the Scientific Reports 2026 pelvic benchmark could not be read; they need a second look.

So FracAtlas stays the only external set. About 170 healthy FracAtlas hip images (up to two hips each) have never been opened. They can be added by the same crop rule before any run, which strengthens the specificity test.

---

## 3. The candidate directions

| | Direction | What it claims | Chance of passing | Cost | Fit to the paper goal |
|---|---|---|---|---|---|
| **A (recommended)** | **Robust hip fracture network for unseen hospitals**: the ConvNeXt U-Net trained with causality-inspired augmentation plus random amplitude spectrum synthesis, with settings fixed from the papers | Better external detection than all 10 baselines on FracAtlas (AUC; specificity and balanced accuracy at the HUSJA-UA threshold), and not worse in-domain (Dice within .010, accuracy not significantly lower) | About 1 in 2 | About 1 day of code; one 5-fold Kaggle run (about 4–5 h); one FracAtlas inference job | Beats our baselines (on generalisation), external test is the main result, explainability already in place, standard metrics only |
| **B (arm of A)** | The same, with the RAD-DINO encoder in the U-Net | Same claims | Unknown, likely below A; adds evidence on whether the encoder or the training brings robustness | About 1 extra day and one more run | Same |
| C | Few-shot outline-style adaptation: learn the test outline style from a few test femurs, evaluate on the rest | Higher test Dice on neck fractures | About 1 in 4 | Medium | Weak: it uses part of the test set, which reviewers will question; the neck classes have only 57 test femurs |
| D | Write the paper with what we have | Benchmark of 10 baselines and 7 methods, the label-limit finding, explainability (deletion tests), FracAtlas results | Certain | Low | No "beats our baselines" claim. Novelty: first independent benchmark, plus the label-limit evidence |

### Why A and not another Dice method

- Step 1 shows the network explains 0.3% of the Dice spread. Another architecture or loss is very unlikely to reach +.010.
- Step 3 shows that on detection at a new hospital, networks trained on the same data differ by up to .66 in specificity. There is room, and the method targets it directly.
- It answers a requirement the person set on 2026-11-28: the method must generalise to an external dataset.

### How A would be judged (draft, to be fixed before any run)

1. **External detection:** on FracAtlas, better than every baseline in AUC, or significantly better specificity at the same sensitivity (McNemar, Holm across the 10 baselines).
2. **In-domain non-inferiority:** out-of-fold Dice no more than .010 below the ConvNeXt U-Net, and accuracy not significantly lower than any baseline.
3. **Test set:** test-ensemble accuracy and Dice within the same margins.
4. **The external set is fixed before the run.** The 148 hips already built, plus the healthy hips we have never opened, added by the same crop rule before training starts.

### Risks, stated plainly

- **Small external set.** With 23 fractured hips, sensitivity and Dice differences cannot be proven. The claim must rest on specificity (125 healthy hips now, a few hundred after adding the unopened images) and AUC.
- **One external hospital only.** Reviewers will ask for a second one. The paper must say so, and we keep looking for a second set.
- **FracAtlas has been seen.** We looked at the zero-shot results of our baselines, but no setting was ever tuned on it. A's settings come from the papers, and the never-opened hips are added before the run.

---

## 4. Sources

- [Ouyang et al., Causality-inspired single-source domain generalization for medical image segmentation (arXiv 2111.12525; IEEE TMI 2023, dblp)](https://arxiv.org/abs/2111.12525)
- [Qiao et al., Medical image segmentation via single-source domain generalization with random amplitude spectrum synthesis (MICCAI 2024)](https://papers.miccai.org/miccai-2024/paper/4012_paper.pdf)
- [RaffeSDG: random frequency filtering for single-source domain generalization (arXiv 2405.01228)](https://arxiv.org/abs/2405.01228)
- [Vincent et al., The worrisome impact of an inter-rater bias on neural network training (arXiv 1906.11872)](https://arxiv.org/abs/1906.11872)
- [Vincent et al., Impact of individual rater style on deep learning uncertainty in medical imaging segmentation (arXiv 2105.02197)](https://arxiv.org/abs/2105.02197)
- [Zepf et al., That Label's Got Style (ICLR 2023)](https://arxiv.org/abs/2303.15850)
- [Bidirectional domain shift failure in radiograph fracture classification (Applied Sciences 2026)](https://doi.org/10.3390/app16146853)
- [Pérez-García et al., RAD-DINO: exploring scalable medical image encoders beyond text supervision (arXiv 2401.10815)](https://arxiv.org/abs/2401.10815)
- [MTDDH pelvic X-ray dataset (Scientific Data 2025)](https://www.nature.com/articles/s41597-025-05146-x)
- [Domain generalization for medical image analysis: a survey (arXiv 2402.05035)](https://arxiv.org/abs/2402.05035)

Our own numbers come from the filed per-femur files and are reproduced by `scripts/label_limit_check.py` (output `results/analysis/label_limit/report.txt`). The in-domain numbers are from `per_case_oof.csv` and `per_case_test_ensemble.csv` of each run. The external numbers are from `results/N_fracatlas_zero_shot/<model>/per_hip.csv`.
