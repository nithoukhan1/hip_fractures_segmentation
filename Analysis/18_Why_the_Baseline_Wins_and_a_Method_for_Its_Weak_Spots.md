# 18. Why the ConvNeXt U-Net does so well, where it still fails, and a method aimed at those failures (2026-12-06)

**The person's ask (2026-12-06, answering the direction card in words):** try once more for a new in-domain method. Analyse deeply *why* the ConvNeXt U-Net performs so well on HUSJA-UA, find the dataset's own weak spots, and design a novel method that targets them and beats every baseline. Explain every module in plain words, fix the pass rule before any code, and give honest odds.

Evidence script: `scripts/baseline_strength_check.py` → `results/analysis/baseline_strength/report.txt`. It reads only filed out-of-fold files (1,043 femurs, 701 x-rays): the per-femur predictions of the 28 five-fold runs, their thresholds, the ConvNeXt U-Net's training curves, and the released masks' geometry (`EDA/per_image_stats.csv`).

---

## 0. Short answer

1. **The ConvNeXt U-Net is already at the level of the published literature.** It finds fractures almost perfectly (AUC .995), places them almost perfectly (AUC .985 neck against pertrochanteric), and separates Garden I-II from III-IV with AUC .941 from a single front view. A 2025 Scientific Reports study reached .93 (single model) to .95 (ensemble) for the same split using **two** views and CT-checked labels.
2. **What is left is not chance.** Of its 121 out-of-fold errors, **79 are made by at least 22 of our 28 runs** (10 different architectures), and 94 are made with a probability above .9. A second training of the same network repeats 86 of the 121 exactly. This is why ensembles, attention and new encoders all tied: they reduce *random* error, and there is almost none left.
3. **Two measured causes of these systematic errors:**
   - **Memorisation.** The class loss on the training femurs reaches 0.01 by epoch 18 to 23 (of 60). After that the class head has learned every training grade by heart, including the doubtful ones, and gets no more signal.
   - **The outline-size shortcut.** Misgraded femurs have the outline size of the *other* grade (misgraded Garden III-IV: median outline height .182 against .266 when right). For about half of the grade errors, an outline-only model makes the same mistake.
4. **The proposed method, the Self-Distilled, Outline-Debiased ConvNeXt U-Net**, keeps the ConvNeXt U-Net exactly as it is (same layers, same test-time rule) and changes only *how its class head learns*: (1) progressive self-distillation, so it stops memorising doubtful grades; (2) a higher weight for training femurs whose grade contradicts their outline, so it must read the fracture itself rather than its size.
5. **Honest odds: about 1 in 10** to pass Rule A. The ceiling evidence is strong: averaging all 20 mask networks reaches only .842, and even the best possible re-weighting of the ConvNeXt U-Net's own class scores reaches .845. Each module targets the measured cause of the errors that remain, which no earlier method did, but the room is small.

---

## 1. Why the ConvNeXt U-Net does so well

### 1.1 The baseline in plain words (repeated from `Analysis/17` section 2)

One network, one shared "eye", two outputs. Input: one femur crop, 768 × 512 pixels.

```
x-ray crop (768 x 512)
   |
ENCODER  ConvNeXt-Tiny, ImageNet-22k weights (27.8 M parameters): 4 stages, 1/4 -> 1/32 size;
   |     each block = 7x7 depth-wise convolution + LayerNorm + small two-layer perceptron
   |---------------------------------------------.
DECODER  U-Net, 5 up-sampling blocks              CLASS HEAD  average pooling + LayerNorm + dropout
   |     (256, 128, 64, 32, 16 channels),                     + linear -> 6 classes
   |     skip connections bring back fine detail
MASK HEAD  1 channel: fracture or not, per pixel
```

- **Encoder** = the feature extractor. Early stages see edges and cortex lines; the last stage sees which part of the femur and its overall shape.
- **Decoder** = rebuilds a full-size picture; the skip connections pass fine detail across, so the outline is sharp.
- **Two heads, one training.** Loss = cross-entropy (class) + BCE + Dice (mask). Because the heads share the encoder, the mask teaches the encoder *where* the fracture is.
- **Decision.** Fractured if the fracture score is at or above the out-of-fold Youden threshold; the class is then the top fracture class.

### 1.2 What makes it strong (measured)

| Reason | Evidence |
|---|---|
| **The mask task teaches "where"** | The same ConvNeXt-T as a plain classifier (`S06_convnext_tiny`) reaches macro-F1 .784; with the U-Net mask task, .825 (significant, `Analysis` C05). Missed fractures 23 → 19, false alarms 8 → 3, location errors 43 → 34. |
| **Detection and location are almost solved** | Fracture against none: AUC .995. Neck against pertrochanteric: AUC .985. Pertrochanteric against subtrochanteric: AUC .982. The crops are standardised (one femur, same size, fracture near the centre) and the fractures are large (median outline 23,045 pixels at 768 × 512). |
| **The grade is read from the image, not only from the outline size** | Grade AUC of the network: Garden .941, Evans .918. The released outline alone (height or area) reaches only .81 and .80. |
| **ImageNet-22k ConvNeXt features fit this data fast and well** | The same network with DINOv3 weights fitted far slower (fold 0 training class loss .39 at epoch 31 against .006) and was significantly worse (.760; `Analysis/17` section 10). |
| **It is already at the published level for grading** | Garden I-II against III-IV from one front view: AUC .941. Scientific Reports 2025 (1,588 patients, front **and** side views, CT-based labels): .93 for the best single model, .95 for an ensemble. The same paper quotes reader agreement of kappa .03 to .56 for Garden grading on front views. |

So the baseline does well because detection and location are easy for any segmenting network on these standardised crops, and its grading is as good as published grading. What remains is the hard core of grading.

## 2. How it learns: the class head memorises the training grades by epoch ~20

Mean over the 5 folds of the ConvNeXt U-Net's training curve:

| Epoch | 1 | 5 | 10 | 15 | 20 | 30 | 45 | 60 |
|---|---|---|---|---|---|---|---|---|
| Class loss (training femurs) | 1.669 | .524 | .208 | .061 | .016 | .007 | .002 | .002 |
| Mask Dice loss | .906 | .516 | .262 | .192 | .139 | .076 | .045 | .038 |

The class loss falls below .01 at epoch 22, 18, 23, 22 and 20 (folds 0 to 4). From then on every training grade is reproduced with near-certainty, including the doubtful ones. Only the mask keeps improving for the remaining 40 epochs. The consequence is visible out of fold: **94 of the 121 errors are made with a probability above .9.** The network is not unsure on these femurs; it is confidently wrong, the typical sign of memorised labels.

## 3. Where it still fails

### 3.1 Which classes cost macro-F1

| Class | Femurs | Recall | Precision | F1 | Macro-F1 if this class alone reached F1 .90 |
|---|---|---|---|---|---|
| No fracture | 363 | .992 | .950 | .970 | — |
| Neck Garden I-II | 57 (5.5%) | **.544** | .721 | **.620** | **.872** |
| Neck Garden III-IV | 254 | .909 | .902 | .906 | — |
| Pertrochanteric Evans I-II | 134 | .791 | .716 | .752 | .850 |
| Pertrochanteric Evans III-V | 199 | .839 | .884 | .861 | .832 |
| Subtrochanteric | 36 | .750 | .964 | .844 | .835 |

Reaching .845 needs +.020 macro-F1, i.e. +.12 summed over the six class F1 values. Garden I-II is the single biggest lever, then Evans I-II.

**Can a better decision rule alone do it? No.** A per-class bias on the choice of fracture class, fitted on four parts and applied to the fifth, gives .817 (worse). Fitted on all 1,043 femurs (optimistic, impossible in practice) it gives exactly .845. The gain must come from better *scores*, not a better rule. This also explains why logit adjustment (SLG-Net) failed.

### 3.2 The errors are systematic

| How many of the 28 runs also get the femur wrong | ConvNeXt U-Net errors | Of these, most runs give the same wrong answer |
|---|---|---|
| at most 13 (chance errors) | 12 | 0 |
| 14 to 21 | 30 | 0 |
| **22 to 28 (systematic)** | **79** | **61** |

The second ConvNeXt U-Net training (`A1_m0_deletion`) repeats 86 of the 121 errors exactly. This is the core finding: **two thirds of the errors are shared by YOLO, DenseNet, EfficientNet, U-Nets, DeepLabV3+, SegFormer and every ConvNeXt variant we built.** What these 28 runs have in common is not the architecture but the training: the same images, the same hard labels and plain cross-entropy until the labels are memorised. An architecture change cannot touch this; a change in how the grade is learned can.

### 3.3 Which femurs fail

| Factor (fractured femurs, tertiles) | Error rate | p |
|---|---|---|
| Contrast (pixel standard deviation): low / mid / high | .194 / .155 / .172 | .55 |
| Black border share | .194 / .168 / .159 | .59 |
| Sharpness | .216 / .168 / .137 | .08 |
| **Released outline area: small / mid / large** | **.233 / .164 / .123** | **.007** |
| Fracture on the left / right half of the image | .164 / .186 | .51 |
| One-femur / two-femur x-ray | .162 / .186 | .47 |

Image quality and side do not matter. **Small fractures fail twice as often as large ones.**

### 3.4 Grade errors follow the outline size: the "size shortcut"

An outline-only grade model (logistic regression on the released outline's height, area, centre height and distance from the centre line; fitted on four parts, applied to the fifth) grades 75% of femurs correctly (balanced; AUC .81 Garden, .80 Evans). Against the network's grade errors:

| | Network grade errors | The outline also points to the network's wrong grade | Median outline height, right / wrong |
|---|---|---|---|
| Garden (neck) | 23 | **13** | true I-II: .172 / **.211** (too big); true III-IV: .266 / **.182** (too small) |
| Evans (pertrochanteric) | 42 | **22** | true III-V: .376 / **.313** (too small); area .0897 / .0645 |

Femurs graded wrong have the outline size typical of the other grade: a small displaced fracture is called undisplaced, a large undisplaced one is called displaced. The network has partly learned "big region = high grade". The outline is drawn by the radiologist, so this is a property of the *dataset*: on most femurs size and grade agree, so the network is rewarded for using size, and it fails exactly where they disagree.

## 4. The dataset's weak spots and what has been tried against each

| Weak spot | Evidence | Tried before | Result |
|---|---|---|---|
| Small dataset, rare subtle class (Garden I-II, 57 femurs) | Garden I-II F1 .62 | Logit adjustment (SLG-Net), healthy references (RefFrac), geometry (SLG-Net geometry run) | Garden I-II recall rose (.54 → .68-.70), other classes fell; no macro-F1 gain |
| Doubtful grade labels | Reader kappa .03-.56; 79 systematic errors | Uniform label smoothing of the grade, ε .1 (Weak-Spot-Targeted Fracture Network) | Grade errors unchanged (Evans 41 vs 42, Garden 23 vs 23) |
| Fine detail of small fractures | Error .233 in the smallest third | Segment-and-zoom, 1152 × 768, ConvNeXt-S | Ties |
| Shared encoder features | — | DINOv3, RAD-DINO, mutual distillation with SegFormer | Significantly worse |
| Two femurs per x-ray | 334 fractured femurs with a healthy partner | RefFrac own-hip model | No gain; and a pairing shortcut that must be avoided |
| **Memorisation of hard grade labels** | Class loss .01 by epoch ~20; 94 of 121 errors with p > .9 | **Never targeted** (uniform smoothing does not adapt to the femur) | — |
| **Outline-size shortcut** | Misgraded femurs have the other grade's outline size | **Never targeted** | — |

The last two rows are the only measured weak spots that no earlier method has addressed, and they are the ones that explain the *systematic* errors.

## 5. The design: Self-Distilled, Outline-Debiased ConvNeXt U-Net

```
TRAINING ONLY (nothing below changes the network or the test-time rule)

released outline of each training femur ──> outline-only grade model ──> does the outline alone get the grade right?
   (height, area, centre height,              (logistic regression, fitted      yes: weight 1
    distance from centre line)                 out of fold inside the            no ("outline-conflicting"): weight 2
                                               training femurs, by x-ray)                    |
                                                                                             v
x-ray crop ──> ConvNeXt U-Net (unchanged) ──> class probabilities p_t ───> weighted cross-entropy with a soft target
                     |                              |                       target = (1 - a) x label + a x p_(t-1)
                     |                              '── stored per femur ──> p_(t-1) for the next epoch
                     '──> mask ──> BCE + Dice (unchanged)                    a rises 0 -> 0.8 over the 60 epochs

TEST TIME: exactly the ConvNeXt U-Net (same layers, same threshold rule, same mask)
```

### Module 1: progressive self-distillation of the class head (targets memorisation)

- **What it does.** The class target of a training femur is no longer only its hard label. It is a mix: (1 − a) × the label + a × what the network itself predicted for that femur in the previous epoch. The mixing weight a grows linearly from 0 (epoch 0) to 0.8 (epoch 60), as in the original method (PS-KD, Kim et al., ICCV 2021).
- **In plain words.** Early on, the network learns from the radiologist's labels as usual. Later, for femurs where the network has consistently seen something different from the label, the target becomes softer, so it is not forced to memorise that femur at any cost. For femurs it agrees with, the target stays essentially the label. The PS-KD authors show that this rescales the gradients so the network keeps learning from hard examples instead of memorising them.
- **Why it fits this dataset.** The class loss reaches zero by epoch ~20, and 94 of the 121 errors are confidently wrong. Uniform label smoothing (tried before) softens every femur equally; this module softens only where the network and the label keep disagreeing.
- **What it is not.** It is not the offline distillation that leaks labels (`Analysis/17` section 3.2): the "teacher" is the same network on the same training femurs, one epoch earlier. Nothing from held-out femurs is used.

### Module 2: outline-conflict weighting (targets the size shortcut)

- **What it does.** Inside each fold, a small outline-only grade model is fitted on the training femurs' released outlines (four numbers: height, area, centre height, distance from the centre line; one model for neck, one for pertrochanteric; each femur's prediction comes from a model that did not see its x-ray). Training femurs whose grade this model gets wrong are "outline-conflicting" and get **weight 2** in the class loss; all others keep weight 1. Healthy and subtrochanteric femurs keep weight 1.
- **In plain words.** On most femurs, size and grade agree, so the network can get away with using size. The conflicting femurs are the ones where size misleads; giving them double weight makes using size costly, so the network has to read the fracture line, the displacement and the fragments.
- **Where the idea comes from.** "Just Train Twice" (Liu et al., ICML 2021) and "Learning from Failure" (Nam et al., NeurIPS 2020) up-weight the examples that a biased model gets wrong. Our biased model is not a guessed network but a measured cue of this dataset (the outline), and it is fitted only on training femurs, so there is no leakage. We use a mild weight (2, not their 6-100) because about a quarter of the graded femurs conflict and Just Train Twice is known to cost average accuracy at high weights.

### What is unchanged, deliberately

Encoder, decoder, heads, input size, augmentation, optimiser, schedule, epochs, mask loss, threshold rule, test ensemble. Any difference against the ConvNeXt U-Net can therefore only come from the two training modules, which makes the ablation clean and the claim easy to defend.

### What would make the paper novel

1. A measured explanation of why architectural changes tie on this dataset: two thirds of the errors are shared by 28 runs of 10 architectures, and the class head memorises the grades by epoch ~20.
2. The finding that the radiologist's own outline carries a size cue that segmenting networks turn into a grading shortcut, shown by outline-only models.
3. A training method that uses the segmentation outline itself to debias the classification head of a joint segmentation-classification network, combined with self-distillation. We found no fracture-grading paper that does this.

## 6. The honest limit

- The room above the baseline is small. Averaging all 20 mask networks gives .842 (p .089); the best possible re-weighting of the baseline's scores gives .845. A pass needs this single model to beat an ensemble of 20.
- Uniform label smoothing did not move the grade errors at all; self-distillation is adaptive and stronger, but the closest evidence we have is not encouraging.
- Up-weighting conflicting femurs can lower accuracy on the agreeing ones (the known trade-off of Just Train Twice: 4.2 points of average accuracy in its own paper at high weights).
- If the systematic errors are mostly label noise, no method can be "right" on them under these labels.

**Estimate: about 1 in 10** to pass Rule A (the earlier estimates were 1 in 6 to 1 in 20, and all failed). If it fails, the evidence in sections 2 and 3 still stands as a result in itself: on HUSJA-UA the ConvNeXt U-Net sits at the level that the labels allow.

## 7. The rule fixed before any code (2026-12-06)

Rule A as the person chose it for the earlier methods (`Analysis/16` section 9.1), for **one** model, so there is no correction across models.

### 7.1 Rule A (decides pass or fail)

The run is `N6_sdo_full`, the **Self-Distilled, Outline-Debiased ConvNeXt U-Net** (both modules). It passes only if all hold:

1. **Out-of-fold macro-F1 at least .845.**
2. **Better than both ConvNeXt U-Net runs** (`S10_m0_convnext_unet`, `A1_m0_deletion`): the larger of the two paired p-values (randomisation test by x-ray, `scripts/run_stats.py`) is < .05.
3. **Better than every one of the 10 baselines** after Holm across its 11 comparisons (`--family-holm`).
4. **Out-of-fold Dice (missed = 0) at least .767.**
5. **Test set, 5-model ensemble:** 6-class accuracy and macro-F1 not significantly lower than the ConvNeXt U-Net's (p ≥ .05 for "lower").

**If it fails:** we stop and decide together. Nothing is retried with changed settings under this rule.

### 7.2 Secondary (reported, never part of the pass or fail)

- `N6_sdo_sd` (self-distillation only) and `N6_sdo_ow` (outline weights only): the two one-module ablations. They can run in parallel with the main run; they are optional if the weekly GPU quota is short.
- Per-class F1, Garden I-II recall, the number of systematic errors fixed and newly made, the share of grade errors where the outline points to the wrong grade (section 3.4 repeated), and the share of errors with probability > .9.
- Deletion test (explainability), AUC, IoU, HD95, the comparison with YOLOv8s-seg; FracAtlas zero-shot later if it passes.

### 7.3 Fixed settings (no tuning)

ConvNeXt U-Net protocol (`scripts/train_net.py`): `convnext_tiny.fb_in22k_ft_in1k`, input 768 × 512, 60 epochs, batch 16, AdamW (2 × 10⁻⁴, weight decay 0.05), cosine schedule with 2 warm-up epochs, same augmentation, mixed precision, final weights, out-of-fold Youden threshold, 5-model test ensemble, deletion test.

| Setting | Value | Source |
|---|---|---|
| Final self-distillation weight a_T | 0.8, rising linearly with the epoch (a = 0.8 × epoch / 60) | PS-KD default for image classification |
| Past prediction | softmax of the class head in the femur's last training step of the previous epoch (with that step's augmentation and dropout); starts as the one-hot label | PS-KD |
| Outline features | log height, log area, centre height, distance of the centre from the vertical centre line (fractions of the 768 × 512 image) | section 3.4 |
| Outline-only grade model | logistic regression, balanced class weights; neck (Garden I-II vs III-IV) and pertrochanteric (Evans I-II vs III-V) separately; 5 inner folds grouped by x-ray, training femurs of the fold only | section 3.4 |
| Conflict and weight | probability of the true grade < .5 → class-loss weight 2 (1 + 1); otherwise 1; weighted mean over the batch | Just Train Twice idea, mild weight |
| Mask loss, decision | unchanged (BCE + Dice, weight 1; ConvNeXt U-Net rule) | |

**Kaggle:** each run is one session with T4 x2, about 2.5 hours (the ConvNeXt U-Net took 140 minutes; the modules add almost no time). All three together need about 7.5 GPU-hours.

## 8. Code (Step 44, 2026-12-06)

- `src/femurseg/sdonet.py`, `--net sdo:<timm model>:<full|sd|ow>`. The network is built by the same code as the ConvNeXt U-Net (`nets.build_net`), so saved weights load as a ConvNeXt U-Net (FracAtlas script works unchanged). The outline weights are computed per fold from the cached training masks only and written to each fold's meta (`outline_weights`: femurs per grade pair, number conflicting, outline-only accuracy, mean weight).
- `scripts/train_net.py`: the training items carry their position for the self-distillation memory; the training curve logs `sd_ce`, `alpha` and `w_mean`.
- Checks: `tests/test_sdonet.py` (8 unit tests: the network and loss equal the ConvNeXt U-Net's when the modules are off; the soft target, weights and memory; the outline weights find planted conflicting femurs) and `tests/smoke_train_sdonet.py` (pre-flight and a 2-fold CPU run of each of the three runs as named in `kaggle/runs.json`).

## Sources

- Kim K, Ji B, Yoon D, Hwang S. Self-knowledge distillation with progressive refinement of targets. ICCV 2021. https://openaccess.thecvf.com/content/ICCV2021/html/Kim_Self-Knowledge_Distillation_With_Progressive_Refinement_of_Targets_ICCV_2021_paper.html (arXiv 2006.12000)
- Liu EZ, Haghgoo B, Chen AS, et al. Just Train Twice: improving group robustness without training group information. ICML 2021. https://arxiv.org/abs/2107.09044
- Nam J, Cha H, Ahn S, Lee J, Shin J. Learning from failure: training debiased classifier from biased classifier. NeurIPS 2020.
- Garden classification of femoral neck fracture using a deep-learning algorithm. Scientific Reports 2025, doi 10.1038/s41598-025-27766-4. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12708817/
- Development and validation of a deep learning system for the detection of nondisplaced femoral neck fractures. Bioengineering 2025, doi 10.3390/bioengineering12050466. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12108936/
- Boland C, Tsaftaris SA, Dahdouh S. Preventing shortcut learning in medical image analysis through intermediate layer knowledge distillation from specialist teachers. MELBA 2025. https://arxiv.org/abs/2511.17421

## 9. Verdict against Rule A: the Self-Distilled, Outline-Debiased ConvNeXt U-Net fails (2026-12-06)

Runs (code `b6b690f`, 5 folds and the test set, T4 x2, exit code 0): `N6_sdo_full` (register line 56, 150 min), `N6_sdo_sd` (line 57, 138 min), `N6_sdo_ow` (line 58, 146 min). Statistics: `results/analysis/N6_sdo_*_vs_baselines/` (`scripts/run_stats.py`, paired tests by x-ray, Holm across each run's 11 comparisons). What the modules did: `scripts/sdo_check.py` → `results/analysis/N6_sdo_check/report.txt`.

### 9.1 Rule A (section 7.1), the method run `N6_sdo_full`

| Part of Rule A | Required | Self-Distilled, Outline-Debiased ConvNeXt U-Net | Holds? |
|---|---|---|---|
| 1. Out-of-fold macro-F1 | at least .845 | **.809** | No |
| 2. Better than both ConvNeXt U-Net runs (.825, .825) | larger p < .05 for "better" | −.016 against each (p = .24 and .26) | No |
| 3. Better than all 10 baselines after Holm | all 10 | better than YOLOv8s-seg at 1024 and 640, YOLO11s-seg and EfficientNet-B4 (Holm p ≤ .021); level with DenseNet-121, ConvNeXt-T classifier, U-Net, DeepLabV3+, SegFormer and both ConvNeXt U-Net runs | No |
| 4. Out-of-fold Dice (missed = 0) | at least .767 | .774 (−.003 against the ConvNeXt U-Net, p = .12) | Yes |
| 5. Test ensemble not significantly lower | p ≥ .05 | accuracy 85.7% against 86.7% (p = .75); macro-F1 .780 against .779 (p = .97) | Yes |
| **Result** | | | **Fails** |

As fixed in section 7.1, we stop and decide together; nothing is retried with changed settings under this rule.

### 9.2 The two ablations (secondary)

| Run | Out-of-fold macro-F1 | Against the ConvNeXt U-Net | Dice | Test ensemble accuracy, macro-F1 |
|---|---|---|---|---|
| ConvNeXt U-Net (two trainings) | .825, .825 | — | .777, .778 | 86.7%, .779 |
| Both modules (`N6_sdo_full`) | .809 | −.016 (p = .24) | .774 | 85.7%, .780 |
| Self-distillation only (`N6_sdo_sd`) | .819 | −.007 (p = .61) | .776 | 85.2%, .767 |
| Outline weights only (`N6_sdo_ow`) | .817 | −.008 (p = .56) | .776 | 84.8%, .754 |

All three are level with the ConvNeXt U-Net; none is better.

### 9.3 Did the modules do what they were designed to do? No

| Out of fold | ConvNeXt U-Net | 2nd training of it | Both modules | Self-distillation only | Outline weights only |
|---|---|---|---|---|---|
| Errors (of 1,043) | 121 | 122 | 129 | 126 | 123 |
| Grade errors | 65 | 60 | 68 | 69 | 62 |
| Of the 79 systematic errors: fixed | — | 5 | 2 | 2 | 3 |
| New errors on femurs the ConvNeXt U-Net got right | — | 29 | 32 | 25 | 30 |
| Errors made with probability > .9 | 94 | 92 | 89 | 88 | 95 |
| Grade errors where the outline points to the same wrong grade | 35 of 65 | 32 of 60 | 29 of 68 | 36 of 69 | 32 of 62 |
| Training class loss (hard labels), epoch 60 | .0016 | .0022 | .0012 | .0024 | .0008 |

1. **Memorisation was not stopped.** The class loss on the training labels still ends near zero (.0012). The reason is built into self-distillation: once the network has fitted a training femur, its own past prediction *is* the label, so the soft target becomes the hard label again. It slows memorisation in the early epochs; it cannot undo it.
2. **The systematic errors are untouched.** The full method fixed 2 of the 79 errors that at least 22 of our 28 runs make, fewer than simply training the ConvNeXt U-Net a second time (5). It also made 32 new errors, which is the usual run-to-run turnover (29 for the second training).
3. **The confident errors remain.** 89 of 129 errors still have probability > .9.
4. **The size shortcut moved only a little.** With both modules, the outline agrees with the wrong grade in 29 of 68 grade errors instead of 35 of 65. Fewer errors follow the outline size, but the grade errors did not fall (68 against 65): the network made different grade mistakes, not fewer.

### 9.4 What this adds to the evidence

This is the tenth approach to tie the ConvNeXt U-Net, and the first that changed only *how its class head learns*, not *what the network is*. Together with sections 2 and 3:

- the errors that remain are the same for every architecture (10 families), every training change (label smoothing, logit adjustment, self-distillation, re-weighting) and every encoder (ImageNet, DINOv3, RAD-DINO);
- these errors are made with high confidence, and a second training of the same network repeats 86 of the 121;
- averaging all 20 mask networks gives .842 (p = .089), and the best possible re-weighting of the scores gives .845.

On HUSJA-UA the ConvNeXt U-Net sits at the level the released labels allow from one front view. The next direction is the person's decision.
