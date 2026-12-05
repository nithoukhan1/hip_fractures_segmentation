# Analysis 16: A new method designed from the weak spots of every earlier method

**Date:** 2026-12-05 (Step 38). **Asked by the person:** "from each method we found out where the model fails, so we should learn from them and design a new model that hits those weak spots, performs well and achieves our desired results."

**Evidence used:** the 28 five-fold runs filed so far (`results/`), re-read by a new script, `scripts/weak_spot_check.py` → `results/analysis/weak_spots/report.txt`. Also the FracAtlas zero-shot results (`results/N_fracatlas_zero_shot/summary.md`) and the literature in section 8. Nothing new was trained.

---

## Short answer

1. **Seven weak spots explain almost every error.** On the 121 out-of-fold errors of the ConvNeXt U-Net, the most important are:
   - pertrochanteric grade (Evans I-II against III-V): 35%;
   - neck against pertrochanteric location: 21%;
   - Garden I-II against III-IV: 19%;
   - missed fractures: 16%.

   Outside the dataset, the weak spot is false alarms: on FracAtlas the ConvNeXt U-Net calls 54 of 125 healthy hips fractured.
2. **Every earlier method fixed one weak spot and paid for it somewhere else.** Region plus geometry fixed location and Garden I-II, but tripled false alarms. The YOLO head halved missed fractures, but broke Garden I-II. The Boundary-Guided Consensus Network cut missed fractures but lost on the test set. The design in section 5 keeps only the fixes that worked, one module per weak spot, each switched off in its own ablation.
3. **The honest part, which matters most for your goal.** The data put a ceiling on any "significantly better than every baseline" claim:
   - Averaging the probabilities of 20 of our trained networks gives out-of-fold macro-F1 .842. Against the ConvNeXt U-Net's .825 that is +.016, with p = .089: **not significant, even for 20 networks**. A single new network is very unlikely to beat what 20 networks together cannot.
   - 36 femurs are wrong in every one of the 28 runs. For 31 of them, at least 80% of the runs give the same other answer. That looks like a reading disagreement, and the literature agrees: radiologists themselves agree only moderately on these grades (kappa about .3 to .6).
   - FracAtlas has only 23 fractured hips, too few to show that one good model is significantly better than another.
4. **So there are two possible pass rules, and the choice is yours.**
   - **Rule A, superiority**, the same rule as for the YOLO method: significantly better than both ConvNeXt U-Net runs and all baselines out of fold. Chance about **1 in 10**.
   - **Rule B, no trade-off**: never significantly worse than any baseline on any endpoint, in domain and on FracAtlas; at least as good as the ConvNeXt U-Net in domain; significantly better than the ConvNeXt U-Net and the article's YOLO on FracAtlas; and sensitivity and specificity both at least .90 on FracAtlas. **No model we have trained meets Rule B today.** Chance about **1 in 3**.
   - I recommend Rule B. It is the strongest claim these data can support, and it is fixed before the run, so it is not a reframing.

---

## 1. What every earlier method got wrong and what it fixed (out of fold, 1,043 femurs)

From `results/analysis/weak_spots/report.txt`, section 1. "Garden I-II F1" is the F1 of the smallest and weakest class (57 femurs).

| Method (run) | Macro-F1 | Missed fractures | False alarms | Wrong location | Wrong grade | Garden I-II F1 | What it fixed | What it broke |
|---|---|---|---|---|---|---|---|---|
| ConvNeXt U-Net (reference) | .825 | 19 | 3 | 34 | 65 | .62 | best plain model | 54 of 125 false alarms on FracAtlas |
| SLG-Net with region and geometry only (`A3_geometry`) | **.838** | 13 | 10 | 33 | 60 | **.70** | location, Garden I-II, Evans I-II (.79) | false alarms 3 → 10 |
| Full SLG-Net (`A6_slgnet`) | .806 | 19 | 6 | 36 | 75 | .64 | (adds hierarchy, shared grade, logit adjustment) | every extra module lowered macro-F1 (.838 → .806) |
| RefFrac (`R4_refrac`) | .826 | 17 | 7 | 39 | 60 | .69 | Garden I-II | location |
| Segment-and-zoom (`N1_segzoom`) | .833 | 19 | 5 | **32** | 64 | .63 | subtrochanteric (.86), location | test set (.764 against .779) |
| Boundary-Guided Consensus Network (`N2_bgc_full`) | .833 | **12** | 6 | 39 | 63 | .66 | missed fractures | test Dice and neck classes |
| Fracture-Aware Multi-Task YOLO (`N3_fracyolo_predict`) | .724 | 24 (YOLO alone 51) | 8 | 56 | 77 | .31 | YOLO's missed fractures halved | Garden I-II (5 of 57) |

Other facts from the same report:
- Two trainings of the ConvNeXt U-Net averaged give .824 (−.001). Averaging the **same** model brings nothing.
- Averaging one run of each method family gives .841 (+.015, p = .146). Averaging 20 networks gives .842 (+.016, p = .089). A majority vote of all 28 runs gives .839.
- A learned combiner (logistic regression trained out of fold on the saved probabilities) is **worse** than plain averaging: .785 to .799 against .841 (scratch check, Step 38).

**Lessons the design follows:**
1. **Few modules.** Each module must target one measured weak spot. In SLG-Net every module after the second lowered macro-F1, and the YOLO head broke the smallest class.
2. **Different views, fixed equal averaging.** The small gain comes from combining *different* views, not from training the same model twice. A learned combiner overfits.
3. **Protect Dice, don't chase it.** Outline style limits Dice (`Analysis/14`: the femur explains 78.5% of the Dice spread, the network 0.3%). Keep the ConvNeXt U-Net decoder unchanged.
4. **Protect the smallest class.** Garden I-II decides macro-F1, because one class is one sixth of it. Never let a new head override the class the mask-based head gets right.
5. **The decision needs its own evidence.** On FracAtlas the ConvNeXt U-Net ranks hips almost perfectly (AUC .972). At its in-domain threshold, though, it calls 43% of healthy hips fractured. The networks that decide from their own drawn mask keep specificity at .90 to .96.

## 2. Where the remaining room is

From `results/analysis/weak_spots/report.txt`, sections 2 and 3.

- **673 femurs** are right in all 28 runs, **36** in none, and **334** in some. The best-run-per-femur accuracy is .965 (ConvNeXt U-Net: .884), so about 80 femurs are winnable in principle. No single network picks the right run per femur, though; the 20-network average reaches .894.
- **Femurs no run gets right, by class:** Garden I-II 6, Garden III-IV 8, Evans I-II 10, Evans III-V 10, subtrochanteric 2, healthy 0. For 31 of the 36, at least 80% of the runs agree on the same other class. These look like reading disagreements, not network mistakes.
- **ConvNeXt U-Net errors by confusion (121):**
  - Evans I-II against III-V: 42 (35%);
  - neck against pertrochanteric: 26 (21%);
  - Garden I-II against III-IV: 23 (19%);
  - missed: 19 (16%);
  - subtrochanteric against another location: 8 (7%);
  - false alarm: 3 (2%).
- **How reliable the labels can be** (section 8):
  - Garden, 4 grades, between surgeons: kappa .28 to .73 (mean .49; Cazzato 2022), and .18 to .43 on x-rays of elderly patients (Cai 2022).
  - Grouped as I+II, III, IV: kappa .76 to .90 (Cai 2022).
  - AO subgroups of pertrochanteric fractures: kappa about .29 to .35. Main groups: about .60 (Zarie 2020).
  - Surgeons "could not reliably judge stable versus unstable" (Fung 2007).

  Our training outlines and classes come from one radiologist, and the test set from a committee (the article).

**What this means.** The biggest single error group, stable against unstable pertrochanteric, is also the one human readers agree on least. A model can still gain where several runs already get the femur right (the 334 "some" femurs). That gain is what averaging views captures, and it has been worth +.015 to +.016 macro-F1.

## 3. The seven weak spots, and the module that targets each

| Weak spot (numbers from sections 1 and 2) | Earlier fix that worked | Module in the new design |
|---|---|---|
| 1. Neck against pertrochanteric location (26 errors) | mask geometry (region + geometry: location 33, the best single run .838) | Module 1, geometry-grounded location |
| 2. Evans I-II against III-V (42) and Garden I-II against III-IV (23) | full-resolution look at the fracture (segment-and-zoom); geometry (Garden I-II .70) | Module 2, fracture-zoom grading |
| 3. Grades that readers themselves disagree on (31 consensus-against-label femurs) | none tried | Module 3, disagreement-aware grade targets |
| 4. Run-to-run variance (the same femur flips between trainings) | averaging different views (+.015 to +.016) | Module 4, two-view equal averaging inside one network |
| 5. Garden I-II, the smallest class (F1 .62) | geometry, reference (.69 to .70) | Modules 1 to 3 together, and the rule "no head overrides the mask-based class" |
| 6. Missed fractures (19) | boundary and consensus training (12) | not a new module: the ConvNeXt U-Net decoder and its mask loss stay as they are; checked by the pass rule |
| 7. False alarms in another hospital (FracAtlas specificity .568) | deciding from one's own mask (U-Net ResNet-34 .952, DeepLabv3+ .960, SegFormer-B2 .896) | Module 5, evidence-gated decision plus causality-inspired intensity augmentation |

## 4. The literature behind each module (2022 to 2026)

- **Mask geometry for location:** our own SLG-Net region-and-geometry run (`Analysis/06`, `A3_geometry`). The 8 numbers are computed from the predicted mask: area, centre, height, width, and so on.
- **Full-resolution fracture crop:** segment-and-zoom (`Analysis/11`), a two-stage locate-then-classify design that is common in fracture work. One example is Wang et al. 2025, *Bioengineering* 12:466: a femoral-neck region stage before the nondisplaced-fracture classifier, 2,032 images, external sensitivity .939. That paper also states why nondisplaced neck fractures are hard: they are "challenging due to their subtle appearance".
- **Disagreement-aware targets:** Wei et al. 2024 (arXiv 2403.13111) is a scoping review of 60 papers on noisy labels in medical prediction. It recommends starting with noise-robust losses, label smoothing, reweighting and curriculum learning. We use the simplest of these, label smoothing, confined to the grade within the reference location.
- **Ensemble inside one network:** Packed-Ensembles (Laurent et al., ICLR 2023, arXiv 2210.09184). Several sub-networks share one forward pass. On CIFAR-100 it reaches 81.2% against 78.3% for a single model, about matching a deep ensemble at about 16% of its parameters. Our own data adds a lesson: only *different* views help, so our two members see different inputs (whole femur, fracture crop), not just different weights.
- **Evidence-gated decision and intensity augmentation:**
  - Our FracAtlas zero-shot table: the mask-deciding segmenters keep specificity at .90 to .96.
  - Causality-inspired single-source domain generalisation (Ouyang et al., IEEE TMI 2023) is already implemented and tested in `src/femurseg/fracyolo.py` (`intensity_augment`).
  - Hekler et al. 2025 (arXiv 2506.09593) show that calibration moves under domain shift and post-hoc calibration does not reliably fix it. This is why the decision should rest on the model's own drawn evidence, not on a threshold alone.

## 5. The proposed method: the Weak-Spot-Targeted Fracture Network

**Base:** the ConvNeXt U-Net, our strongest in-domain model and best FracAtlas AUC. Same input (768 × 512 global view), same encoder, same decoder, same mask loss, so Dice is protected and missed fractures do not get worse by design.

**Module 1, geometry-grounded location.** The 8 geometry numbers of the predicted mask (`src/femurseg/slg.py`, `geometry()`, as in the region-and-geometry run) are embedded (64 values) and joined to the mask-region pooled features of the whole-femur head. Nothing else from SLG-Net is used: no hierarchy heads, no shared grade trunk, no logit adjustment, because each of those lowered macro-F1.

**Module 2, fracture-zoom grading.** It uses the segment-and-zoom crop exactly as filed (`src/femurseg/zoomnet.py`):
- a 640 × 640 window of the full-resolution image (1536 × 1024) around the predicted fracture centre;
- resampled to 512 × 512 and passed through a second ConvNeXt-T encoder;
- teacher forcing over the first 30 epochs and ±32-pixel jitter.

The zoom branch has its own 6-class head (the zoom member).

**Module 3, disagreement-aware grade targets.** For fractured femurs, the target of each 6-class head keeps the location hard. Within that location, 10% of the target moves to the other grade. Example: Garden I-II becomes 0.9 Garden I-II and 0.1 Garden III-IV. Subtrochanteric and healthy femurs keep hard targets. ε = 0.1 is the common default value, fixed now and not tuned.

**Module 4, two-view equal averaging.** The class probabilities are the plain mean of the whole-femur member (Module 1) and the zoom member (Module 2). The weights are fixed at 0.5 and 0.5 and are never learned (section 1 lessons 2 and 4). Each member has its own cross-entropy loss with weight 1, so neither can lean on the other.

**Module 5, evidence-gated decision and intensity augmentation.**
- **Fracture score:** s = sqrt(p_image × e_mask). Here p_image is the averaged probability that the femur is fractured (1 − probability of "no fracture"), and e_mask = A / (A + A₅₀) is the mask evidence. A is the number of pixels with mask probability ≥ 0.5, and A₅₀ is the median reference fracture area of the training folds (computed per fold from training femurs only).
- A femur without any drawn fracture therefore cannot score high, however confident the image head is.
- The threshold is the out-of-fold Youden threshold, as for every model, applied unchanged to the test set and to FracAtlas.
- **Training augmentation:** causality-inspired intensity augmentation (random shallow convolution networks and location-scale mixing) with probability 0.5, the implementation already tested for the YOLO method.

**Unchanged from the ConvNeXt U-Net protocol** (`Analysis/05`, `scripts/train_net.py`): folds, epochs, optimiser, learning rate, batch, mixed precision, ImageNet weights, final weights, test ensemble of the 5 fold models.

**Cost:** about 5 h on Kaggle's two T4 GPUs for 5 folds and the test set (segment-and-zoom took 3.6 h; the zoom branch is the main cost). FracAtlas adds about 25 min. Four ablations, only if it passes: about 4 × 4 h.

**What is new (for the paper):**
1. The modules are chosen from a measured weak-spot analysis of 28 trained runs, not from the literature alone.
2. Two members that see different inputs, averaged with fixed weights inside one network.
3. A decision gated by the network's own drawn evidence, so the threshold carries over to another hospital.
4. Grade targets that admit the readers' own disagreement.

Each part has a literature precedent. The combination, and its justification from failure analysis, has none that I found.

## 6. Pass rule (to be fixed before any code; the person picks A or B)

Both rules use the existing scripts: `run_stats.py` (paired bootstrap by x-ray; Holm), `run_breakdown.py`, `eval_fracatlas.py`. Comparators: both ConvNeXt U-Net runs and the 10 baselines (YOLOv8s-seg at 1024 and 640, YOLO11s-seg, DenseNet-121, EfficientNet-B4, ConvNeXt-T, U-Net ResNet-34, DeepLabv3+ ResNet-34, SegFormer-B2, ConvNeXt U-Net).

**Rule A, superiority (same as for the YOLO method, `Analysis/15` section 9.3):**
1. Out-of-fold macro-F1 at least .845, better than both ConvNeXt U-Net runs (p < .05) and better than every baseline after Holm.
2. Out-of-fold Dice (missed = 0) at least .767.
3. Test ensemble accuracy and macro-F1 not significantly lower than the ConvNeXt U-Net's.

Chance: about **1 in 10**. The 20-network average (+.016, p = .089) does not pass part 1.

**Rule B, no trade-off (recommended):** all of these must hold.
1. **In domain, out of fold:**
   - macro-F1 at least .825 (the ConvNeXt U-Net's);
   - macro-F1 and accuracy not significantly lower than any of the 10 baselines or the second ConvNeXt U-Net run (one-sided p ≥ .05);
   - significantly higher than the article's YOLOv8s-seg (p < .05).
2. **Out-of-fold Dice** (missed = 0) at least .767.
3. **Test-set 5-model ensemble:** accuracy and macro-F1 not significantly lower than the ConvNeXt U-Net's.
4. **FracAtlas, zero-shot,** with the HUSJA-UA threshold and nothing fitted on FracAtlas:
   - sensitivity at least .90 and specificity at least .90;
   - F1 significantly higher than the ConvNeXt U-Net's and the article's YOLOv8s-seg's (bootstrap by patient group, Holm over the two);
   - F1 not significantly lower than any of the 10 baselines.

No trained model meets Rule B today:

| Model | Fails Rule B on |
|---|---|
| ConvNeXt U-Net | FracAtlas specificity .568 |
| SegFormer-B2 | in-domain macro-F1 .817 < .825; FracAtlas specificity .896 < .90 |
| U-Net ResNet-34 | FracAtlas sensitivity .826 < .90; in-domain macro-F1 .800 |
| DeepLabv3+ ResNet-34 | FracAtlas sensitivity .783 < .90; in-domain macro-F1 .800 |
| Every YOLO run | FracAtlas specificity .49 to .52 |
| DenseNet-121, EfficientNet-B4 and ConvNeXt-T | FracAtlas specificity .58 to .74 |
| SLG-Net | FracAtlas specificity .296 |

The claim a pass supports: "the only model that loses to no baseline on any endpoint, and that keeps its in-domain accuracy in a hospital it has never seen". Chance: about **1 in 3**. The in-domain part is likely, because its two best ingredients reached .838 and .833. The FracAtlas part is uncertain: specificity and sensitivity must both stay at .90 or above.

**Either rule: if it fails, we stop and decide together.** No setting is changed after results are seen. If it passes: 4 ablations (each of Modules 1, 2, 3 and 5 removed once; Module 4 cannot be removed without Module 2), a second seed, explainability (pointing game and deletion, as for every method).

## 7. Plan after the person's pick

1. Fix the chosen rule in this file (section 6), before any code.
2. Code: a network `wst:convnext_tiny:<variant>` in `src/femurseg/wstnet.py`, built from the tested parts (`slg.py` geometry, `zoomnet.py` crop, `fracyolo.py` augmentation), and run by `scripts/train_net.py`. FracAtlas support goes in `scripts/eval_fracatlas.py`. Unit tests (including half precision, the bug that cost the YOLO run its predictions) and a CPU smoke test that predicts after training.
3. One Kaggle run of 5 folds and the test set (about 5 h), then the FracAtlas job (about 25 min), launched by you with Save Version.
4. File both, apply the rule, and report step by step.

## 8. Sources

- Cazzato G et al. Femoral neck fracture: the reliability of radiologic classifications. *BMC Musculoskeletal Disorders* 2022;22(Suppl 2):1063. https://pmc.ncbi.nlm.nih.gov/articles/PMC8787877/
- Cai Z et al. Does Garden type I incomplete femoral neck fracture really exist in older adults? *BMC Surgery* 2022;22:276. https://pmc.ncbi.nlm.nih.gov/articles/PMC9287860
- Zarie et al. Inter- and intra-observer reliability of the AO classification of intertrochanteric fractures. 2020. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8047276/
- Wang, Li, Peng. Six-part classification of femoral intertrochanteric fractures. *Orthopaedic Surgery* 2024;16(3):637-653. https://pmc.ncbi.nlm.nih.gov/articles/PMC10925504/
- Fung W et al. Classifying intertrochanteric fractures of the proximal femur: does experience matter? *Medical Principles and Practice* 2007;16(3):198-202. https://experts.mcmaster.ca/display/publication53479
- Wang L et al. Development and validation of a deep learning system for the detection of nondisplaced femoral neck fractures. *Bioengineering* 2025;12(5):466. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12108936/
- Wei Y et al. Deep learning with noisy labels in medical prediction problems: a scoping review. arXiv 2403.13111 (2024). https://arxiv.org/html/2403.13111v1
- Laurent O et al. Packed-Ensembles for efficient uncertainty estimation. ICLR 2023, arXiv 2210.09184. https://arxiv.org/abs/2210.09184v3
- Hekler A, Kuhn L, Buettner F. Beyond overconfidence: model advances and domain shifts redefine calibration in neural networks. arXiv 2506.09593 (2025). https://arxiv.org/html/2506.09593v1
- Ouyang C et al. Causality-inspired single-source domain generalization for medical image segmentation. *IEEE Transactions on Medical Imaging* 2023 (`Analysis/14`, `Analysis/15`).
- Our own reports: `Analysis/06` (SLG-Net), `Analysis/08` (RefFrac), `Analysis/11` (segment-and-zoom, FracAtlas), `Analysis/13` (Boundary-Guided Consensus Network), `Analysis/14` (label limit), `Analysis/15` (Fracture-Aware Multi-Task YOLO).

## 9. The person's choice and the rule fixed before any code (2026-12-05)

The person picked **Rule A, superiority** (2026-12-05 05:23 UTC): "if we succeed the greater part is done, and we can put generalisation in future work if we don't succeed in Rule B later." Fixed now, before any code or result:

### 9.1 Pass rule (decides pass or fail)

All three must hold. They are the same as `Analysis/15` section 9.3:
1. **Out-of-fold macro-F1 at least .845.** It must also be better than **both** ConvNeXt U-Net runs (`S10_m0_convnext_unet`, `A1_m0_deletion`) with paired bootstrap p < .05, and better than every one of the 10 baselines after Holm correction. The scripts are `scripts/run_stats.py --pairs ... --family-holm`, as used for the YOLO verdict (`results/analysis/N3_fracyolo_vs_baselines`).
2. **Out-of-fold Dice (missed fracture = 0) at least .767.**
3. **Test set, 5-model ensemble:** 6-class accuracy and macro-F1 not significantly lower than the ConvNeXt U-Net's (paired bootstrap, p ≥ .05 for "lower").

**If it fails:** we stop and decide together. Nothing is retried with changed settings under this rule.

### 9.2 Secondary (reported, never part of the pass or fail)

- **FracAtlas zero-shot,** run by the person after the main run: sensitivity, specificity, F1, AUC, Dice, and the Rule B checks of section 6. If they fail, generalisation goes to future work.
- The comparison with YOLOv8s-seg (the article's model), AUC, Garden I-II recall, IoU, HD95.
- The two members alone ("whole-femur member only", "zoom member only") from the same run.

**If it passes:** ablations (Modules 1, 2, 3 and 5 removed once each), a second seed, FracAtlas and explainability (pointing game of the crop, deletion test).

### 9.3 Fixed settings (no tuning)

The ConvNeXt U-Net protocol (`scripts/train_net.py`): ConvNeXt-T (`convnext_tiny.fb_in22k_ft_in1k`), 60 epochs, batch 16 (micro-batches as the GPU allows), AdamW, the same learning rate, schedule and augmentation, mixed precision, final weights, threshold = out-of-fold Youden, and a test ensemble of the 5 fold models.

Input is at full resolution, 1536 × 1024. As in segment-and-zoom, the global path sees it averaged down to 768 × 512.

| Module | Setting |
|---|---|
| 1 | Region pooling of the 1/16 and 1/32 features plus the 8 geometry numbers (64-value embedding), as in the region-and-geometry run |
| 2 | Crop window 640, zoom input 512, jitter ±32, teacher forcing over the first 30 epochs for the crop centre and the geometry mask |
| 3 | ε = 0.1 within the location |
| 4 | Weights 0.5 / 0.5; one cross-entropy per member, weight 1 each; mask loss as in the ConvNeXt U-Net |
| 5 | A₅₀ = median released fracture area of the fold's training femurs, at the input size; score = sqrt(p_image × A / (A + A₅₀)); intensity augmentation with probability 0.5 (4 layers, 2 channels, 4 × 4 mixing grid) |

Kaggle run `N4_wst_full` covers 5 folds and the test set, with the deletion and oracle tests.

### 9.4 Code (Step 39, 2026-12-05)

- `src/femurseg/wstnet.py`: the network, its loss and its decision rule. It is selected in `scripts/train_net.py` with `--net wst:<encoder>:<variant>`. The variants are `full`, and `nogeom`, `nozoom`, `nosmooth`, `nogate` (each with one module removed, for the ablations, used only if the rule passes).
- `src/femurseg/intensity.py`: the intensity augmentation, moved out of the Fracture-Aware Multi-Task YOLO so that both use the same code.
- A₅₀ is computed from the fold's training masks before training and saved with the weights, so the FracAtlas test (`scripts/eval_fracatlas.py`) uses the same gate.
- The two members are written as their own rows ("member whole", "member zoom", each with its own out-of-fold Youden threshold, without the gate), so the secondary results of section 9.2 come from the same run.
- Checks: 10 unit tests (`tests/test_wstnet.py`), including a half-precision forward pass (the failure that stopped the YOLO run), and a CPU smoke run of training and prediction (`tests/smoke_train_wstnet.py`). All 128 unit tests pass.


## 10. Verdict against Rule A: the method FAILS (2026-12-05)

Run `N4_wst_full` (register line 52; 5 folds and the test set, 226 min on T4 x2, code `bc3b8c6`). Statistics: `results/analysis/N4_wst_vs_baselines/` (`scripts/run_stats.py`, paired tests by x-ray, Holm across the 11 comparisons).

| Part of Rule A | Required | Weak-Spot-Targeted Fracture Network | Result |
|---|---|---|---|
| 1. Out-of-fold macro-F1 | at least .845, better than both ConvNeXt U-Net runs (p < .05) and all 10 baselines after Holm | **.817**; ConvNeXt U-Net .825 and .825 (difference −.009 and −.008, p = .49 and .51); better after Holm than the three YOLO baselines and EfficientNet-B4 only; level with the other six | **Fails** |
| 2. Out-of-fold Dice (missed = 0) | at least .767 | **.761**; ConvNeXt U-Net .777 and .778 (significantly lower, p < .0001) | **Fails** |
| 3. Test-set 5-model ensemble not significantly lower than ConvNeXt U-Net | p ≥ .05 for "lower" | accuracy 85.2% against 86.7% (p = .58); macro-F1 .776 against .779 (p = .94) | Holds |

All three parts had to hold, so the method fails. As fixed in section 9.1, we stop and decide together; no setting is changed and nothing is retried under this rule.

**Why it failed (out of fold, 1,043 femurs; the same error count as `scripts/weak_spot_check.py`):**

| Error | ConvNeXt U-Net | This network | Module meant to fix it |
|---|---|---|---|
| Pertrochanteric Evans I-II against III-V | 42 | 41 | 2 (zoom) and 3 (smoothing) |
| Neck against pertrochanteric | 26 | 23 | 1 (geometry) |
| Neck Garden I-II against III-IV | 23 | 23 | 2 and 3 |
| Subtrochanteric against another location | 8 | 11 | 1 |
| Missed fractures | 19 | **26** | 5 (gate) |
| False alarms | 3 | 3 | 5 |
| All wrong | 121 | 127 | |

1. **The grade and location modules changed almost nothing.** The two biggest weak spots (pertrochanteric grade, Garden grade) moved by one femur and zero. The zoom crop does find the fracture (pointing game .993: the crop holds the mask's centre in 99% of fractured femurs), so the crop worked; a closer look did not separate the grades. This matches section 3: these femurs are the ones most of the 28 runs get wrong in the same way, and readers agree on these grades only moderately.
2. **The evidence gate cost detection.** It multiplies the fracture probability by how much mask the network draws, so a fracture the mask misses is pushed down. AUC fell from .994 (the same two members without the gate) to .984, and missed fractures rose from 19 to 26; 21 of the 26 have an empty mask. Without the gate (a check after the run, not part of the rule) the network reaches macro-F1 .812, so removing the gate would not have passed either.
3. **Each member alone (secondary, section 9.2):** whole-femur member .819, zoom member .788. The fixed average (.817) is not better than its better member, so the two views did not add up as the averaging results of section 3 suggested.
4. **Dice is lower** because the 7 extra missed fractures count as 0 and the outline of detected fractures is slightly weaker (.792 against .799).
5. **Test set:** 85.2% and .776 are level with the ConvNeXt U-Net (86.7%, .779) and the article (86.19%).
6. **Explainability holds:** deleting the predicted fracture region drops accuracy from 87.8% to 58.4% (a same-size control region: 87.8%), so the decision rests on the fracture region.

**What this means.** Like SLG-Net, RefFrac, segment-and-zoom, the Boundary-Guided Consensus Network and the Fracture-Aware Multi-Task YOLO, this network ties with or trails the ConvNeXt U-Net out of fold. Section 3 showed why superiority was unlikely (about 1 in 10): even averaging 20 trained networks gains only +.016 with p = .089. Rule A cannot be met by changing the network on these labels; the next direction is the person's decision.

**Still to report (secondary, section 9.2):** the FracAtlas zero-shot test of this network, Kaggle run `N_fracatlas_wst` (about 15 minutes). The evidence gate was designed for the FracAtlas false alarms (section 2), so this test shows whether Module 5 helps on unseen hospitals even though it cost detection here.
