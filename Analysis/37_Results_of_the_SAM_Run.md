# Report 37: results of the SAM run (MaskGeo-Net with self-prompted MedSAM refinement)

**Date:** 11 December 2026 · **Step:** 65
**Run:** `A3_medsam`. It finished with exit code 0 in 29 minutes on T4 × 2 and is register line 80.
**Rule:** report 35, section 4, fixed before the run.

---

## 0. The short answer

1. **The SAM run fails the pass rule on three of four criteria.**
   - MaskGeo-Net with MedSAM reaches out-of-fold macro-F1 **.837**.
   - Without MedSAM, the same network reaches .838.
   - The backbone reaches .825.
   - Only the accuracy criterion is met.
2. **What MedSAM did.**
   - It changed the decision on only **15 of 1,043 femurs**, with a net effect of −.001 macro-F1.
   - Its outlines were slightly better on the fractures that were found: Dice .798 against .792.
   - It made the scores more extreme, so the fracture threshold moved, 27 fractured femurs fell below it (13 before), and the overall Dice fell to .766.
3. **This is what report 35 predicted from the perfect-outline test.** A better outline cannot move MaskGeo-Net's decision far enough, because the remaining errors are grade decisions, not outline errors.
4. **MaskGeo-Net stays as filed.** In total, 56 five-fold runs have tested:
   - architecture;
   - backbone: CNN, transformer, and foundation encoders;
   - pretraining: ImageNet, wrist fractures, self-supervised;
   - training: noise-robust and distillation;
   - a segmentation foundation model (MedSAM).

   None makes MaskGeo-Net significantly better than its backbone on HUSJA-UA. My recommendation is to write the paper now with the claims of report 35, section 5.

---

## 1. Step 1: filing and checks

| Check | Result |
|---|---|
| Exit code, folds | 0, folds 0–4, 29 min (no MaskGeo-Net training) |
| Trained weights loaded | the filed MaskGeo-Net fold weights, seed 2026 (md5 recorded per fold) |
| Same network reproduced? | **yes**: without MedSAM, the same top class for all 1,043 femurs as the filed MaskGeo-Net; largest score difference .0009 (half-precision rounding) |
| MedSAM decoder fine-tuning | 543–545 training femurs per fold, 20 epochs, loss .27 → .12 in every fold |
| Femurs that got a box (MaskGeo-Net found a region) | 688–823 per fold, across the held-out, test and deletion passes |

The zip was checked by md5 against the PC copy. The notes are filled. The statistics are in `results/analysis/P_medsam_run/`.

*Note:* the notebook path in your message pointed to `A3_segformer.ipynb`. The correct notebook, `A3_medsam.ipynb`, was in the same folder and was used.

---

## 2. Step 2: the pass rule (report 35, section 4)

| Criterion | Needed | Result | Met? |
|---|---|---|---|
| 1. Macro-F1 (5-fold data) | at least .850 | .837 | **no** |
| 2. Against the backbone, seed 2026 (.825) | p < .05, positive | +.011, p = .35 | **no** |
| 3. Against MaskGeo-Net, seed 2026 (.838) | at least +.010 | −.001 (p = .88) | **no** |
| 4. Accuracy and Dice | at least 88.4% and .767 | 88.7% and .766 | accuracy yes, **Dice no** |

**Verdict: fails.**

---

## 3. Step 3: the numbers side by side (5-fold data, seed 2026)

Rows are ranked by macro-F1, and the best value in each column is in bold.

| Model | Macro-F1 | Accuracy | Balanced accuracy | Garden I-II recall | Dice (missed = 0) | Dice, detected fractures | Fractures missed |
|---|---|---|---|---|---|---|---|
| MaskGeo-Net (filed) | **.838** | **88.9%** | **.825** | **.684** | **.777** | .792 | **13** |
| MaskGeo-Net + MedSAM | .837 | 88.7% | .814 | .632 | .766 | .798 | 27 |
| ConvNeXt U-Net (backbone) | .825 | 88.4% | .804 | .544 | **.777** | **.799** | 19 |

**Test set** (210 femurs, five-model ensemble; reported, not judged):

| Model | Macro-F1 |
|---|---|
| MaskGeo-Net (filed) | .786 |
| ConvNeXt U-Net | .779 |
| MaskGeo-Net + MedSAM | .773 |

None of these differences is significant.

---

## 4. Step 4: why MedSAM did not help (measured)

1. **It barely changed decisions.**
   - Only 15 of 1,043 femurs changed class.
   - MedSAM redraws the outline. For most femurs, the redrawn outline gives MaskGeo-Net's heads the same region features and the same geometry, so the decision stays.
2. **Its outline is a little better where a fracture was found, but that does not reach the grade.**
   - On detected fractures, Dice was .798 against .792, close to the backbone's .799.
   - MedSAM's outlines were a little larger: median 89,652 pixels against 86,302, while the annotators' median is 94,472. That is closer to the annotators' style, as intended.
   - But the perfect outline itself added only +.007 (report 35), so a slightly better outline adds less.
3. **It made the scores more extreme.**
   - The heads were trained on MaskGeo-Net's own soft outlines. MedSAM's outlines are sharper.
   - The fracture threshold chosen on the 5-fold data moved from .058 to .904.
   - At that threshold, 27 fractured femurs are called "no fracture" (13 before), which lowers the overall Dice (missed = 0) to .766.
4. **The 62 shared errors are grade decisions on a single front view.** No outline, perfect or MedSAM's, resolves them (reports 30 and 35).

---

## 5. Step 5: where this leaves the project

| What was tried to beat the backbone on HUSJA-UA | Result |
|---|---|
| New heads and attention pooling, shape encoder, larger input, longer training | no gain |
| DySample decoder, dual encoder | no gain or lower |
| Foundation encoders (RAD-DINO, DINOv3), SegFormer-B2 trunk | lower |
| Wrist-fracture pretraining, self-supervised pretraining | no gain or lower |
| Noise-robust training, self-distillation, outline debiasing, peer distillation | no gain or lower |
| **Segmentation foundation model (MedSAM)** | **no gain (−.001)** |

Across 56 five-fold runs, MaskGeo-Net (.829 mean over three seeds) is ahead of the backbone (.822), but not significantly. The cause is measured: 62 shared errors, a perfect-outline ceiling of .834–.845 per seed, and an all-network vote ceiling of .844.

**What the paper can claim** (report 35, section 5):
- **significantly better than the published state of the art** on HUSJA-UA (+.084 macro-F1 over the base article's method, every seed);
- significantly better than 4 other baselines (7 on accuracy);
- ahead of its backbone on the three-seed means, and on the test set in all three seeds;
- **significantly more region-dependent** (deletion test);
- **significantly fewer false alarms** in an unseen hospital (FracAtlas, secondary).

The SAM run adds a useful paragraph for reviewers who ask "why not SAM?": we tried a self-prompted MedSAM refinement, and it did not change the decisions, consistent with the perfect-outline test.

**Recommendation:** start the paper. The steps are the journal shortlist, the figures run on Kaggle, and the manuscript.
