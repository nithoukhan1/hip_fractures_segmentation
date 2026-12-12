# Report 38: can a new loss function help MaskGeo-Net beat its backbone?

**Date:** 12 December 2026 · **Step:** 66
**Question (you, 12:16):** we tried feature extractors, attention and augmentation. Did we try loss-function changes? Could a different loss beat the backbone on classification and segmentation, and also count as a new contribution?
**What this report does:** no training and no build. It (1) lists every loss-side change we already ran, (2) measures on our saved out-of-fold predictions what the untried loss families could reach at most, (3) checks the literature, and (4) gives odds, a recommendation and a pass rule fixed before any run.
**New script:** `scripts/loss_headroom_check.py` → `results/analysis/P_loss_headroom/` (runs in 7 seconds on the filed predictions).

---

## 0. The short answer

1. **Yes, we already tried loss changes, and more than it may seem.** Nine of our 56 five-fold runs changed the loss or the training targets (section 1). None of them beat the backbone. Three were significantly worse.
2. **The untried loss families cannot reach the target either.** The measurement in section 2 shows why:
   - Losses that move the class boundaries are class-balanced, focal, LDAM and logit-adjusted losses. Even an optimistic, perfectly tuned version of what they do *lowers* MaskGeo-Net's macro-F1 (.838 to .824 on seed 2026). The trained boundaries are already where they generalise best.
   - Ordinal losses have almost nothing to work with. Every released grade has only two levels inside its family, and an ordinal loss on two levels is ordinary binary cross-entropy.
   - A loss that forces the class to agree with the mask can fix at most 0, 1 or 13 errors of MaskGeo-Net, by seed. Even if every one were fixed, MaskGeo-Net would reach .821–.845. The backbone would gain *more* from the same loss (+.010 on average against +.006).
   - Segmentation losses act on the outline. Even a perfect outline gives MaskGeo-Net only .845/.834/.837, below the .850/.847/.845 needed (report 35). Dice itself is set by outline style (78.5% of its variance) and not by the network (0.3%). The boundary losses we ran moved Dice by +.003 to +.005.
3. **A generic loss cannot become MaskGeo-Net's advantage.** Any loss we add to MaskGeo-Net can also be added to the backbone, and a reviewer will ask for that. If the loss helps both models, it is a loss result and not a MaskGeo-Net result.
4. **Recommendation: do not run a loss round. Write the paper** with the claims of report 35, section 5. If you still want one loss run, section 5 gives the one design worth trying and a pass rule fixed now. Honest odds are about **1 in 25**.

---

## 1. What we already tried on the loss side (honest list)

Every run below is five-fold, out of fold, 1,043 femurs. The backbone (ConvNeXt U-Net) reached .825 macro-F1 and Dice .777 on seed 2026. MaskGeo-Net reached .838 and .777.

| # | Loss-side change | Loss family it belongs to | Run | Macro-F1 | Dice (all fractures) | What happened |
|---|---|---|---|---|---|---|
| 1 | Logit-adjusted hierarchy: fracture → location → grade nodes, each with Menon logit adjustment, plus a joint chain-rule term | Class-balanced / logit adjustment; hierarchical loss | `A6_slgnet` | .806 | .774 | Garden I-II recall rose (.54 → .68–.70), other classes fell; no macro-F1 gain |
| 2 | Hierarchy without logit adjustment (location-to-grade, shared grade trunk) | Hierarchical / conditional grade loss | `A4_hierarchy`, `A5_shared_grade` | .823, .820 | .770, .769 | Level with the backbone |
| 3 | Uniform label smoothing of the grade (ε .1), plus per-member losses | Label smoothing / soft labels | `N4_wst_full` | .817 | .761 | Grade errors unchanged (Evans 41 against 42, Garden 23 against 23) |
| 4 | Self-distillation (soft targets from the model's own earlier predictions) and outline-conflict weights | Soft labels; per-sample re-weighting | `N6_sdo_full`, `N6_sdo_sd`, `N6_sdo_ow` | .809, .819, .817 | .774–.776 | No gain; full version p .24 against the backbone |
| 5 | Early-learning regularisation (pulls predictions towards their early-training average) | Noise-robust loss | `A3_elr`, `S10_elr` | .792, .814 | .764, .775 | MaskGeo-Net significantly **worse** (−.045, p .002); the term followed the memorised predictions |
| 6 | Boundary loss, distance-map loss, soft border band, teacher correction, two-scale consistency | Boundary / distance segmentation losses; consistency loss | `N2_bgc_full`, `N2_bgc_train` | .833, .821 | .781, .776 | Highest Dice of all runs, but only +.003 to +.005 (not significant); test Dice lower (.728) |
| 7 | Distillation from four peer networks | Knowledge-distillation loss | `N5_pdn_full` | .755 | .761 | Significantly worse |
| 8 | Multi-task weighting: class loss alone against class + mask loss | Multi-task loss weighting | ConvNeXt-Tiny classifier against the backbone | .784 against .825 | none against .777 | Adding the mask loss helps a lot (+.041); this is why our mask models beat image classifiers |
| 9 | Margin (contrastive) loss between the two hips | Metric-learning loss | RefFrac family (`R4_refrac` etc.) | .807–.827 | .775–.781 | Level with the backbone |

The decision rule was also checked without training, in report 18. A per-class bias on the backbone's scores, fitted on four folds and applied to the fifth, gave .817. That was worse than its .825.

**What this list tells us.** We have already covered four of the six untried families named in your question, at least in part: label smoothing, logit adjustment, boundary losses and multi-task weighting. Each time the same ~62 systematic errors stayed.

---

## 2. What the untried loss families could reach: measured, not guessed

### 2.1 The method

A loss changes training. We cannot retrain here, but we can measure what each family's *mechanism* can do at most, using the saved out-of-fold probabilities of three seeds of each model (`scripts/loss_headroom_check.py`).

- **Re-balancing losses** are class-balanced, focal, LDAM and logit-adjusted cross-entropy. In the long-tail literature they work mainly by moving the class boundaries towards the rare classes. Menon et al. (ICLR 2021) showed that a post-hoc logit shift gives the same result as the loss version. We therefore give each model:
  - (a) Menon's logit adjustment with τ = 1 (no fitting);
  - (b) the **best** per-class shifts and the best fracture threshold for macro-F1, fitted on four folds and applied to the fifth (nested cross-validation).

  Version (b) is *optimistic*: it tunes directly for the metric we are judged on, which no loss can do.
- **Ordinal and grade-aware losses** act only on errors between two grades of the same family. We count those.
- **Mask-class consistency loss** acts only on errors where the decision disagrees with the model's own mask. Examples are "fracture" called with an empty mask, or "no fracture" called with a mask drawn. We count those and fix all of them as an upper bound.

### 2.2 Re-balancing losses (class-balanced, focal, LDAM, logit adjustment)

| Seed | Model | As trained | Logit adjustment, τ 1 | Best offsets, nested cross-validation | Garden I-II recall: trained / offsets |
|---|---|---|---|---|---|
| 2026 | MaskGeo-Net | **.838** | **.838** | .824 | .684 / .649 |
| 2026 | Backbone | .825 | .822 | .815 | .544 / .544 |
| 3026 | MaskGeo-Net | .821 | .817 | .819 | .649 / .684 |
| 3026 | Backbone | **.822** | **.823** | .813 | .596 / .614 |
| 4026 | MaskGeo-Net | **.827** | **.825** | .805 | .579 / .596 |
| 4026 | Backbone | .820 | .816 | .811 | .614 / .614 |

The tuned offsets do not help MaskGeo-Net in a single seed. Compared with the backbone as trained, tuned MaskGeo-Net is −.002 (p .89), −.003 (p .79) and −.014 (p .24).

**Why.** Three reasons, each supported by evidence.

1. **Our imbalance is mild.** The class sizes are 363 healthy hips, 254 Garden III-IV, 199 Evans III-V, 134 Evans I-II, 57 Garden I-II and 36 subtrochanteric. That is a ratio of about 10 to 1. The MONICA benchmark (Ju et al., arXiv 2410.02010, 12 medical datasets) found that at a 100 to 1 ratio, re-weighting (59.00), focal (57.28) and LDAM (58.61) did *not* beat plain cross-entropy (59.33) on ISIC-2019. Gains appeared only at 500 to 1. We are far milder than both.
2. **Re-weighting fades once a network fits the training set.** Byrd and Lipton (ICML 2019) showed that the effect of importance weighting "diminishes over successive epochs" once the training data are fitted. Our class loss falls below .006 by epoch 40, so the training set is fitted.
3. **The rare-class errors are label-limited, not boundary-limited.**
   - 31 of the 62 systematic errors are grade disagreements: 22 Evans and 9 Garden.
   - Published readers agree on Garden grades with kappa only .03 to .56 on AP views.
   - Moving a boundary trades a Garden I-II hit for a Garden III-IV miss. The table shows exactly this: Garden I-II recall moves, and macro-F1 does not.

Logit adjustment was also already run as a loss (row 1 of section 1, .806).

### 2.3 Ordinal and grade-aware losses (CORAL, CORN, ordinal cross-entropy)

| Seed | Model | Errors | Fracture against no fracture | Wrong location | Wrong grade, right family (neck / pertrochanteric) |
|---|---|---|---|---|---|
| 2026 | MaskGeo-Net | 116 | 23 | 33 | 60 (19 / 41) |
| 2026 | Backbone | 121 | 22 | 34 | 65 (23 / 42) |
| 3026 | MaskGeo-Net | 128 | 21 | 39 | 68 (23 / 45) |
| 3026 | Backbone | 125 | 25 | 40 | 60 (15 / 45) |
| 4026 | MaskGeo-Net | 120 | 26 | 37 | 57 (17 / 40) |
| 4026 | Backbone | 124 | 23 | 43 | 58 (19 / 39) |

Grade errors are the largest group, about half of all errors, so an ordinal loss looks attractive at first. But:

- **The released labels have two grades per family:** Garden I-II against III-IV, and Evans I-II against III-V. An ordinal loss on two ordered levels is mathematically the same as binary cross-entropy. CORAL and CORN with two levels reduce to one logistic output. There is no order left to exploit. Report 03 already noted this risk.
- The hierarchical grade loss (rows 1–2 of section 1) already gave each family its own binary grade decision. It was level with the backbone.
- An ordinal order *across* families (healthy < stable < unstable) is not clinically valid. Neck and pertrochanteric fractures are different injuries, not steps on one scale.

**Verdict:** no realistic gain. As a contribution, a reviewer would see it as "binary cross-entropy renamed".

### 2.4 Label smoothing and soft labels

- Uniform label smoothing of the grade was run (row 3) and did not move a single grade error.
- Two adaptive soft-label methods were run (rows 4 and 5). Self-distillation brought no gain. Early-learning regularisation was significantly worse.
- **Verdict:** this family is already tested three ways. Repeating it with another ε is not a new idea, and the evidence is against it.

### 2.5 Mask-class consistency loss (the one idea tied to MaskGeo-Net's mechanism)

This would be a term that penalises "fracture" when the predicted mask is empty, and "no fracture" when a mask is drawn. On FracAtlas this is exactly how MaskGeo-Net beats its backbone: the backbone calls fracture on healthy hips with an empty mask (report 34). On HUSJA-UA, the room is:

| Seed | Model | Errors that disagree with the model's own mask | Macro-F1 if every one were fixed |
|---|---|---|---|
| 2026 | MaskGeo-Net | 1 | .839 (+.001) |
| 2026 | Backbone | 4 | .833 (+.008) |
| 3026 | MaskGeo-Net | 0 | .821 (+.000) |
| 3026 | Backbone | 9 | .838 (+.016) |
| 4026 | MaskGeo-Net | 13 | .845 (+.018) |
| 4026 | Backbone | 4 | .825 (+.005) |

- MaskGeo-Net already follows its own mask, because it reads the mask by design. So this loss has almost nothing left to fix in it.
- The backbone gains **more** from it: +.010 on average against +.006. Applied to both, as a fair paper must, it would *narrow* the gap.
- Even a perfect version leaves every seed below the significance line (.850/.847/.845).

### 2.6 Segmentation losses (Lovász, clDice, boundary-distance losses)

- **clDice** (Shit et al., CVPR 2021) preserves the topology of *thin tubular* structures such as vessels and roads. Our outlines are large solid regions: median 46k–135k pixels, one connected region in 824 of 825 masks. It does not fit.
- **Boundary and distance losses** (Kervadec et al. 2021; boundary difference over union, Sun et al. 2023) were run in the Boundary-Guided Consensus Network (row 6). Dice moved +.003 to +.005 out of fold, which was not significant, and test Dice fell.
- **Lovász-softmax** (Berman et al., CVPR 2018) optimises IoU directly. Published gains are usually under one Dice point, which is the same size as the boundary-loss gain we already measured.
- **The ceiling.** Outline *style* explains 78.5% of the Dice variance and the network only 0.3% (report 14). The test outlines were drawn by a committee and are 35–40% smaller for neck fractures. No loss can learn a style that is not in the training labels.
- **For classification,** even a perfect outline gives MaskGeo-Net .845/.834/.837, against .850/.847/.845 needed (report 35). A better mask loss therefore cannot carry classification over the line.

### 2.7 Uncertainty-weighted multi-task loss (Kendall et al., CVPR 2018)

- This learns the weight between the class loss and the mask loss. Our evidence says the mask loss matters a lot (+.041 macro-F1 from adding it, row 8).
- Xin et al. (NeurIPS 2022, "Do current multi-task optimization methods in deep learning even help?") found that such methods "do not yield any performance improvements beyond what is achievable via traditional optimization approaches", meaning a fixed, tuned weight.
- At best this equals trying 2–3 fixed mask weights. That is tuning, not a contribution, and it would apply equally to the backbone.

### 2.8 Other losses checked briefly

| Loss | Why not |
|---|---|
| Focal loss (Lin et al. 2017) as a hard-example weight | It up-weights exactly the 62 systematic, label-limited femurs. With noisy labels focal loss tends to fit the noise harder. MONICA: 57.28 against 59.33 for cross-entropy |
| LDAM with deferred re-weighting (Cao et al. 2019) | The strongest re-balancing loss in recent chest X-ray work (Sulake, arXiv 2603.02294, long-tailed with 30 labels). Its mechanism is boundary margins, measured in 2.2: no room at our 10 to 1 ratio |
| Noise-robust losses (generalised cross-entropy, symmetric cross-entropy) | Same family as early-learning regularisation (row 5), which was significantly worse |
| A differentiable macro-F1 loss | Optimises the metric directly, but the boundary analysis in 2.2 shows that tuning for macro-F1 does not generalise across folds here |
| Supervised contrastive loss | A feature loss. The closest thing we ran is the RefFrac margin loss (row 9), which was level |

---

## 3. Would a new loss be a new contribution?

- Each family above is published. A paper whose novelty is "we used LDAM / focal / Lovász" would be judged as engineering. That is Q4 at best, and only with a clear gain.
- A combination can be novel only if it *needs* MaskGeo-Net's parts. The mask-class consistency loss is the one candidate, and section 2.5 shows its room on HUSJA-UA is 0 to 13 femurs per seed.
- Fairness rule a reviewer will apply: the same loss must be given to the backbone. If both gain, the gap stays and MaskGeo-Net is still not significantly better.

---

## 4. Odds

| Option | What it could change | Measured ceiling | Odds of passing the rule in section 5 |
|---|---|---|---|
| Re-balancing losses (class-balanced, focal, LDAM, logit adjustment) | Class boundaries | Tuned offsets: .824 / .819 / .805 (lower) | about 1 in 50 |
| Ordinal grade loss | Two-level grades = binary | 0 (same as cross-entropy) | about 1 in 50 |
| Label smoothing and soft labels | Confidence on doubtful labels | Already run three ways | about 1 in 50 |
| Mask-class consistency loss | Disagreement with own mask | .839 / .821 / .845; the backbone gains more | about 1 in 30 |
| Segmentation losses (Lovász, boundary) | Outline | Perfect outline .845 / .834 / .837 | about 1 in 40 |
| Uncertainty-weighted multi-task | Class against mask weight | Equal to a tuned fixed weight | about 1 in 40 |
| **One combined run** (section 5) | All of the above that have any room | see section 5 | **about 1 in 25** |

These odds are my judgement, not a calculation. They rest on the measurements above and on the fact that none of our 56 five-fold runs has moved the 62 systematic errors. They are lower than the SAM run's 1 in 20 because, unlike SAM, these mechanisms can be measured in advance, and the measurement shows no room.

---

## 5. If you still want one loss run: the design and the pass rule (fixed now, before any run)

**The one design with any room: "mask-consistent margin loss".** It changes only the loss.

1. **LDAM-DRW margins on the class head** (Cao et al., NeurIPS 2019). Each fracture class gets a margin ∝ n^(−1/4). Class-balanced weights (effective number, β .999) switch on only after epoch 45 of 60 (deferred re-weighting), at the published defaults, with nothing tuned on our data.
2. **Mask-class consistency term**, weight 0.1:
   - binary cross-entropy between the fracture probability and the soft "mask present" signal, which is the largest mask probability, detached;
   - plus the reverse direction, so the mask is pushed to empty when the class says healthy.
3. The mask loss (BCE + Dice) and everything else are unchanged.

**Runs (two, in parallel, about 2.5 hours):**

- `A3_lossmc`: MaskGeo-Net with this loss, seed 2026.
- `S10_lossmc`: the backbone with the same loss, seed 2026. This is the fairness control.

**Pass rule.** All of the following are required, out of fold, seed 2026:

1. Macro-F1 ≥ **.850**.
2. Significantly better than the plain backbone (.825): randomisation test p < .05.
3. At least **+.010 over MaskGeo-Net as filed** (.838), so the loss itself adds something.
4. At least **+.010 over the backbone with the same loss**, so the gain belongs to MaskGeo-Net and not to the loss.
5. Accuracy ≥ 88.4% and Dice ≥ .767.

If any criterion fails, MaskGeo-Net stays as filed and we write the paper. Seeds 3026 and 4026 would follow only after a pass, and the final claim would then need significance in at least 2 of 3 seeds.

**Cost:** about 1 day of my work (loss code, tests, smoke test, byte-identical check of the default loss) plus one Kaggle session.

---

## 6. Recommendation

**Write the paper now, with no loss round.**

- Section 2 measured that the decision-side losses have no room. Re-balancing even lowers macro-F1.
- The ordinal loss reduces to cross-entropy on these labels.
- The segmentation losses are capped by outline style and by the perfect-outline test.
- The one MaskGeo-specific loss helps the backbone more than MaskGeo-Net.

The loss analysis itself is useful in the paper: it is a short "what does not help, and why" section. The claims stay those of report 35, section 5:

- significantly better than the published method;
- ahead of the backbone in mean macro-F1, and on the test set in 3 of 3 seeds;
- the deletion test;
- FracAtlas, as a labelled secondary result.

---

## 7. References

- Berman M, Rannen Triki A, Blaschko MB. The Lovász-softmax loss. *CVPR* 2018.
- Byrd J, Lipton ZC. What is the effect of importance weighting in deep learning? *ICML* 2019. https://arxiv.org/abs/1812.03372
- Cao K, Wei C, Gaidon A, Arechiga N, Ma T. Learning imbalanced datasets with label-distribution-aware margin loss (LDAM-DRW). *NeurIPS* 2019.
- Cui Y, Jia M, Lin TY, Song Y, Belongie S. Class-balanced loss based on effective number of samples. *CVPR* 2019.
- Ju L, et al. MONICA: benchmarking on long-tailed medical image classification. arXiv 2410.02010, 2024. https://arxiv.org/abs/2410.02010
- Kendall A, Gal Y, Cipolla R. Multi-task learning using uncertainty to weigh losses. *CVPR* 2018.
- Kervadec H, et al. Boundary loss for highly unbalanced segmentation. *Medical Image Analysis* 2021.
- Lin TY, Goyal P, Girshick R, He K, Dollár P. Focal loss for dense object detection. *ICCV* 2017.
- Menon AK, et al. Long-tail learning via logit adjustment. *ICLR* 2021.
- Shi X, Cao W, Raschka S. Deep neural networks for rank-consistent ordinal regression based on conditional probabilities (CORN). *Pattern Analysis and Applications* 2023.
- Shit S, et al. clDice: a novel topology-preserving loss function for tubular structure segmentation. *CVPR* 2021.
- Sulake NR. Loss design and architecture selection for long-tailed multi-label chest X-ray classification. arXiv 2603.02294, 2026. https://arxiv.org/abs/2603.02294
- Sun F, Luo Z, Li S. Boundary difference over union loss for medical image segmentation. *MICCAI* 2023.
- Xin D, Ghorbani B, Garg A, Firat O, Gilmer J. Do current multi-task optimization methods in deep learning even help? *NeurIPS* 2022. https://arxiv.org/abs/2209.11379
