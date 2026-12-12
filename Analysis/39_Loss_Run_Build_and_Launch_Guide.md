# Report 39: the loss run, built and checked, and how to launch it

**Date:** 12 December 2026 · **Step:** 67
**Your choice (card, 13:43):** "One loss run first".
**Design and pass rule:** report 38, section 5. Both were fixed before any code was written, and nothing below changes them.

---

## 0. The short answer

1. **Built:** the **mask-consistent margin loss**, as a training option `--lossmc`. It is off by default. It changes only the loss; the network, the mask loss, the decision rule and the predictions are untouched.
2. **Two runs, both seed 2026, five folds:**

   | Run | What it is | Why |
   |---|---|---|
   | `A3_lossmc` | MaskGeo-Net trained with the new loss | The candidate |
   | `S10_lossmc` | The backbone (ConvNeXt U-Net) trained with the same loss | The fairness control: if the loss helps both, the gain belongs to the loss, not to MaskGeo-Net |

3. **Checked:**
   - 5 new unit tests and the 45 related older ones pass (50 in all).
   - A CPU end-to-end run of both runs, exactly as in the launcher, trains, predicts and records the loss settings.
   - **Default training is unchanged.** With the option off, every prediction file of MaskGeo-Net and of the backbone is byte-identical to the code before this change. The training curves are identical too, apart from their timing column.
4. **To launch:**
   - Merge [PR 49](https://github.com/nithoukhan1/hip_fractures_segmentation/pull/49).
   - Start two launcher copies, with `RUN = "A3_lossmc"` and `RUN = "S10_lossmc"`.
   - Each takes about 2.5 hours, and they can run at the same time.
   - Section 3 has the steps.
5. **Odds stay as said: about 1 in 25.**

---

## 1. What the loss does, in plain words

The usual loss is cross-entropy on the 6 classes plus the mask loss (binary cross-entropy + Dice). The new loss changes the class part and adds one small term. The mask part stays exactly as it was.

### 1.1 Part 1: a wider winning margin for rare classes (LDAM with deferred re-weighting)

*Source: Cao et al., NeurIPS 2019; class-balanced weights from Cui et al., CVPR 2019.*

- **Margin.** Before the cross-entropy, the score of the true class is lowered by a margin. The margin grows as the class gets rarer, in proportion to (class size)^(−1/4). The largest margin is 0.5, for subtrochanteric fractures.
  - In plain words, the network must beat the other classes by a wider gap on rare classes, so it cannot win them by a hair.
- **Deferred re-weighting.** In the last quarter of training only (epochs 46–60 of 60), each class's loss is also weighted by the class-balanced weight, with β = 0.999. The first 45 epochs learn the features with every femur counted equally; the last 15 shift attention to the rare classes.
- **One adaptation, fixed in advance.** Our class output is a plain linear layer, so the margins act on its scores directly (scale 1). The paper uses a cosine layer with scale 30. Changing the layer would change the network, so we keep it.

**The actual numbers, per training part of the five folds.** They differ only in the third decimal between folds; fold 0 is shown.

| Class | Training femurs | Margin | Weight in epochs 46–60 |
|---|---|---|---|
| no fracture | 291 | 0.281 | 0.29 |
| Garden III-IV | 203 | 0.307 | 0.39 |
| Evans III-V | 159 | 0.327 | 0.49 |
| Evans I-II | 107 | 0.361 | 0.71 |
| Garden I-II | 46 | 0.446 | 1.60 |
| subtrochanteric | 29 | **0.500** | **2.52** |

### 1.2 Part 2: the class must agree with the mask (mask-class consistency, weight 0.1)

- Take two numbers per femur:
  - the network's probability that the femur is fractured;
  - the probability that the mask contains a fracture, read as the highest pixel probability of the mask.
- Two small binary cross-entropy terms pull them together, in both directions:
  - the class learns to follow the mask, with the mask held fixed in that term;
  - the mask learns to stay empty when the class says healthy, and to draw something when the class says fracture, with the class held fixed in that term.
- This is the mechanism by which MaskGeo-Net beats its backbone on FracAtlas: fewer false alarms on healthy hips with an empty mask. The new term asks both networks to learn it during training.

**What stays the same:** the mask loss, the teacher forcing of MaskGeo-Net, the schedule (60 epochs, AdamW 2e-4, 768 × 512), the augmentation, the threshold rule and the extra tests (perfect outline and deletion for MaskGeo-Net, deletion for the backbone).

---

## 2. The pass rule (copied unchanged from report 38, section 5)

All criteria are required, out of fold, seed 2026:

| # | Criterion | Number needed |
|---|---|---|
| 1 | Macro-F1 of MaskGeo-Net with the new loss | ≥ **.850** |
| 2 | Significantly better than the plain backbone (.825) | randomisation test, p < .05 |
| 3 | Gain over MaskGeo-Net as filed (.838) | ≥ **+.010** |
| 4 | Gain over the backbone with the same loss (`S10_lossmc`) | ≥ **+.010** |
| 5 | Accuracy and Dice | ≥ 88.4% and ≥ .767 |

- **If any criterion fails,** MaskGeo-Net stays as filed and we write the paper.
- **If all pass,** seeds 3026 and 4026 follow, and the final claim needs significance in at least 2 of 3 seeds.
- **Reported beside the rule but not used to judge it:** the test set, Garden I-II recall, the mask-class disagreement count, and the deletion test.

---

## 3. How to launch

1. Merge [PR 49](https://github.com/nithoukhan1/hip_fractures_segmentation/pull/49) into `main`.
2. Open a copy of your launcher notebook (`hipfx-launcher`). In the first cell, set `BRANCH = "main"` and `RUN = "A3_lossmc"`.
3. Attach only `utopianstar/dataset`. No other input is needed.
4. Settings: **GPU T4 × 2**. Internet on, as usual for the pip install.
5. Click **Save Version → Save & Run All (Commit)**. It runs in the background for about 150 minutes.
6. Open a second copy and do the same with `RUN = "S10_lossmc"`, about 150 minutes. The two can run at the same time.

**What you should see in each log:**

- `[fold 0] mask-consistent margin loss: {'counts': [291, 46, 203, 107, 159, 29], 'margins': [0.281, …], …, 'drw_from_epoch': 46, …}`
- Epoch lines with two new columns:
  - `cons`, the consistency term, which should fall;
  - `drw`, which is 0 up to epoch 45 and 1 from epoch 46.
- In epoch 46, the `ce` column jumps a little. This is the class weights switching on, and it is expected.

**When they finish:** put `results_A3_lossmc.zip`, `results_S10_lossmc.zip` and the two notebooks in `results\_inbox\` and tell me. I will file them, apply the rule above and report.

---

## 4. Files

- `src/femurseg/lossmc.py` (new): the margin loss with deferred weights, the consistency term, and the wrapper.
- `src/femurseg/nets.py` and `src/femurseg/slg.py`: a `cls_loss` hook that replaces the class cross-entropy. If it is not given, the plain cross-entropy is used exactly as before.
- `scripts/train_net.py`: the option `--lossmc`, which is refused for hierarchical variants and together with `--elr`. The loss settings are written to each fold's metadata, and the epoch is passed to the loss for the deferred weights.
- `kaggle/runs.json`: `A3_lossmc` and `S10_lossmc` (step 67).
- `tests/test_lossmc.py` (5 tests) and `tests/smoke_train_lossmc.py` (CPU end-to-end, about 2 minutes).

---

## 5. References

- Cao K, Wei C, Gaidon A, Arechiga N, Ma T. Learning imbalanced datasets with label-distribution-aware margin loss. *NeurIPS* 2019.
- Cui Y, Jia M, Lin TY, Song Y, Belongie S. Class-balanced loss based on effective number of samples. *CVPR* 2019.
