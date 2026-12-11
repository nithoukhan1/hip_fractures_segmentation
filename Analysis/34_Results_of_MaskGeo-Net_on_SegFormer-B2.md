# Report 34: results of MaskGeo-Net on SegFormer-B2, and where MaskGeo-Net does beat its backbone

**Date:** 11 December 2026 · **Step:** 62
**Runs:**
- `A3_segformer`: MaskGeo-Net on SegFormer-B2;
- `S09_segformer_plainhead`: SegFormer-B2 with a plain class head.

Both ran with seed 2026 and FracAtlas, and both finished with exit code 0 after 166 minutes. They are register lines 78 and 79.
**Rule:** stage 1 of report 33, section 4, fixed before the runs.

---

## 0. The short answer

1. **Stage 1 fails on all three criteria.**
   - MaskGeo-Net on SegFormer-B2 reaches out-of-fold macro-F1 **.791**.
   - It is −.014 below the plain-head SegFormer-B2 (.805) and −.026 below the original SegFormer-B2 (.817).
   - Its Dice is .765, below the .767 limit.

   By the rule fixed first, the SegFormer-trunk direction stops. MaskGeo-Net on ConvNeXt stays the proposed model.
2. **Why it failed in-domain.**
   - The SegFormer mask is coarser (Dice .765 against .777 for MaskGeo-Net on ConvNeXt), so region pooling and geometry get a worse region.
   - Even with the released mask, it reaches only .814.
   - A class head on SegFormer is itself weaker than reading the class off SegFormer's 6-colour mask (.805 against .817).
   - The 60–62 systematic errors stayed, as in every one of our 55 runs.
3. **The important new finding: on the unseen hospital (FracAtlas), the MaskGeo-Net head beats its own backbone.** This holds in 4 of 4 seed-matched pairs, and significantly in 3 of 4 after Holm correction.

| Trunk and seed | FracAtlas accuracy: MaskGeo-Net / its backbone | Specificity | Sensitivity | Hips only MaskGeo-Net got right / only backbone | p (Holm) |
|---|---|---|---|---|---|
| SegFormer-B2, 2026 | **.939** / .723 | **.944** / .680 | .913 / .957 | 33 / 1 | < .001 |
| ConvNeXt U-Net, 4026 | **.912** / .723 | **.904** / .680 | .957 / .957 | 29 / 1 | < .001 |
| ConvNeXt U-Net, 2026 | **.797** / .635 | **.760** / .568 | 1.000 / 1.000 | 27 / 3 | < .001 |
| ConvNeXt U-Net, 3026 | **.838** / .791 | **.808** / .760 | 1.000 / .957 | 13 / 6 | .17 |

   **Mechanism.** On FracAtlas, the plain head calls "fracture" on healthy hips where **its own mask is empty**:
   - ConvNeXt, seed 2026: 34 of its 54 false alarms;
   - SegFormer: 22 of its 40 false alarms.

   MaskGeo-Net's decision is tied to its mask through region pooling and geometry, so "no region" means "no fracture". It removed 27–33 of those false alarms without losing sensitivity.
4. **The region-deletion test repeats on SegFormer.** Removing the predicted fracture region flips +16.0 points more of MaskGeo-Net's correct decisions than the plain head's (p < .001). This matches +15.3 and +19.0 on ConvNeXt. In every pair, MaskGeo-Net's decision depends on the fracture region more than its backbone's does.
5. **Honest status of point 3.** This check was made after the runs. Report 22 said "FracAtlas is reported, no claim of superiority", because only 23 hips there are fractured. This finding concerns the **125 healthy hips** (false alarms), and the AUCs are equal (.97 against .97). So the head does not rank hips better. It keeps the decision threshold learned on HUSJA-UA valid in a new hospital. It is defensible as a clearly labelled secondary result. Whether to use it, and how strongly, is your decision (the card in the thread).

---

## 1. Step 1: filing

| Run | What it is | Exit code | Time | Register line |
|---|---|---|---|---|
| `A3_segformer` | MaskGeo-Net heads on a SegFormer-B2 trunk, binary mask, oracle and deletion tests, FracAtlas | 0, folds 0–4 | 166 min | 78 |
| `S09_segformer_plainhead` | Same trunk and mask, plain class head on the global context only, deletion test, FracAtlas | 0, folds 0–4 | 166 min | 79 |

- The zips were checked by md5 against the PC copies.
- Both notes are filled.
- Statistics:
  - `results/analysis/P_segformer_trunk_stage1/`: paired tests, 6 pairs;
  - `results/analysis/P_segformer_trunk_interpretability/`: oracle and deletion;
  - `results/analysis/P_fracatlas_heads/`: FracAtlas, seed-matched pairs, from the new `scripts/fracatlas_heads_check.py`.
- The all-runs table now has 55 five-fold runs.

---

## 2. Step 2: the stage-1 rule (report 33, section 4)

| Criterion | Needed | Result | Met? |
|---|---|---|---|
| 1. Macro-F1 above the plain-head SegFormer-B2 | at least +.010 | −.014 (.791 against .805, p = .28) | **no** |
| 2. Macro-F1 above the original SegFormer-B2, seed 2026 | at least +.010 (at least .827) | −.026 (.791 against .817, p = .07) | **no** |
| 3. Dice | at least .767 | .765 | **no** |

**Verdict: stage 1 fails.** No further seeds run, as fixed before the runs.

---

## 3. Step 3: all five seed-2026 models side by side

Out of fold, 1,043 femurs. Rows are ranked by macro-F1, and the best value in each column is in bold.

| Model | Macro-F1 | Accuracy | Balanced accuracy | Garden I-II recall | Dice | AUC |
|---|---|---|---|---|---|---|
| MaskGeo-Net (ConvNeXt) | **.838** | **88.9%** | **.825** | **.684** | **.777** | **.996** |
| ConvNeXt U-Net (backbone) | .825 | 88.4% | .804 | .544 | **.777** | .995 |
| SegFormer-B2 (original, 6-colour mask) | .817 | 87.9% | .810 | .579 | .766 | .994 |
| SegFormer-B2 with plain class head | .805 | 86.8% | .797 | .579 | .764 | .994 |
| MaskGeo-Net on SegFormer-B2 | .791 | 86.2% | .775 | .526 | .765 | .995 |

Paired against MaskGeo-Net on SegFormer-B2:
- MaskGeo-Net (ConvNeXt): −.047, p < .001 (lower);
- ConvNeXt U-Net: −.035, p = .006 (lower).

**Test set, 210 femurs, five-model ensemble** (reported, not used to judge):

| Model | Macro-F1 | Accuracy |
|---|---|---|
| SegFormer-B2 (original) | **.804** | **88.1%** |
| SegFormer-B2 with plain class head | .790 | 87.1% |
| MaskGeo-Net (ConvNeXt) | .786 | 85.7% |
| MaskGeo-Net on SegFormer-B2 | .783 | 86.7% |
| ConvNeXt U-Net | .779 | 86.7% |

None of the test differences is significant (all p > .45). As in earlier reports, test differences of this size are within the noise of 16 Garden I-II femurs.

---

## 4. Step 4: why MaskGeo-Net did not help on the SegFormer trunk (measured)

| Measure | MaskGeo-Net on ConvNeXt | MaskGeo-Net on SegFormer-B2 | Plain-head SegFormer-B2 |
|---|---|---|---|
| Dice of the fracture mask (out of fold) | **.777** | .765 | .764 |
| Macro-F1, own mask → released mask (oracle) | .838 → .845 | .791 → .814 | – |
| Training cross-entropy, epoch 20 / 40 (mean of 5 folds) | .034 / .002 | .117 / .012 | .109 / .007 |
| Out-of-fold errors | 116 | 144 | 138 |
| of which systematic (the 62 femurs) | 62 | 60 | 59 |
| of which model-specific | **19** | 46 | 36 |

**Reading, step by step.**
1. **The mask is coarser.** SegFormer's decoder draws at 1/4 of the input size and is then enlarged. The fracture outline is less exact (Dice .765). Region pooling and geometry measure that outline, so they get worse inputs.
2. **The heads cannot fully use even a perfect mask on this trunk.** With the released mask they gain +.023, but still reach only .814. That is below the original SegFormer-B2 (.817). The SegFormer features at 1/32, averaged inside the mask, carry less grade information than the ConvNeXt features. They also start with a new, untrained LayerNorm, because SegFormer has no pretrained classifier head.
3. **On SegFormer, a class head is not the better decision path.** The original SegFormer-B2 decides by reading the class off its 6-colour mask, and that is better (.817) than adding a class head (.805). Pixel-level classes suit a transformer decoder that mixes all levels.
4. **Training was slower and less stable.** The class loss at epoch 20 was 3–4 times higher than on ConvNeXt. The model-specific errors rose from 19 to 46.
5. **The ceiling is unchanged.** 60 of the 62 systematic errors are still wrong. No backbone change reaches them, as reports 30 and 32 found.

---

## 5. Step 5: where MaskGeo-Net does beat its backbone

### 5.1 The unseen hospital (FracAtlas)

The full table is in section 0, point 3, and in `results/analysis/P_fracatlas_heads/heads.md`.

**The test.**
- Each model is used exactly as trained on HUSJA-UA: the ensemble of its 5 fold models and its own HUSJA-UA threshold. Nothing is fitted on FracAtlas.
- The two models of a pair share the trunk and the seed. Only the class head differs.
- Tests on the same 148 hips:
  - exact McNemar on right/wrong calls;
  - a randomisation test that swaps the two models' calls per patient group (63 groups of x-rays with nearby file numbers);
  - Holm correction across the four pairs.

**Result.**
- MaskGeo-Net is more accurate in all four pairs.
- It is significantly more accurate in three of them (Holm p < .001 by both tests).
- On the ConvNeXt trunk that is **2 of 3 seeds**, the same "at least 2 of 3 seeds" standard as report 22.
- Sensitivity is equal (one fractured hip difference at most). The whole gain is specificity: **fewer false alarms in a new hospital**.

**Why.** For each pair, the healthy hips the plain head wrongly called "fractured":

| Pair | Plain-head false alarms | of which its own mask was empty | Removed by MaskGeo-Net | MaskGeo-Net's mask empty on those |
|---|---|---|---|---|
| ConvNeXt, seed 2026 | 54 | 34 | 27 | 27 of 27 |
| ConvNeXt, seed 4026 | 40 | 17 | 29 | 25 of 29 |
| SegFormer-B2, seed 2026 | 40 | 22 | 33 | 26 of 33 |

The plain head decides from the whole image's texture, which changes between hospitals (scanner, exposure, implants, labels on the film). It can therefore say "fracture" while its own mask shows none. The decision and the explanation disagree. MaskGeo-Net's head reads the predicted region and its geometry. When no region is found, the region features are zero and the geometry says "empty", so the decision follows the mask. **This is the design idea of MaskGeo-Net working as intended, and it is measurable.**

**What it is not.** The AUCs are equal (.967–.976 against .963–.972), so MaskGeo-Net does not rank FracAtlas hips better. Its gain is that the threshold learned at the training hospital keeps working at the new one. That is what a deployed model faces, because nobody re-tunes the threshold at each new hospital.

### 5.2 Region dependence (deletion test)

| Pair | Correct fracture decisions lost when the predicted region is blurred: MaskGeo-Net / backbone | Difference | p |
|---|---|---|---|
| SegFormer-B2, seed 2026 (out of fold) | 94.3% / 78.4% | **+16.0 points** (+12.4 to +19.5) | < .001 |
| SegFormer-B2, seed 2026 (test) | 98.2% / 69.9% | **+28.3 points** | < .001 |
| ConvNeXt, seeds 2026 and 3026 (report 23) | – | **+15.3 and +19.0 points** | < .001 |

Blurring the same shape elsewhere (the control) changed almost nothing: 1.1% and 0.2%. MaskGeo-Net's decisions depend on the fracture region more than the backbone's, on both trunks.

### 5.3 What this gives the paper

| Claim against our own backbone | Status | Evidence |
|---|---|---|
| Higher in-domain macro-F1 | comparable, not significant (+.006 over three seeds) | reports 23, 29 |
| Decision depends on the fracture region (explainability) | **significantly better**, on both trunks | deletion, 3 pairs |
| Fewer false alarms in an unseen hospital (generalisation) | **significantly better** in 3 of 4 pairs (2 of 3 ConvNeXt seeds), secondary result found after the runs | FracAtlas, section 5.1 |
| Decision agrees with its own mask | **mechanism shown** | section 5.1, second table |

This turns "comparable to its backbone" into a specific, defensible statement:

> MaskGeo-Net matches its backbone in-domain, and beats it where it matters for deployment and trust. Its decisions rest on the fracture region, and it keeps its operating point in an unseen hospital, with 44–83% fewer false alarms at the same sensitivity in the three significant pairs (54 → 30, 40 → 12, 40 → 7 of 125 healthy hips).

The paper requirements (outperform our own baselines, generalise to an external dataset, be explainable) are met on the last two counts with significance.

---

## 6. What comes next

- **Architecture search and in-domain push: closed.** That covers 4 push rounds and 55 five-fold runs, with the same 60–62 systematic errors in every run.
- **Your decision (card in the thread)** is how to use the FracAtlas finding:
  - (a) Recommended: resume the paper and report it as a labelled secondary result, with the mechanism.
  - (b) First confirm it with two more SegFormer seeds of both models, judged by a rule fixed now (about 3.5 h in parallel per seed).
  - (c) Resume the paper without it, keeping report 22's "no superiority claim on FracAtlas".
