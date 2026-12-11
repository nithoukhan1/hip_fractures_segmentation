# Report 32: results of the last round (self-supervised pre-training and early-learning regularisation)

**Date:** 11 December 2026 · **Step:** 60
**Plan and rule:** report 30, sections 5 and 7, fixed before the code was written. Code and launch: report 31.
**Tables:**
- `results/analysis/P_last_round_table/last_round.md`, the pass rule criterion by criterion, all metrics, ranked;
- `results/analysis/P_last_round_vs_backbone/`, the paired statistics;
- `results/analysis/all_runs_table/`, now 53 five-fold runs.

---

## 0. The outcome in one paragraph

**Neither arm passes. Both arms made MaskGeo-Net worse, not better.**
- With self-supervised pre-training, MaskGeo-Net reaches out-of-fold macro-F1 **.808**. That is −.030 against MaskGeo-Net without it, and −.019 against the backbone with the same pre-training.
- With early-learning regularisation it reaches **.792**. That is **significantly lower** than MaskGeo-Net without it (−.045, p = .002).
- The backbone was hardly touched by either recipe: +.001 with pre-training, −.011 with regularisation.
- The 62 femurs that 90% of our networks get wrong stayed wrong (60–61 of 62 in every new run).

This is what report 30 predicted. These recipes can only act on seed-dependent errors, and the systematic errors are a limit of the labels and the single AP view.

**By the hard stop fixed in report 30, MaskGeo-Net is final as it stands.**

---

## 1. Step 1: what arrived, and the checks

| Run | What | Exit code, folds | Time | Register line |
|---|---|---|---|---|
| `A3_selfpretrain` | MaskGeo-Net + self-supervised pre-training (50 epochs) | 0, folds 0–4 | 277 min | 74 |
| `S10_selfpretrain` | Backbone + the same pre-training | 0, folds 0–4 | 262 min | 75 |
| `A3_elr` | MaskGeo-Net + early-learning regularisation | 0, folds 0–4 | 140 min | 76 |
| `S10_elr` | Backbone + the same regularisation | 0, folds 0–4 | 135 min | 77 |

All four ran from `main` at commit 7a114de, the merged code of report 31, on two T4 GPUs.
- The self-pretrain runs logged 50 redrawing epochs per fold. The redrawing loss fell from about .88 to .39 in every fold, so the pre-training did its job as a task.
- The regularisation runs logged the expected `elr` column.

---

## 2. Step 2: the pass rule, criterion by criterion

The rule is from report 30, section 7. An arm passes only if **all four** criteria hold.

| Arm (MaskGeo-Net run) | 1. Macro-F1 ≥ .850 | 2. Better than the original backbone (p < .05 after Holm, positive) | 3. At least +.010 over the same-recipe backbone | 4. Accuracy ≥ 88.4% and Dice ≥ .767 | Stage 1 |
|---|---|---|---|---|---|
| Self-supervised pre-training | .808, **no** | −.018, p = .28, **no** | −.019, **no** | 86.7% / .767, **no** | **fails** |
| Early-learning regularisation | .792, **no** | −.033, p = .016 (the difference is negative: *worse*), **no** | −.022, **no** | 86.8% / .764, **no** | **fails** |

**What each recipe did to each model** (out of fold; the same model without the recipe = 0):

| Recipe | MaskGeo-Net | Backbone |
|---|---|---|
| Self-supervised pre-training | macro-F1 −.030 (p = .052); accuracy −2.2 points (p = .009); Dice −.010 | macro-F1 +.001 (p = .94); accuracy −0.3 points; Dice +.002 |
| Early-learning regularisation | macro-F1 **−.045 (p = .002)**; accuracy −2.1 points (p = .006); Dice −.013 | macro-F1 −.011 (p = .40); accuracy −1.1 points; Dice −.001 |

**Test set (reported, not used to judge).** All six models lie between .762 and .797 on the five-model ensemble, and between .773 and .788 for one model per fold. The backbone with early-learning regularisation is highest on the test set (.797 ensemble, .788 one model). Its out-of-fold result (.814) is below the plain backbone's (.825), so this is the usual test-set noise on 16 Garden I-II femurs, not a gain.

---

## 3. Step 3: why both recipes failed (measured)

### 3.1 Self-supervised pre-training

| Measure (mean of 5 folds) | MaskGeo-Net | MaskGeo-Net + pre-training | Backbone | Backbone + pre-training |
|---|---|---|---|---|
| Redrawing loss, first → last pre-training epoch | – | .88 → .39 | – | .88 → .39 |
| Training cross-entropy, epoch 10 | .140 | .196 | .208 | .256 |
| Training cross-entropy, epoch 40 | .0021 | .0057 | .0009 | .0035 |
| Out-of-fold errors | 116 | 139 | 121 | 124 |
| of which systematic (62 femurs) | 62 | 61 | 62 | 61 |
| of which model-specific | 19 | **41** | 19 | 28 |

**Reading.**
1. The network learned to redraw hip x-rays: the loss fell 55%. So the method worked as intended.
2. The supervised stage then started **further from a solution** (cross-entropy at epoch 10 is higher). It still memorised the training grades by epoch 40 (cross-entropy below .006). Redrawing pixels taught texture, not grade.
3. The systematic errors did not move. The new errors are model-specific: MaskGeo-Net gained 22 of them.
4. Why MaskGeo-Net suffered more than the backbone: MaskGeo-Net's region pooling and geometry read the deepest features inside the predicted outline. Those are exactly the features that redrawing changes most, and its Dice also fell (−.010). The backbone's global classifier was less affected.
5. This matches report 17: in-domain self-supervision needs tens of thousands of images, and each fold had about 840.

### 3.2 Early-learning regularisation

| Measure (mean of 5 folds) | MaskGeo-Net | MaskGeo-Net + regularisation | Backbone | Backbone + regularisation |
|---|---|---|---|---|
| Training cross-entropy, epoch 20 | .034 | .110 | .016 | .062 |
| Training cross-entropy, epoch 40 | .0021 | .0055 | .0009 | .0026 |
| Regularisation term at epoch 40 | – | −7.2 | – | −7.3 |
| Out-of-fold errors (systematic / model-specific) | 116 (62 / 19) | 138 (60 / 36) | 121 (62 / 19) | 132 (60 / 34) |
| Garden I-II recall | .684 | .491 | .544 | .614 |

**Reading.**
1. The regularisation slowed learning early (cross-entropy at epoch 20 is 3 to 4 times higher), but **memorisation still happened** by epoch 40.
2. A term of −7.2 means the prediction and its running average agree at about .999. Once the network has memorised a label, the running average follows it within a few epochs (it keeps 70% of the old average each step). From then on the term protects the memorised label instead of the early one.
3. This needs a long "early-learning" phase in which clean and wrong labels are fitted at different times. Here everything is fitted by about epoch 20. That is the failure under real-world noise that the *Pattern Recognition* 2026 benchmark warned about (report 30, section 4.2).
4. It also compressed the class probabilities: the backbone's fracture threshold fell to 0.00005. MaskGeo-Net's Garden I-II recall fell to .491.

### 3.3 The common lesson

All of our runs so far, now 53 five-fold runs, share the same 60–62 systematic errors. Every architecture, training recipe and pre-training changed only the seed-dependent errors around them. Report 30 measured the ceiling that follows from this: the majority vote of all strong networks reaches .844, below the about .847 needed to beat the backbone significantly. The last round confirms it with the two training ideas that were still untried.

---

## 4. Step 4: what this means for the paper

1. **MaskGeo-Net is final**, exactly as in reports 23 and 29. Its three-seed results stand:
   - macro-F1 .829;
   - significantly better than 5 of 10 baselines (macro-F1) and 7 of 10 (accuracy);
   - numerically higher than SegFormer-B2 and level with its backbone;
   - region deletion proves its explanation (p < .001 in every seed);
   - better specificity on the outside hospital (.82 against .67);
   - the best single model on the test set.
2. **The push phase is now a strength of the paper, not a weakness.** In the supplement we can show more than a dozen extensions examined under rules fixed in advance:
   - attention;
   - outline-shape encoder;
   - resolution;
   - epochs;
   - DySample;
   - dual encoder;
   - self-supervised pre-training;
   - noise-robust training;
   - and the earlier families.

   We can also show the headroom analysis that explains why none could move the ceiling. Reviewers ask "did you try X?", and the answer is yes for every common X, with numbers.
3. **What could still change the ceiling is new information, not a new model** (report 30, section 3):
   - lateral views;
   - CT-confirmed or second-reader labels;
   - more graded x-rays.

   That is future work, and it is the honest limitation the paper will state.

---

## 5. Next

The write-up was on hold while we pushed. The push has now reached its hard stop. The next step is your choice (card in the thread). My recommendation is to resume the paper:
- journal short list;
- Kaggle figures run (overlays, Grad-CAM, a deletion example);
- confusion matrices and ROC curves;
- manuscript.

---

## 6. Files

- Runs: `results/A3_selfpretrain/`, `results/S10_selfpretrain/`, `results/A3_elr/`, `results/S10_elr/` (NOTES.md filled; register lines 74–77)
- Statistics: `results/analysis/P_last_round_vs_backbone/`
- Tables: `results/analysis/P_last_round_table/` (new script `scripts/last_round_table.py`), `results/analysis/all_runs_table/`
