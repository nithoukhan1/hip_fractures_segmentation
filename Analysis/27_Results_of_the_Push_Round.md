# Report 27: results of the push round (can MaskGeo-Net be pushed further?)

**Date:** 10 December 2026 · **Step:** 55 · **Plan and rule:** report 26, section 9 (fixed before any run)
**Tables:** `results/analysis/P_push_round_table/push_round.md` (built by `scripts/push_round_table.py`)
**Paired statistics:** `results/analysis/P_push_round_vs_backbone/stats.md` (built by `scripts/run_stats.py`)

---

## 0. The outcome in one paragraph

Three of the four planned candidates finished and were filed:
- MaskGeo-Net with mask-guided attention pooling;
- MaskGeo-Net with an outline-shape encoder;
- MaskGeo-Net at the larger input of 768 × 1152.

**None of the three passes the rule.** Their out-of-fold macro-F1 is .811, .820 and .817. The bar was .850, and all three are **below** MaskGeo-Net's own seed 2026 (.838). None is significantly different from the backbone (p = .26, .66 and .53). None reaches .840, so **the stop rule allows no second round** for these ideas.

As you asked ("if we didn't succeed after a few tries, continue the current idea"), **MaskGeo-Net stays exactly as it is.** The three candidates go into the supplement as "extensions examined".

**Update, 10 December, later the same day:** the fourth candidate, 100 epochs (`A3_geometry_e100`), arrived and was filed (register line 68). It **fails too**: macro-F1 .810, accuracy 87.3%, Dice .772, p = .23 against the backbone (section 10).

---

## 1. Step 1: what arrived, and what each file really is

| File in `results\_inbox\filed\` on your PC | Date on the file | What it is |
|---|---|---|
| `results_A3A_attention_pool.zip` | 10 December | **New:** MaskGeo-Net + mask-guided attention pooling |
| `results_A3S_shape_encoder.zip` | 10 December | **New:** MaskGeo-Net + outline-shape encoder |
| `results_A3_geometry_1152.zip` | 10 December | **New:** MaskGeo-Net at 768 × 1152 |
| `results_A3_geometry_s3026.zip` | 8 December | **Not new.** This is the second MaskGeo-Net seed (3026) from the paper runs. It was filed on 8 December (register line 61) and is unchanged since then (same size and date) |
| `results_A3_geometry_e100.zip` | 10 December (sent later the same day) | **New:** MaskGeo-Net trained 100 epochs (section 10) |

**What to check on Kaggle:** whether the version for `RUN = "A3_geometry_e100"` was launched, and whether it finished. It needs about 4 hours. If it ran, download `results_A3_geometry_e100.zip` from that version's Output tab. If it did not run, see section 8.

---

## 2. Step 2: checks that the three runs are sound

All three runs passed every check:
1. **Exit code 0, all five folds done.** No fold was skipped or failed, and all 53 files of each run are present.
2. **The right code.** Every run used commit `7cc3cec`, which is the merge of the push-round pull request (#44). That is the code in which MaskGeo-Net was verified bit-identical and the two new modules were tested.
3. **The right settings** (from `run_meta.json`):
   - seed 2026, the same five folds, 60 epochs, effective batch 16;
   - region pooling at 1/32;
   - the oracle test;
   - only the one planned change per candidate.
4. **Run times as planned:**
   - attention pooling: 151 min;
   - shape encoder: 150 min;
   - 768 × 1152: 337 min (planned about 5.5 h).

   For comparison, MaskGeo-Net seed 2026 took 143 min.
5. **Filed** with `scripts/register_run.py`: register lines 65, 66 and 67 in `results/EXPERIMENTS.md`, with folders `results/A3A_attention_pool/`, `results/A3S_shape_encoder/` and `results/A3_geometry_1152/`.

---

## 3. Step 3: the pass rule, criterion by criterion

The rule (report 26, section 9.4) was fixed before any run. A candidate passes stage 1 only if **all four** hold:

| Candidate | Macro-F1 (95% interval) | ≥ .850? | Difference vs backbone | p < .05? | 6-class accuracy | ≥ 88.4%? | Dice (all fractures) | ≥ .767? | Stage 1 |
|---|---|---|---|---|---|---|---|---|---|
| MaskGeo-Net + mask-guided attention pooling | .811 (.777–.841) | **no** | −.014, p = .26 | **no** | 87.8% | **no** | .770 | yes | **fails** |
| MaskGeo-Net + outline-shape encoder | .820 (.785–.850) | **no** | −.006, p = .66 | **no** | 88.4% | yes | .770 | yes | **fails** |
| MaskGeo-Net at 768 × 1152 input | .817 (.781–.848) | **no** | −.009, p = .53 | **no** | 87.9% | **no** | .767 | yes | **fails** |

**How each number was made:**
- **Macro-F1:** out of fold, 1,043 femurs. The interval resamples whole x-rays 2,000 times.
- **Difference vs backbone:** the paired randomisation test, swapping the two models' predictions per x-ray, 5,000 times.
- **Accuracy:** at each run's own out-of-fold threshold.
- **Dice:** all fractures, with a missed fracture counted as 0.

**Stop rule:** a second round needs a candidate at macro-F1 ≥ .840. The best candidate reached .820, so **no second round**.

---

## 4. Step 4: every metric, ranked (best value in bold)

Rows are ranked by macro-F1. MaskGeo-Net's three seeds, the backbone and SegFormer-B2 are included for context.

### 4.1 Out of fold (1,043 femurs)

| Rank | Model | AUC | 6-class accuracy | Macro-F1 | Kappa | Garden I-II recall | Dice (all fractures) |
|---|---|---|---|---|---|---|---|
| 1 | MaskGeo-Net (proposed), seed 2026 | **.996** | **88.9%** | **.838** | **.854** | **.684** | **.777** |
| 2 | MaskGeo-Net (proposed), seed 4026 | **.996** | 88.5% | .827 | .848 | .579 | .768 |
| 3 | ConvNeXt U-Net (backbone) | .995 | 88.4% | .825 | .847 | .544 | **.777** |
| 4 | MaskGeo-Net (proposed), seed 3026 | **.996** | 87.7% | .821 | .839 | .649 | .774 |
| 5 | MaskGeo-Net + outline-shape encoder | .995 | 88.4% | .820 | .847 | .544 | .770 |
| 6 | SegFormer-B2, seed 2026 | .994 | 87.9% | .817 | .841 | .579 | .766 |
| 7 | MaskGeo-Net at 768 × 1152 input | **.996** | 87.9% | .817 | .840 | .579 | .767 |
| 8 | MaskGeo-Net + mask-guided attention pooling | .993 | 87.8% | .811 | .839 | .561 | .770 |

The full table, with sensitivity, specificity, balanced accuracy, Dice (detected) and IoU, is Table 2 of `push_round.md`.

### 4.2 F1 per class, out of fold

| Rank | Model | Macro-F1 | No fracture | Neck Garden I-II | Neck Garden III-IV | Pertroch. Evans I-II | Pertroch. Evans III-V | Subtrochanteric |
|---|---|---|---|---|---|---|---|---|
| 1 | MaskGeo-Net (proposed), seed 2026 | **.838** | .968 | **.696** | **.913** | **.785** | .849 | .813 |
| 2 | MaskGeo-Net (proposed), seed 4026 | .827 | .965 | .688 | .905 | .764 | .859 | .781 |
| 3 | ConvNeXt U-Net (backbone) | .825 | .970 | .620 | .906 | .752 | .861 | **.844** |
| 4 | MaskGeo-Net (proposed), seed 3026 | .821 | **.971** | .661 | .903 | .742 | .840 | .812 |
| 5 | MaskGeo-Net + outline-shape encoder | .820 | .966 | .633 | .900 | .775 | **.863** | .781 |
| 6 | SegFormer-B2, seed 2026 | .817 | .963 | .623 | .909 | .755 | .855 | .800 |
| 7 | MaskGeo-Net at 768 × 1152 input | .817 | .964 | .653 | .902 | .750 | .851 | .781 |
| 8 | MaskGeo-Net + mask-guided attention pooling | .811 | .969 | .621 | .897 | .762 | .849 | .769 |

**What this shows:**
- **None of the three changes helped the hardest class.** On neck Garden I-II, the three MaskGeo-Net seeds score F1 .661–.696; the candidates score .621–.653, which is back near the backbone's .620.
- **No candidate improves the grade errors either.** Out of fold:
  - MaskGeo-Net seed 2026 makes 60 grade errors;
  - the candidates make 67 (attention pooling), 56 (shape encoder) and 61 (768 × 1152);
  - but the shape encoder gains its 4 fewer grade errors back as 7 more location errors.

### 4.3 Each candidate against MaskGeo-Net seed 2026 (same seed, same folds)

| Candidate | Macro-F1 difference (95% interval) | p | p (Holm, across the 3) |
|---|---|---|---|
| MaskGeo-Net + mask-guided attention pooling | −.026 (−.052 to .000) | .047 | .142 |
| MaskGeo-Net + outline-shape encoder | −.018 (−.042 to +.005) | .151 | .236 |
| MaskGeo-Net at 768 × 1152 input | −.021 (−.048 to +.005) | .118 | .236 |

After correction for three comparisons, none of the candidates is significantly worse than MaskGeo-Net, and none is better. All three point **down**.

---

## 5. Step 5: why each candidate did not help (what the runs tell us)

### 5.1 The common reason: the training labels are already learned by epoch 40

The classification loss on the training femurs at epoch 40 is below .013 in **every fold of every candidate**. It is below .006 for MaskGeo-Net, as we found in report 26. All four models already fit the training grades almost perfectly, so extra modelling power cannot lower the training error further. What decides out-of-fold macro-F1 is how well the model **generalises** on the 6 classes, and report 18 showed that most remaining errors are the same femurs for almost every network. Part of that is label disagreement: Garden readers agree only at kappa .18–.73. Adding parameters on 1,043 femurs gives the model more ways to memorise those femurs, not fewer errors.

### 5.2 Mask-guided attention pooling (lowest, .811)

This adds 4 learned "queries" (about 0.2 million weights) that each pick their own part of the region.

- **Fold to fold it is the least stable:** .771 to .846, against .827 to .847 for MaskGeo-Net seed 2026.
- **The oracle test** gives +.023 with the true outline, against +.008 for MaskGeo-Net.

So the extra region summaries lean **more** on the exact outline. When the predicted outline is imperfect (Dice about .77), they add noise rather than detail.

### 5.3 Outline-shape encoder (.820, level with the backbone)

The oracle test is the most interesting result of the round. **With the true outline, this model reaches .849**, the highest oracle value of any model: +.029 over its own outline. In other words, **shape does carry grade information, but only if the outline is accurate.** With the predicted outline it loses that gain.

This matches report 14: Dice on this dataset is capped by how the outlines were drawn. It is also a useful sentence for the discussion of the paper (section 7). It points to segmentation quality, not the classifier head, as the limit of mask-guided classification on this dataset.

### 5.4 768 × 1152 input (.817)

This confirms the earlier fold-0 screen (report 26, section 1.3): a larger input does not help classification here. It took 2.4 times the training time (337 vs 143 min), and Dice did not improve either (.767 vs .777). This answers your question about image size with a measured five-fold result, not only with the literature. **512 × 768 is the better choice**, and we can now say so in the paper.

---

## 6. The released test set (reported honestly, not used to judge)

The rule is judged out of fold, because the test set is the final, untouched check. For completeness:
- **One model** (mean of the 5 fold models): all models sit within .776–.797 macro-F1 (Table 3 of `push_round.md`):
  - candidates .781, .788 and .789;
  - MaskGeo-Net seeds .782, .788 and .797;
  - backbone .776.
- **Five-fold ensemble:**
  - attention pooling .810 and 768 × 1152 .809 rank first and second;
  - the shape encoder ranks last (.758);
  - neither difference with MaskGeo-Net is significant (p = .33 and .44).

The test set has only 16 neck Garden I-II femurs, so one or two femurs change the ensemble ranking. The one-model mean shows no real difference. We do **not** pick a model on the test set: that would be selecting on the final check.

---

## 7. What this means for the paper

1. **MaskGeo-Net stays as it is.** No module is added, and no table, figure or statistic of reports 23–25 changes.
2. **The supplement gets one table, "Extensions examined"** (Table 1 and Table 2 of `push_round.md`). Suggested text:
   > "Three extensions were examined under a pass rule fixed in advance (macro-F1 ≥ .850 and a significant gain over the backbone): mask-guided attention pooling with four learned queries, a learned outline-shape encoder, and a 768 × 1152 input. None improved out-of-fold macro-F1 (.811, .820, .817, vs .838 for MaskGeo-Net with the same seed), so the simpler design was kept."

   Reviewers value this. It shows the design was not chosen by luck, and that simpler is better here.
3. **Two answers for reviewers now rest on our own data:**
   - **Image size:** 768 × 1152 gave no gain on five folds and took 2.4 times longer (section 5.4).
   - **Why mask-guided classification has a ceiling:** with true outlines, the shape-aware model reaches .849 (section 5.3). Better outlines, not a bigger head, are the way forward. That is a good "future work" line.
4. **The 100-epoch question** stays open until `A3_geometry_e100` is filed (section 8). Until then, the defence of 60 epochs is the training-loss evidence: the loss is below .006 by epoch 40 in every fold.

---

## 8. What you do next

1. **The 100-epoch run.** Either:
   - **launch it** (if it was not run): in the launcher notebook set `RUN = "A3_geometry_e100"`, `BRANCH = "main"`, then Save Version → Save & Run All (Commit), about 4 h; then put `results_A3_geometry_e100.zip` in `results\_inbox\`. I file it and judge it by the same rule. If it passes stage 1, the backbone and SegFormer-B2 are retrained with 100 epochs before any claim (report 26, section 9.4);
   - or **close the round without it**, and report 60 epochs with the training-loss evidence.

   Running it does not hold up the next steps, which go on in parallel.
2. **Then the paper work continues as planned in report 25:**
   - the journal short list;
   - the Kaggle figures run (outline overlays, Grad-CAM for MaskGeo-Net and the backbone, a deletion example, geometry drawn on a real outline);
   - confusion matrices and ROC curves from the saved predictions;
   - the manuscript.

---

## 9. Files of this step

| File | What it is |
|---|---|
| `results/A3A_attention_pool/`, `results/A3S_shape_encoder/`, `results/A3_geometry_1152/` | The three filed runs (metrics, per-femur predictions, training curves, oracle test, NOTES.md) |
| `results/EXPERIMENTS.md` | Register lines 65–67 |
| `results/analysis/P_push_round_vs_backbone/` | Intervals and paired tests (each candidate vs the backbone and vs MaskGeo-Net seed 2026) |
| `results/analysis/P_push_round_table/` | The seven tables of this report (ranked, best value in bold) and their numbers in JSON |
| `scripts/push_round_table.py` | Builds those tables from the filed runs |

---

## 10. Update: the 100-epoch run (filed later on 10 December)

`A3_geometry_e100`: same code (commit `7cc3cec`), seed 2026, 100 epochs with teacher forcing over 50, exit code 0, 234 min, register line 68.

| Check of the pass rule | Value | Passes? |
|---|---|---|
| Macro-F1 ≥ .850 | .810 (.774–.841) | **no** |
| p < .05 against the backbone | −.015, p = .23 | **no** |
| 6-class accuracy ≥ 88.4% | 87.3% | **no** |
| Dice (all fractures) ≥ .767 | .772 | yes |

- Against MaskGeo-Net trained 60 epochs (seed 2026): −.028 macro-F1 (p = .029; .118 after Holm across the four candidates).
- The training classification loss is .0001–.0022 at epoch 40 and .0000–.0116 at epoch 100. The extra 40 epochs only fit the training grades more tightly.
- Errors out of fold: detection 31, location 34, grade 67 (60 epochs: 23, 33, 60).

**Meaning:** longer training makes MaskGeo-Net slightly worse, not better. This is the measured answer to "why 60 epochs": 60 is enough, and 100 overfits the labels. All four tables in `push_round.md` now include this run. **All four push-round candidates fail; no second round is allowed by the stop rule.** What comes next is report 28.
