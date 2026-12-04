# Run notes: N2_bgc_train

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** Decision run of the training changes only (consensus-aware targets, signed-distance and boundary supervision) on 5 folds and the test set; judged by the pass rule in Analysis/13 section 13 (Step 31)

**2. What changed compared with the previous run** (config, code commit, data, folds): the plain ConvNeXt U-Net architecture with the training changes only: consensus-aware targets (soft border band, mean teacher correction), signed-distance head and boundary supervision with Boundary DoU loss. Code `20b8355`, T4 x2, 285.2 min.

**3. Result** (`results/analysis/N2_bgc_vs_mask_baselines/`, `results/analysis/standard_metrics_all_runs/`):
- Out of fold: Dice .776, IoU .659, macro-F1 .821, accuracy 917/1043, 16 of 680 fractures missed. ConvNeXt U-Net: .777, .658, .825. Dice −.000 (p = .97), against the second run −.002 (p = .71).
- Test ensemble: Dice .746, IoU .614, macro-F1 .787. ConvNeXt U-Net: .744, .611, .779 (Dice +.002, p = .21).

**4. What we learnt:** the training changes alone leave the ConvNeXt U-Net exactly where it was. The teacher overruled 5–10% of border-band pixels at onset, about 1% at the end, with no effect on Dice.

**5. Decision / next step:** fails the pass rule (no out-of-fold gain; IoU not higher; not above the ConvNeXt U-Net). `Analysis/13` section 14. We stop and the person decides.
