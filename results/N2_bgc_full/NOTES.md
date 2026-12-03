# Run notes: N2_bgc_full

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** Decision run of the Boundary-Guided Consensus Network (full method) on 5 folds and the test set, with the deletion test; judged by the pass rule fixed in Analysis/13 section 13 (Step 31)

**2. What changed compared with the previous run** (config, code commit, data, folds): the ConvNeXt U-Net plus frequency-aware skip fusion, edge-guided attention, boundary and signed-distance heads, and consensus-aware training (mean teacher, decay 0.995, correction from 40% of training). Settings fixed in `Analysis/13` section 13. Code `20b8355`, T4 x2, 485.4 min. The teacher is the saved and tested model.

**3. Result** (`results/analysis/N2_bgc_vs_mask_baselines/`, `results/analysis/standard_metrics_all_runs/`):
- Out of fold: Dice .781, IoU .664, macro-F1 .833, accuracy 923/1043, 12 of 680 fractures missed. ConvNeXt U-Net: .777, .658, .825, 922, 19 missed. Dice +.005 (bootstrap p = .061), against the second ConvNeXt U-Net run +.003 (p = .364).
- Dice on detected fractures only: .795, against .799 and .802. The gain comes from fewer missed fractures, not better outlines.
- Test ensemble: Dice .728, IoU .599, macro-F1 .768. ConvNeXt U-Net: .744, .611, .779. Dice −.015 (p = .018), the loss is in neck fractures (Garden I-II and III-IV).
- Deletion test: deleting the predicted region drops out-of-fold accuracy from 88.5% to 64.2% (control 88.4%).

**4. What we learnt:** the teacher correction worked (5–11% of border-band pixels overruled at onset, 1–2% at the end), but outline quality did not improve. The extra architecture follows the training outlines more closely and transfers worse to the differently drawn test outlines.

**5. Decision / next step:** fails the pass rule (out-of-fold gain below +.010; test Dice below .744). `Analysis/13` section 14. We stop and the person decides.
