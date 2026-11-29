# Run notes: N1_segzoom

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** the segment-and-zoom network on 5 folds and the test set, chosen by the person after the fold-0 screening (`Analysis/11` section 7.5), where it came closest but missed the pass mark (+.013 macro-F1 against +.02). Hypothesis: on all 1,043 femurs it beats the ConvNeXt U-Net (section 4.2, step 4: significant gain in accuracy and macro-F1, no loss in Dice, the test set going the same way).

**2. What changed compared with the previous run** (config, code commit, data, folds): as `N_segzoom_fold0` (seed 2026), now 5 folds and the test set, with the oracle and region-deletion tests. Code `0ed00ca`, T4 x2, 213.7 min.

**3. Result** (`results/analysis/N1_segzoom_vs_baselines/`, `results/analysis/standard_metrics_all_runs/`):
- Out of fold: 923/1043 = .885, macro-F1 .833, Dice .781, AUC .995. ConvNeXt U-Net: 922, .825, .777, .995. Differences +.007 macro-F1 (p = .53), +.005 Dice (p = .40).
- Test ensemble: 178/210 = .848, macro-F1 .764, Dice .743. ConvNeXt U-Net: 182, .779, .744.
- Explainability: the crop holds the fracture centre in 680 of 680 fractured femurs (out of fold); deletion of the predicted region drops accuracy 88.5% to 60.0% (control 88.3%); oracle 88.7%.

**4. What we learnt:** the segment-and-zoom network ties with the ConvNeXt U-Net; it does not outperform it. It is significantly better than YOLOv8s-seg out of fold on every endpoint, not on the test set. Its explanation (the crop) is reliable.

**5. Decision / next step:** the claim "outperforms our baselines" fails (`Analysis/11` section 7.6). The person decides how the paper goes on; its FracAtlas test needs its weights (run `N_fracatlas_segzoom`).
