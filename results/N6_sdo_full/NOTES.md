# Run notes: N6_sdo_full

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** Decision run of the Self-Distilled, Outline-Debiased ConvNeXt U-Net (Analysis/18 sections 5 and 7) on 5 folds and the test set; judged by Rule A (Analysis/18 section 7.1) (Step 45)

**2. What changed compared with the previous run** (config, code commit, data, folds): the ConvNeXt U-Net unchanged; only the class loss: progressive self-distillation (final weight 0.8) and class-loss weight 2 for training femurs whose grade an outline-only model gets wrong (in fold 0: 61 of 249 neck and 73 of 266 pertrochanteric training femurs); code b6b690f; 150 min on T4 x2.

**3. Result** (key numbers, and the file they come from): out of fold macro-F1 .809, accuracy 87.6%, Dice .774, AUC .994; test ensemble 85.7%, .780, Dice .736 (`summary.md`). Against the ConvNeXt U-Net out of fold: macro-F1 −.016 (p = .24), Dice −.003 (p = .12) (`results/analysis/N6_sdo_full_vs_baselines/`).

**4. What we learnt** (did the hypothesis hold? anything surprising?): the hypothesis failed: the class head still memorised the training grades (hard-label class loss .0012 at epoch 60 against .0016), it fixed 2 of the 79 systematic errors and made 32 new ones, and 89 of its 129 errors still have probability > .9 (`results/analysis/N6_sdo_check/report.txt`).

**5. Decision / next step:** fails Rule A (`Analysis/18` section 7.1); see section 9. Stop and decide together with the person.
