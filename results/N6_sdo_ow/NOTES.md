# Run notes: N6_sdo_ow

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** Ablation of the Self-Distilled, Outline-Debiased ConvNeXt U-Net: outline-conflict weights only (Analysis/18 section 7.2); secondary (Step 45)

**2. What changed compared with the previous run** (config, code commit, data, folds): the decision run without self-distillation (outline-conflict weights only); code b6b690f; 146 min on T4 x2.

**3. Result** (key numbers, and the file they come from): out of fold macro-F1 .817, accuracy 88.2%, Dice .776; test ensemble 84.8%, .754 (`summary.md`). Against the ConvNeXt U-Net out of fold: macro-F1 −.008 (p = .56) (`results/analysis/N6_sdo_ow_vs_baselines/`).

**4. What we learnt** (did the hypothesis hold? anything surprising?): double weight on outline-conflicting femurs is simply memorised (class loss .0008 at epoch 60); grade errors 62 against 65, 3 of the 79 systematic errors fixed, 30 new errors.

**5. Decision / next step:** secondary (ablation); reported in `Analysis/18` section 9.
