# Run notes: N5_raddino_unet

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** Decision run of the RAD-DINO U-Net (Analysis/17 section 9) on 5 folds and the test set; judged by Rule A for three models (Analysis/17 section 9.1) (Step 43)

**2. What changed compared with the previous run** (config, code commit, data, folds): new network (`vit:rad-dino`, src/femurseg/vitunet.py): the RAD-DINO ViT-B/14 chest-radiograph encoder with a U-Net-style decoder, encoder at a quarter of the learning rate; code e6b29b9; 415 min on T4 x2.

**3. Result** (key numbers, and the file they come from): out of fold macro-F1 .784, accuracy 86.2%, Dice .758, AUC .993; test ensemble 82.4%, .756, Dice .723 (`summary.md`). Against the ConvNeXt U-Net out of fold: macro-F1 −.041 (p = .012, lower) (`results/analysis/N5_raddino_unet_vs_baselines/`).

**4. What we learnt** (did the hypothesis hold? anything surprising?): the hypothesis failed: detection as good as the ConvNeXt U-Net (20 missed) but more location (46) and grade (72) errors; chest-only pretraining and 14-pixel patches are the likely causes.

**5. Decision / next step:** fails Rule A for three models (`Analysis/17` section 9.1); see section 10. Stop and decide together with the person.
