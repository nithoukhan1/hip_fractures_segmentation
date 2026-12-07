# Run notes: N7_fracture_pretrained

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** Decision run of the Fracture-Pretrained ConvNeXt U-Net (Analysis/19 sections 4 and 6): wrist-fracture pretraining on GRAZPEDWRI-DX, then the ConvNeXt U-Net recipe on 5 folds and the test set; judged by Rule A (Analysis/19 section 6.1) (Step 46)

**2. What changed compared with the previous run** (config, code commit, data, folds): the ConvNeXt U-Net unchanged; only the starting weights: first 5 epochs on all 20,327 GRAZPEDWRI-DX wrist x-rays (fracture boxes as the mask, six findings on the class head; 50 min on both GPUs), then every hip fold starts from them (class head's last layer fresh); code f1e9fa2; 195 min on T4 x2.

**3. Result** (key numbers, and the file they come from): wrist stage held-out fracture AUC .991, box Dice .831 (`pretrain/pretrain_meta.json`; held-out split by image, because dataset.csv's patient column was not found). Hips out of fold: macro-F1 .810, accuracy 87.1%, Dice .768, AUC .995; test ensemble 84.8%, .748, Dice .732 (`summary.md`). Against the ConvNeXt U-Net out of fold: macro-F1 −.015 (p = .27), Dice −.008 (p < .001) (`results/analysis/N7_fracture_pretrained_vs_baselines/`).

**4. What we learnt** (did the hypothesis hold? anything surprising?): the wrist stage learnt fractures, but the hypothesis failed: the errors it aimed at did not fall (missed 25 against 19, location 34 against 34; grade 70 against 65); it fixed 8 of the 79 systematic errors and made 41 new ones; 102 of its 135 errors have probability > .9; the hip class head memorised even harder (class loss .0001 at epoch 60) (`results/analysis/N7_fpt_check/report.txt`).

**5. Decision / next step:** fails Rule A (`Analysis/19` section 6.1); see section 9. Stop and decide together with the person.
