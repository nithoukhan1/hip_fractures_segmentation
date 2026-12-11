# Run notes: A3_segformer

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** MaskGeo-Net on a SegFormer-B2 trunk (Analysis/33): stage 1, seed 2026, oracle and deletion tests, FracAtlas

**2. What changed compared with the previous run** (config, code commit, data, folds): trunk `--net slg:mit_b2:A3`: SegFormer-B2 encoder and all-MLP decoder with a binary fracture mask, MaskGeo-Net heads (global context with a new LayerNorm, region pooling at 1/32, 8 geometry measurements); recipe of MaskGeo-Net, seed 2026 (code commit d9893a4); oracle and deletion tests, FracAtlas; 166 min.

**3. Result** (key numbers, and the file they come from): out of fold macro-F1 .791, accuracy 86.2%, Dice .765, Garden I-II recall .526; against the plain-head SegFormer-B2 −.014 (p = .28); against SegFormer-B2 seed 2026 −.026 (p = .07); against MaskGeo-Net seed 2026 −.047 (p < .001) (`results/analysis/P_segformer_trunk_stage1/`). Released mask (oracle) .814. Test ensemble .783. FracAtlas: accuracy .939, specificity .944, sensitivity .913, AUC .974; against the plain-head SegFormer-B2 33 hips only it got right against 1 (McNemar p < .001, `results/analysis/P_fracatlas_heads/`).

**4. What we learnt** (did the hypothesis hold? anything surprising?): in-domain, the heads did not help on this trunk (the SegFormer mask is coarser, Dice .765, and the heads gain only .023 even with the released mask); systematic errors 60 of 62 as every run. On the unseen hospital the heads remove most of the plain head's false alarms, as on ConvNeXt.

**5. Decision / next step:** fails stage 1 of Analysis/33 section 4 on all three criteria; the SegFormer-trunk direction stops (Analysis/34). The FracAtlas result joins the external-validation evidence of MaskGeo-Net.
