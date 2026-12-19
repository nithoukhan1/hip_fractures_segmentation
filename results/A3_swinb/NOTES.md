# Run notes: A3_swinb

**1. Why (purpose and hypothesis):** New encoder, stage 1 (`Analysis/41` section 3): does a larger transformer encoder (Swin-Base, ImageNet-22k, 88 million parameters) lift MaskGeo-Net above the ConvNeXt backbone on HUSJA-UA?

**2. What changed compared with the previous run** (config, code commit, data, folds): only the encoder (Swin-Base instead of ConvNeXt-Tiny) of `A3_geometry`; same data, folds, 768 x 512, 60 epochs, batch 16 (micro-batch 4 x 4), seed 2026; commit a013222 (main after PR 50). 406 min on T4 x2, 132 training min per fold, peak 9.3 GB.

**3. Result** (key numbers, and the file they come from): out of fold macro-F1 .808, accuracy 87.3%, Dice (all fractured) .778 (`summary.md`). Against the backbone .825: −.017, p = .21; against MaskGeo-Net on ConvNeXt .838: −.029, p = .038 unadjusted (`results/analysis/P_new_encoders/stats.md`). Test ensemble macro-F1 .815 (backbone .779, p = .31). 132 errors against 116; 5 of the 62 hardest femurs right.

**4. What we learnt** (did the hypothesis hold? anything surprising?): no. A three-times-larger transformer encoder lowers macro-F1 (more wrong-location and wrong-grade errors); Dice is unchanged. Its class loss is still near zero by the last epoch (.006), so the labels are memorised as before.

**5. Decision / next step:** fails criteria 1, 2, 3 and accuracy of `Analysis/41` section 3; stage 2 (`S10_swinb`) not run. Architecture direction closed (`Analysis/42`).
