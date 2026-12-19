# Run notes: A3_mambavision

**1. Why (purpose and hypothesis):** New encoder, stage 1 (`Analysis/41` section 3): does a Mamba encoder (MambaVision-Tiny, hybrid Mamba-transformer, 32 million parameters) lift MaskGeo-Net above the ConvNeXt backbone on HUSJA-UA?

**2. What changed compared with the previous run** (config, code commit, data, folds): only the encoder (MambaVision-Tiny instead of ConvNeXt-Tiny) of `A3_geometry`; selective scan in plain PyTorch (float32); same data, folds, 768 x 512, 60 epochs, batch 16 (micro-batch 16), seed 2026; commit a013222. 182 min on T4 x2, 59 training min per fold, peak 11.6 GB.

**3. Result** (key numbers, and the file they come from): out of fold macro-F1 .786, accuracy 85.4%, Dice (all fractured) .756 (`summary.md`). Significantly LOWER than the backbone (−.039, p = .015; Holm across the 4 pairs .044) and than MaskGeo-Net on ConvNeXt (−.051, p < .001); Dice lower than both (p < .001) (`results/analysis/P_new_encoders/stats.md`). Test ensemble macro-F1 .790 (backbone .779, p = .74). 152 errors against 116; missed fractures 27 against 13; 4 of the 62 hardest femurs right.

**4. What we learnt** (did the hypothesis hold? anything surprising?): no. The Mamba encoder is worse on every out-of-fold measure, in line with the 2025 benchmarks where convolutional networks match or beat Mamba models on medical images.

**5. Decision / next step:** fails all four criteria of `Analysis/41` section 3; stage 2 (`S10_mambavision`) not run. Architecture direction closed (`Analysis/42`).
