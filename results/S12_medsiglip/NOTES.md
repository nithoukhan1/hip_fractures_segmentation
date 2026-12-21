# Run notes: S12_medsiglip

**1. Why (purpose and hypothesis):** Baseline for the language-guided run (`Analysis/43` section 3, criterion 5): how well does MedSigLIP's own image encoder classify HUSJA-UA femurs, so that a gain of the text head can be told apart from a gain of MedSigLIP itself?

**2. What changed compared with the previous run** (config, code commit, data, folds): new classifier `cls:medsiglip_448`: MedSigLIP vision encoder (428.6 million parameters), only the last 2 of 27 blocks, the final norm, the attention-pooling head and a new linear layer trained (encoder parts at a quarter of the learning rate); 448 x 448; same data and folds, 60 epochs, batch 16, seed 2026; commit 3f10bdd. 212 min on T4 x2, 70 training min per fold, peak 4.2 GB.

**3. Result** (key numbers, and the file they come from): out of fold macro-F1 .686, accuracy 79.4%, fracture AUC .975, Garden I-II recall .246 (`summary.md`). Against the backbone: −.139, p < .001 (`results/analysis/P_language_guided/stats.md`). Test ensemble macro-F1 .666, accuracy 75.7%. Lowest of 62 five-fold runs on out-of-fold macro-F1. 215 errors, 87 of them fracture against no fracture.

**4. What we learnt** (did the hypothesis hold? anything surprising?): a medical foundation encoder that never saw hip or fracture x-rays, adapted only in its last blocks at 448 x 448, is far below a fully trained ConvNeXt at 768 x 512. Same pattern as DINOv3 and RAD-DINO earlier. Not memorised (last-epoch class loss .087).

**5. Decision / next step:** baseline only; criterion 5 of `Analysis/43` holds for `A3_text`. No follow-up run.
