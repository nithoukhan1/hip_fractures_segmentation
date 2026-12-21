# Run notes: A3_text

**1. Why (purpose and hypothesis):** Language-guided run, stage 1 (`Analysis/43` section 3): does a class head that matches MaskGeo-Net's features to MedSigLIP text embeddings of written Garden and Evans class definitions lift MaskGeo-Net above the ConvNeXt backbone on HUSJA-UA?

**2. What changed compared with the previous run** (config, code commit, data, folds): only the class layer of `A3_geometry` (network variant `A3T`: scaled cosine similarity to six fixed class-text embeddings plus a per-class bias; 33.8 million parameters); same data, folds, 768 x 512, 60 epochs, batch 16, seed 2026; commit 3f10bdd (main after PR 51). Log: "Hugging Face access ok", so the real MedSigLIP text embeddings were used. 154 min on T4 x2, 49 training min per fold, peak 11.3 GB.

**3. Result** (key numbers, and the file they come from): out of fold macro-F1 .805, accuracy 87.6%, Dice (all fractured) .771, fracture AUC .983 (`summary.md`). Against the backbone .825: −.021, p = .11; against MaskGeo-Net .838: −.033, p = .009 (Holm .035), significantly worse; against the plain MedSigLIP classifier .686: +.118, p < .001 (`results/analysis/P_language_guided/stats.md`). Test ensemble macro-F1 .744. 129 errors against 116; Garden I-II recall .509 (MaskGeo-Net .684); 1 of the 62 hardest femurs right.

**4. What we learnt** (did the hypothesis hold? anything surprising?): no. The text head stops the labels being memorised (class loss in the last epoch .178 against .0007 for MaskGeo-Net) but accuracy falls, mostly on Garden I-II (10 femurs lost, none gained), whose written definition is close to the displaced neck fracture's. Fracture AUC also falls (−.012, p < .001). The deletion test still shows strong region dependence (72.7% of fractured decisions lost, control 0.4%).

**5. Decision / next step:** fails criteria 1, 2, 3 and accuracy of `Analysis/43` section 3 (only criterion 5 holds); stage 2 not built. Language-guided idea closed (`Analysis/44`).
