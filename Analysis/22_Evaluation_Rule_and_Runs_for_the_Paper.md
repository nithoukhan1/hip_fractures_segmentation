# Report 22: the evaluation rule for the paper, and the five runs that complete it

**Date:** 2026-12-07 · **Step:** 50 · **Fixed before any of the runs below was launched.** The commit that adds this file is the proof of the order; nothing here is changed after a result is seen.

**Decision it follows:** on 2026-12-07 you chose Plan 1 of `Analysis/20`: a standard novel-method paper with **SLG-Net with region geometry** as the proposed method (`Analysis/21` is the full blueprint). You asked for the remaining runs: two more seeds of our method, one more ablation, a second seed of SegFormer-B2, and the FracAtlas test of our method, run in parallel in separate notebooks.

**How to read it.** Section 1 fixes what the proposed model is. Section 2 lists the five runs. Section 3 is the rule: what is measured, how it is tested, and which sentence the paper may write for each outcome. Section 4 is what will not be done. Section 5 says how today's code was checked to train the proposed model exactly as the frozen code did.

---

## 1. The proposed model is fixed now

- **Proposed model:** SLG-Net with region geometry. The ConvNeXt U-Net (encoder, decoder and mask), plus region pooling of the 1/32 encoder features inside the predicted outline, plus the eight measurements of the outline, read by one linear 6-class head (`Analysis/21` section 2). In the code it is the variant `A3` of `src/femurseg/slg.py`, with the settings frozen at the tag `A-v1-frozen`: teacher forcing over 30 epochs, end-to-end training, region pooling at 1/32 only.
- **This does not change after the new runs**, whatever they show. In particular, if the new ablation (geometry without region pooling) scores higher, it is reported as an ablation result and discussed, and the proposed model stays as fixed here.
- **The article name** is still to be chosen by you (`Analysis/21` section 6.4), because "SLG-Net" is already used by another paper. The name changes nothing in the runs.

## 2. The five runs

| Run (RUN name in the launcher) | What it is | Seed | Tests inside the run | Expected time |
|---|---|---|---|---|
| `A3_geometry_s3026` | the proposed model, second seed | 3026 | oracle, region deletion, then FracAtlas | ≈ 3.1 h |
| `A3_geometry_s4026` | the proposed model, third seed | 4026 | oracle, region deletion, then FracAtlas | ≈ 3.1 h |
| `A3G_geometry_no_region` | ablation: geometry **without** region pooling | 2026 (as the filed proposed model) | oracle, then FracAtlas | ≈ 2.5 h |
| `S09_segformer_b2_s3026` | SegFormer-B2, the strongest outside baseline, second seed | 3026 | FracAtlas | ≈ 2.9 h |
| `N_fracatlas_geometry` | FracAtlas test of the filed proposed model (`A3_geometry`, seed 2026) | – | FracAtlas only | ≈ 6 min |

About 11.7 h of Kaggle sessions in all (less than the 18 h estimated in `Analysis/20`, because the FracAtlas tests now run inside the training runs, and the ConvNeXt U-Net and YOLOv8s-seg are not retrained: see section 3.6).

**Why seeds 3026 and 4026 (not 2027 and 2028).** Each fold uses the run's seed plus the fold number. The filed model used 2026, so its folds used 2026 to 2030. A run with seed 2027 would reuse 2027 to 2030 for other folds. Seeds 3026 and 4026 share no number with any earlier run.

**Same recipe for all.** 768 × 512, 60 epochs, AdamW, the same folds (`splits/folds_v1.csv`), the same released test set, final weights, threshold by Youden's index on the out-of-fold predictions (`Analysis/21` section 3).

## 3. The rule

### 3.1 Primary endpoints
Out of fold, on all 1,043 femurs: **macro-F1** and **6-class accuracy**. The paper reports the proposed model as **the mean ± SD over its three seeds** (2026, 3026, 4026), and every seed separately in the supplement.

### 3.2 Comparison with each baseline (the main table)
- The baselines are the ten filed baseline runs (three YOLO segmenters, three image classifiers, four segmentation networks), each as filed. SegFormer-B2 is also reported as the mean of its two seeds.
- **Test per seed:** for each of the three seeds of the proposed model, the paired tests of `scripts/run_stats.py` against each of the ten baselines (randomisation test over x-rays for macro-F1, McNemar for accuracy, Wilcoxon for Dice, DeLong for AUC), with Holm correction across the ten baselines within each seed and endpoint.
- **The paper may write "significantly better than baseline X"** only if the Holm-adjusted p is below .05 **in at least two of the three seeds**, and the mean difference over the seeds is positive. For SegFormer-B2, both of its seeds must be beaten this way.
- **Otherwise the paper writes** "comparable to X" (when the mean difference is within ±.01 macro-F1, or no test is significant) or "numerically higher than X, not significant" (when the mean difference is positive and above .01).
- **Secondary (reported, no claim rests on it):** the three seeds averaged per femur (a seed ensemble) against each baseline, with the same tests.

### 3.3 Ablation (no pass or fail; every result is reported)
| Comparison | What it answers | How it is reported |
|---|---|---|
| Proposed model (seed 2026) vs `A3G_geometry_no_region` (seed 2026) | does region pooling add to the geometry? | difference with 95% interval and p, out of fold |
| `A3G_geometry_no_region` vs the ConvNeXt U-Net | does the geometry alone add to the backbone? | the same |
| The filed chain (`Analysis/21` section 4.4) | each component in turn | as filed, unchanged |

The paper's sentence follows the numbers: for example, "the geometry accounts for most of the gain" if `A3G_geometry_no_region` is within .01 of the proposed model, or "pooling and geometry are both needed" if removing pooling costs more than .01 and the proposed model is the higher one.

### 3.4 Explainability (region deletion)
- The deletion test runs in both new seeds. It is compared with the ConvNeXt U-Net's filed deletion run (`A1_m0_deletion`) by the rule already used for the full SLG-Net (`Analysis/06` section 13): on the fractured femurs that both models classify correctly, the share of correct decisions lost when the predicted region is blurred, paired, with the mid-p McNemar test.
- **The paper may write "the decision depends on the fracture region more than the backbone's"** only if the proposed model loses more, with p < .05, **in both seeds**, and each model's own control loses less than 5%.
- The oracle test (true outline given to the head) and the risk–coverage analysis are reported for all three seeds, with no pass rule.

### 3.5 FracAtlas (reported, no pass rule)
- For each of the three seeds of the proposed model, the ablation and both SegFormer-B2 seeds: fracture AUC (DeLong interval), and accuracy, sensitivity and specificity at the run's own HUSJA-UA threshold, with Dice on the fractured hips, as the earlier FracAtlas test reported them.
- Added, because the HUSJA-UA threshold does not transfer (`Analysis/20` section 7): **sensitivity at a fixed specificity of 0.90**, which compares how well the models rank the hips without depending on the threshold.
- FracAtlas has 23 fractured hips. The paper says so, and makes no claim of superiority on it.

### 3.6 The released test set (confirmation, no claim)
- The article's three metrics (fracture AUC, 6-class accuracy, Dice over detected fractures) plus macro-F1, for each seed as "one model" (mean of the 5 fold models) and as the 5-model ensemble, beside the article's published numbers.
- 210 femurs cannot separate differences of a few femurs (`Analysis/10`), so the test set confirms the out-of-fold picture and is not used for any claim of superiority.
- **Not retrained:** the ConvNeXt U-Net already has two trainings (`S10_m0_convnext_unet`, `A1_m0_deletion`), and the article's YOLOv8s-seg trails the proposed model by .09 macro-F1 out of fold, far beyond seed noise (under .005 in `C11_paperA_seed2`).

## 4. What will not be done
1. No setting is changed after a result is seen; no run is re-tuned.
2. No seed is dropped or replaced. A run that crashes is launched again with the same settings and the suffix `_r2`, and the crash is reported.
3. The proposed model is not changed (section 1).
4. The test set is not used for any choice.

## 5. Code check: today's code trains the proposed model exactly as the frozen code did

The filed proposed model was trained from the tag `A-v1-frozen` (`f96f84c`). The new runs start from `main`, which has changed since (new networks, the FracAtlas step, the ablation variant). To be sure the proposed model is trained the same way:
- `src/femurseg/slg.py` is unchanged since the tag, apart from the new ablation variant `A3G`, which does not touch the other variants;
- both code versions trained the proposed model on the synthetic test dataset (`tests/synthetic_data.py`, fold 0, 2 epochs, CPU, seed 2026), before and after the change of this step: **the per-case predictions are identical byte for byte** (out of fold, test set, and the oracle test; md5 `09909dc9…`, `214e9110…`, `b9a884f4…`, `cf1428ee…`). Only the logged seconds per epoch differ.
- New unit tests: `tests/test_slg.py::test_a3g_is_a3_without_region_pooling` (same trunk and geometry, head on [c, g] only, the decision loss still reaches the mask); `tests/test_kaggle_run.py` (the FracAtlas check before training and the FracAtlas test after training).

## 6. After the runs
File each zip through the inbox (`scripts/register_run.py`), then: the statistics of section 3 (`scripts/run_stats.py`), the deletion comparison (`scripts/run_interpretability.py`), the FracAtlas table including sensitivity at 0.90 specificity, and one report (`Analysis/23`) with the paper's tables. Only then do the figures and the manuscript start.
