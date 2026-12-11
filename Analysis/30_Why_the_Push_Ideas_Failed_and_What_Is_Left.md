# Report 30: why every push idea failed, what we are missing, and what is left to try

**Date:** 10 December 2026 · **Step:** 58
**Your questions (10 December):** "First tell me where all the new ideas in the pushing phase failed. What does the analysis say? … we must do something to push results and then at least make it better than its backbone. What options do we have? What are we missing? Architecture, training or data level? … try something completely new like unsupervised … get inspiration from top CVPR or other medical AI journal articles."
**Result:** the last round ran on 10–11 December; neither arm passed. See report 32.
**Builds on:** reports 17, 18, 26–29; the all-runs table `results/analysis/all_runs_table/` (49 five-fold runs); a new headroom analysis, `results/analysis/P_headroom_check/` (script `scripts/headroom_check.py`).

---

## 0. The short answer

1. **All six push ideas failed for the same reason.** Each one changed *how* the network reads the image:
   - attention pooling;
   - the outline-shape encoder;
   - 768 × 1152 input;
   - 100 epochs;
   - DySample;
   - the dual encoder.

   None of them added *new information*, and the limit on this dataset is information, not the network (section 1).

2. **New today: we measured how much room is left (section 2).**
   - Across the 38 strong five-fold runs we have, **62 femurs are wrong in at least 90% of runs**, whatever the network.
   - If you combine all 38 networks by majority vote, macro-F1 reaches only **.844**.
   - To be *significantly* better than its backbone (.822 mean), MaskGeo-Net needs about **.847 or more**. The 95% interval of the paired difference is about ±.025.
   - So a single network would have to beat the combined vote of every network we have ever trained.
   - No change to the architecture or training on the same images and labels is likely to do that.

3. **What we are missing is information that HUSJA-UA does not release** (section 3):
   - the lateral view;
   - labels confirmed by CT or by a second reader;
   - patient identifiers;
   - more graded images.

   The best recent Garden study (Yang et al., *Scientific Reports* 2025) had AP plus lateral views and CT-confirmed labels. On AP alone, specialists agree on Garden grade with kappa of only .03–.56.

4. **Literature, level by level (section 4).**
   - **Architecture level:** exhausted. We have now tried attention 7 ways, 5 encoders, upsampling, resolution, zoom, a comparison with the other hip, and a dual encoder.
   - **Training level:** two directions remain untried.
     - Noise-robust training: early-learning regularisation (NeurIPS 2020).
     - Self-supervised pre-training on our own x-rays: masked image modelling (ConvNeXt V2, CVPR 2023; SparK, ICLR 2023; Zhou et al. 2023).
   - **Data level:** semi-supervised learning (FixMatch, UniMatch) needs unlabelled adult hip x-rays. We found no openly downloadable set, and FracAtlas must stay unseen as our external test.

5. **My honest recommendation (sections 5–7).**
   - If you still want to push, run **one last "completely new" round** that tests the two untried directions you asked about. Each is applied to **both** MaskGeo-Net and its backbone, so that a reviewer cannot say the gain came from the recipe.
   - That is 4 runs, about 14 GPU hours, under a pass rule fixed now.
   - The chance that it passes is about **1 in 12**.
   - In parallel, start writing the paper with a framing that does **not** need a win over the backbone. Top journals publish this framing when the model is interpretable by design and its explanation is proven (section 6).
   - If the round fails, the method is final.

---

## 1. Step 1: why each push idea failed

All numbers are out-of-fold macro-F1 on 1,043 femurs. MaskGeo-Net seed 2026 = .838; backbone mean of three seeds = .822; pass needed .850.

| Idea | Result | What it changed | Why it failed (measured) |
|---|---|---|---|
| Mask-guided attention pooling | .811 | Replaced the fixed average over the fracture region with learned attention weights | The attention weights are learned from the same 840 labelled femurs per fold. By epoch 40, training loss is below .013 in every fold, so the attention memorised the training grades instead of finding new evidence. The simple fixed average generalised better |
| Outline-shape encoder | .820 | A small network reads the shape of the predicted outline | With the **true** outline it reaches .849 (+.029). With the **predicted** outline it gains nothing. The limit is outline quality, and outline quality is fixed by the annotation style (99.7% of Dice variance comes from the femur, 0.3% from the network) |
| 768 × 1152 input | .817 | 2.25 × more pixels | The grade cues are already visible at 512 × 768. More pixels give more detail to memorise with the same labels; 2.4 × the time. The base article also found accuracy fell from 84.4% at 1024 to 81.9% at 1536 |
| 100 epochs | .810 | 40 more epochs | The training grades are memorised by epoch 40. The extra epochs only fit the training labels more tightly |
| DySample (learned upsampling) | .834 | Sharper decoder upsampling | Dice did not move (.771 against .773) because outlines are limited by annotation style. The classification is level with MaskGeo-Net (−.004, p = .71) |
| Dual encoder (ConvNeXt + SegFormer MiT-B2) | .793 | Added a second encoder of 24.7 million weights | Twice the encoder capacity on 840 femurs per fold means more memorisation. It is significantly **lower** than MaskGeo-Net (p = .002). This is the same pattern as the Peer-Distilled network (.755) |

**What the analysis says overall.** Every idea gave the network more ways to fit the same 840 labelled femurs. None gave it information it did not already have.

Our three measured limits explain all six results:
- the outline ceiling (.835–.849, even with the true outline);
- memorisation by epoch 40;
- the low agreement of specialists on the grade.

The new analysis in section 2 shows that these limits apply to **every** network we have trained, not only to MaskGeo-Net.

---

## 2. Step 2: new analysis. How much room is left above the backbone?

`scripts/headroom_check.py` reads the out-of-fold decisions of all 49 five-fold runs. It keeps the **38 strong runs** (macro-F1 ≥ .80), then asks, for every femur, how many of those runs classify it correctly. Output: `results/analysis/P_headroom_check/headroom.md`.

### 2.1 Three kinds of error

| Model | Macro-F1 | Errors | Systematic (≥ 90% of runs wrong) | Shared (50–90% wrong) | Model-specific (< 50% wrong) |
|---|---|---|---|---|---|
| MaskGeo-Net, seed 2026 | .838 | 116 | 62 | 35 | 19 |
| MaskGeo-Net, seed 3026 | .821 | 128 | 62 | 40 | 26 |
| MaskGeo-Net, seed 4026 | .827 | 120 | 61 | 44 | 15 |
| Backbone, seed 2026 | .825 | 121 | 62 | 40 | 19 |
| Backbone, seed 3026 | .822 | 125 | 62 | 39 | 24 |
| Backbone, seed 4026 | .820 | 124 | 62 | 41 | 21 |

- **About half of every model's errors (61–62) are systematic.** Almost every network, whatever its design, gets these femurs wrong.
- MaskGeo-Net and its backbone have **the same systematic errors**. They differ only in the 35–70 shared and model-specific errors, which depend mostly on the random seed.

### 2.2 What the systematic errors are

| True class → class most runs give | Femurs |
|---|---|
| Evans I-II ↔ Evans III-V (stable against unstable trochanteric) | 22 |
| Neck fracture ↔ trochanteric fracture (fracture at the border of the two regions) | 17 |
| Garden I-II ↔ Garden III-IV (undisplaced against displaced) | 9 |
| Fracture ↔ no fracture | 10 |
| Subtrochanteric → trochanteric | 4 |

These are exactly the decisions where specialists disagree:
- stable against unstable trochanteric: kappa .27;
- Evans grade: kappa about .5;
- Garden grade on AP alone: kappa .03–.56 (Yang et al. 2025; Win et al. 2025).

**The systematic errors are therefore most likely ambiguous or debatable labels, or cases the AP view cannot decide.** They are not network mistakes that a better design can fix.

### 2.3 The ceilings

| What is fixed | Backbone macro-F1 becomes |
|---|---|
| Nothing (today) | .820–.825 |
| Every model-specific error (a perfect "seed lottery") | .853–.858 |
| Majority vote of all 38 strong networks | **.844** |
| Every error that at least 10% of networks get right | .917 (impossible in practice: it needs to know in advance which network is right) |

**What significance needs.** In the seed-matched comparisons of report 29, the 95% interval of the paired difference (MaskGeo-Net minus backbone) is about ±.025:

| Seed | Difference | 95% interval | p |
|---|---|---|---|
| 2026 | +.012 | −.012 to +.036 | .31 |
| 3026 | −.001 | −.026 to +.026 | .96 |
| 4026 | +.007 | −.020 to +.033 | .58 |

So MaskGeo-Net needs about **+.025**, or **≈ .847**, to be significantly above its backbone. That is **above the .844 that all 38 networks reach together.**

**Conclusion of the analysis.** On these images and these labels, no single network, from any architecture or training recipe, is likely to be significantly better than this backbone on macro-F1. Dice has the same problem in a stronger form: the network explains 0.3% of its variance.

This is a property of the dataset, not a weakness of MaskGeo-Net. It is also why ten different methods over three weeks all ended level.

---

## 3. Step 3: what we are missing

| Missing information | Why it matters | Evidence | In HUSJA-UA? |
|---|---|---|---|
| **Lateral view** | Garden displacement and posterior comminution (Evans) are judged on the lateral view | Yang et al., *Sci Rep* 2025: AP + lateral, CT-confirmed labels → Garden I-II vs III-IV accuracy 89.6%, AUC .93 (1,588 patients) | No (AP only) |
| **CT-confirmed or multi-reader labels** | Removes the label noise behind the 62 systematic errors | Garden on AP: kappa .03–.56; Evans .47–.54; stable/unstable .27 | No (one label per femur) |
| **Patient identifiers** | Proper grouping and more honest folds | Our folds are grouped by x-ray | No |
| **More graded images** | The lever in every strong hip study | Akbarian et al. 2024: 6,361 x-rays; Zheng et al. 2025: 5,168; ours 701 | No public set with Garden and Evans grades |
| Unlabelled adult hip x-rays | Would allow semi-supervised learning | See section 4.3 | None openly downloadable found; FracAtlas is our external test |

**Answer to "architecture, training or data level?":** the real lever is at the **data level** (new information). That is exactly what we cannot get within this project. Architecture is exhausted. Training has two untried directions with small but non-zero chances (section 4.2).

---

## 4. Step 4: the literature, level by level

### 4.1 Architecture level: exhausted

| Direction | Top-venue source | Our runs | Verdict |
|---|---|---|---|
| Attention (CBAM, coordinate attention, transformer blocks, mask-guided attention) | many; e.g. CBAM (ECCV 2018) | 7 variants across reports 9, 16, 27 | Tried; all level or lower |
| Stronger or foundation encoders (DINOv3, RAD-DINO, ConvNeXt-S, MiT-B2) | DINOv3 2025; RAD-DINO 2024 | 5 runs | Tried; significantly lower or level |
| Dynamic upsampling (DySample) | ICCV 2023 | 1 run | Tried; level |
| Higher resolution, segment-and-zoom | – | 3 runs | Tried; level |
| Comparison with the other hip (Siamese network) | AASN, ECCV 2020 (pelvic fractures) | 9 runs (the healthy-reference comparison work) | Tried; level |
| CNN + transformer fusion | O-Net 2022; DECTNet 2024 | 2 runs | Tried; lower |

### 4.2 Training level: two directions not yet tried

| Direction | Source and reported gain | Fit with our evidence | Chance of passing |
|---|---|---|---|
| **Early-learning regularisation**: penalises the network for moving away from what it predicted early in training, which is exactly when it is still learning the clean pattern and not yet memorising | Liu et al., NeurIPS 2020: +3.8 points on Clothing1M (real-world noisy labels, 1 million images) over plain cross-entropy | It targets our measured limit 2: memorisation by epoch 40. But two warnings apply. The Pattern Recognition 2026 benchmark of 10 noisy-label methods on 7 medical datasets (Ma et al.) found they "degrade substantially under real-world noise". Also, our self-distillation (a related idea) failed at .809 | about 1 in 25 |
| **Self-supervised pre-training on our own x-rays** (masked image modelling: hide 60% of the image in patches and teach the network to redraw it, with no labels) | ConvNeXt V2 (CVPR 2023) designs masked modelling for ConvNeXt. SparK (ICLR 2023) does the same for any CNN. Zhou et al. 2023: pre-training on the target set itself gave +0.8 AUC on chest x-ray (112,000 images) and +3.9 Dice on abdominal CT (18 scans) over ImageNet. Models Genesis (Medical Image Analysis 2021) pre-trains a whole U-Net this way | This is the "unsupervised" direction you asked for, and it is new for us: every earlier encoder came from outside images. It teaches the network how hip x-rays look before it sees a grade. But it adds no labels, so it cannot fix the 62 systematic errors; it can only reduce the 35–70 seed-dependent ones. Our set is small (about 840 x-rays per fold) | about 1 in 25 |
| Sharpness-aware minimisation | Foret et al., ICLR 2021; Luong et al., AISTATS 2026 (noisy labels) | Same target as early-learning regularisation; adds about 2 × training time | not chosen (same lever, slower) |
| Mixup (blending two images and their labels) | Zhang et al., ICLR 2018 (also resists label noise) | It blends two femurs' outlines, which breaks MaskGeo-Net's geometry measurements | not chosen (conflicts with the method) |
| Ensembles, distillation from the ensemble | – | The backbone gains equally (three-seed ensemble .841 against .834); offline distillation leaks labels (report 17) | rejected |

**The fairness trap.** Both training directions are recipes, not modules. A reviewer will ask: "What does the backbone give with the same recipe?" So each must be run on **both** models, and MaskGeo-Net must stay ahead of the backbone **trained the same way**. This is why the chances are small even if a recipe lifts both models.

### 4.3 Data level: semi-supervised learning is blocked

FixMatch (NeurIPS 2020) and UniMatch (CVPR 2023) are the strongest semi-supervised methods for classification and segmentation. They add information from **unlabelled** images. We looked for openly downloadable adult hip or pelvis x-rays:
- the developmental-dysplasia pelvic set (*Scientific Data* 2025) is of children;
- the Roboflow pelvis sets are small and of unclear origin;
- the RSNA ATLAS cards (Mayo Clinic, SNUH) describe private data;
- the Mendeley "hip joints" set holds lower-leg x-rays;
- FracAtlas has hips, but it is our external test. Using its images in training would make our generalisation result worthless.

So this direction would need new data access first. It is not feasible within the project.

---

## 5. Step 5: the plan for your approval (one last, completely new round)

Two arms. Each arm trains MaskGeo-Net **and** its backbone with the same new recipe, seed 2026, the normal 60 epochs at 512 × 768, five folds.

| Run | What | Estimated time |
|---|---|---|
| `A3_selfpretrain` | MaskGeo-Net, encoder and decoder first pre-trained without labels (masked image modelling) on the **training folds' own x-rays**, then trained normally | about 4.5 h |
| `S10_selfpretrain` | Backbone, the same pre-training, then trained normally | about 4.5 h |
| `A3_elr` | MaskGeo-Net trained with early-learning regularisation on its classification | about 2.5 h |
| `S10_elr` | Backbone trained with early-learning regularisation | about 2.5 h |

About 14 GPU hours in total; all four can run in parallel notebooks.

**Self pre-training design (no labels, no leakage).**
- For each fold, start from the ImageNet ConvNeXt-Tiny weights.
- Hide 60% of the image in 32 × 32 patches. Re-apply the mask after every encoder stage, the dense form of SparK and ConvNeXt V2's masked modelling.
- Train the encoder and the U-Net decoder to redraw the hidden patches (mean squared error on each patch's normalised pixels).
- Use only that fold's **training** x-rays, for 50 epochs. The validation fold and the test set are never seen.
- The network is then trained exactly as MaskGeo-Net or the backbone normally is.

**Early-learning regularisation design.**
- The classification loss gains Liu et al.'s term with the paper's defaults: running target average 0.7, weight 3.
- Everything else is unchanged.

**Code needed:** one pre-training module, one loss term, two options in `scripts/train_net.py`, and unit tests. I build and check it after your approval, in about half a day. Nothing changes for MaskGeo-Net itself: the code is checked bit-identical without the new options.

---

## 6. Step 6: writing in parallel, and why "level with the backbone" is not a rejection

Writing should start now, whatever the round gives. Top journals publish **interpretable-by-design models with accuracy equal to black-box models**, provided the interpretability is proven. Examples:
- Rudin, *Nature Machine Intelligence* 2019, argues that interpretable models with equal accuracy should be preferred in high-stakes medicine;
- Barnett et al., *Nature Machine Intelligence* 2021: an interpretable mammography model that matched black-box accuracy;
- ProtoPNet (NeurIPS 2019) and concept-bottleneck models (ICML 2020) were published with accuracy comparable to, not above, their black-box baselines.

MaskGeo-Net fits this pattern, and our evidence covers all three seeds:
- **Equal accuracy.** It is significantly better than 5 of 10 baselines on macro-F1 and 7 of 10 on accuracy, including the article's method. It is numerically higher than SegFormer-B2 and level with its backbone. The difference intervals in section 2.3 lie within about ±.03.
- **Proven explanation.** Deleting its predicted fracture region drops its accuracy 15–27 points more than the backbone's (p < .001 in every seed). Its decision really depends on the region it shows.
- **Better on the outside hospital.** FracAtlas specificity is .82 against .67 for the backbone.
- **Best single model on the test set.** Macro-F1 .789, against .784 for SegFormer-B2 and .765 for the backbone.
- **The new headroom analysis** (section 2) shows that the remaining errors are shared by all networks and match known reader disagreement. A reviewer who asks "why not higher?" gets a measured answer.

---

## 7. Step 7: the pass rule, fixed now, before any code or run

**Stage 1 (seed 2026).** An arm passes only if its MaskGeo-Net run meets **all** of the following:
1. out-of-fold macro-F1 ≥ .850;
2. better than the original backbone (seed 2026) in the paired randomisation test, with p < .05 after Holm correction across the two arms, and a positive difference;
3. at least +.010 above the **backbone trained with the same recipe**, so that the gain belongs to MaskGeo-Net and not to the recipe;
4. accuracy ≥ 88.4% and Dice (all fractures) ≥ .767.

**Stage 2 (only for an arm that passes stage 1).**
- Run seeds 3026 and 4026 of that arm's MaskGeo-Net and of its same-recipe backbone.
- Then apply the rule of report 22 (two of three seeds, Holm across the baselines) against the same-recipe backbone and SegFormer-B2.

**Hard stop.** If neither arm passes stage 1, no further rounds follow. MaskGeo-Net is final as it stands, and both arms go to the supplement as "extensions examined". This round goes beyond the stop rule of report 28 at your request, and the paper's supplement will say so.

**Honest odds:** about 1 in 25 per arm, about 1 in 12 that at least one arm passes.

---

## 8. Sources

- Liu S, Niles-Weed J, Razavian N, Fernandez-Granda C. Early-learning regularization prevents memorization of noisy labels. NeurIPS 2020. https://arxiv.org/abs/2007.00151
- Ma et al. Benchmarking real-world medical image classification with noisy labels: challenges, practice, and outlook. Pattern Recognition 2026, 113647. https://arxiv.org/abs/2512.09315
- Woo S et al. ConvNeXt V2: co-designing and scaling ConvNets with masked autoencoders. CVPR 2023. https://arxiv.org/abs/2301.00808
- Tian K et al. Designing BERT for convolutional networks: sparse and hierarchical masked modeling (SparK). ICLR 2023.
- Zhou L, Liu H, Bae J, He J, Samaras D, Prasanna P. Self pre-training with masked autoencoders for medical image classification and segmentation. arXiv 2203.05573 (2023). https://arxiv.org/abs/2203.05573
- Zhou Z, Sodha V, Pang J, Gotway MB, Liang J. Models Genesis. Medical Image Analysis 2021.
- Wolf D et al. Self-supervised pre-training with contrastive and masked autoencoder methods for dealing with small datasets in deep learning for medical imaging. https://arxiv.org/abs/2308.06534
- Sohn K et al. FixMatch. NeurIPS 2020. https://arxiv.org/abs/2001.07685
- Yang L et al. Revisiting weak-to-strong consistency in semi-supervised semantic segmentation (UniMatch). CVPR 2023.
- Zhang H et al. mixup: beyond empirical risk minimization. ICLR 2018.
- Foret P et al. Sharpness-aware minimization. ICLR 2021.
- Yang et al. Garden classification of femoral neck fracture using deep-learning algorithm. Scientific Reports 2025, doi 10.1038/s41598-025-27766-4. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12708817/
- A dataset for quality evaluation of pelvic X-ray and diagnosis of developmental dysplasia of the hip. Scientific Data 2025. https://www.nature.com/articles/s41597-025-05146-x
- Chen H et al. Anatomy-aware Siamese network (AASN). ECCV 2020. https://arxiv.org/abs/2007.01464
- Rudin C. Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead. Nature Machine Intelligence 2019.
- Barnett AJ et al. A case-based interpretable deep learning model for classification of mass lesions in digital mammography. Nature Machine Intelligence 2021.
- Chen C et al. This looks like that: deep learning for interpretable image recognition (ProtoPNet). NeurIPS 2019.
- Koh PW et al. Concept bottleneck models. ICML 2020.
- Reports 17, 18, 27, 28, 29 of this project for the reader-agreement studies (Win et al. 2025; Krogue et al. 2019) and our earlier runs.
