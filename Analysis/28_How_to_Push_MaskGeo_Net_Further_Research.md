# Report 28: can MaskGeo-Net be pushed past its backbone and SegFormer-B2? A research answer, and a final plan

**Date:** 10 December 2026 · **Step:** 56
**Your question (10 December):** "we are still level with SegFormer-B2 and its backbone … we need and must push hard … attention or a better feature extractor, DySample? some new novel approach which fits us, and why?"
**Result:** the final round ran on 10 December; neither candidate passed. See report 29.
**Builds on:** reports 14, 16–19, 26 and 27; the all-runs table `results/analysis/all_runs_table/` (44 five-fold runs).

---

## 0. The short answer

1. **The 100-epoch run is filed, and it fails like the other three.** Macro-F1 is .810. Training longer makes MaskGeo-Net slightly worse (report 27, section 10). All four push-round candidates have now failed.
2. **Our own data say the limit is not the network.** Three measured facts (section 2) show it:
   - **Even with the correct, hand-drawn outline**, MaskGeo-Net and its variants reach only .835–.849 macro-F1. So **any method that improves the outline, DySample included, cannot reach .850.**
   - **Every model learns the training grades by heart by epoch 40.** More modelling power (attention, bigger encoders, more epochs, larger images) does not lower the errors on new femurs; we tried each, and all failed.
   - **Specialists themselves disagree on these grades:**
     - Garden kappa .18–.73;
     - Evans kappa about .50;
     - stable versus unstable trochanteric, kappa .27.

     In **44 five-fold runs** of 30 different designs, the best macro-F1 ever is **.838**, and that is MaskGeo-Net. Averaging 20 networks reaches only .842.
3. **Your three ideas, judged one by one** (section 3), with honest chances of passing the rule. Each was checked against the literature and our results.

   | Idea | Chance |
   |---|---|
   | Attention | about 1 in 30 (already tried three times) |
   | A better feature extractor | about 1 in 30 (four tried, all lower) |
   | DySample | about 1 in 100 for macro-F1, because of the outline ceiling. It may help Dice, which is our other weak point |

4. **Only one new idea is not ruled out by our evidence:** a **dual-encoder MaskGeo-Net**, ConvNeXt-Tiny plus the SegFormer-B2 encoder fused inside one network (section 4). Its basis: the backbone and SegFormer-B2 make partly different errors, and averaging the two gave .840, the best pair we have measured. Its chance is about **1 in 15**.
5. **What removes the "level with the baselines" weak point more surely than any new module** is a fair comparison. Today MaskGeo-Net has 3 seeds, but the backbone and SegFormer-B2 have only 1 or 2 trained copies each. Training them to 3 seeds each gives a **3-against-3 comparison** that no reviewer can call unfair.
6. **The plan for your approval** (section 6): one **final** round of 5 Kaggle runs, about 14 GPU hours in parallel:
   - 2 candidates, DySample and the dual encoder;
   - 3 seed copies of the baselines.

   The pass rule is fixed now (section 7). If neither candidate passes, MaskGeo-Net stays as it is and we write the paper.

---

## 1. Step 1: the 100-epoch run (filed)

| Check | MaskGeo-Net, 60 epochs (seed 2026) | MaskGeo-Net, 100 epochs (seed 2026) | Rule |
|---|---|---|---|
| Macro-F1, out of fold | **.838** | .810 (p = .23 against the backbone) | ≥ .850 → **fails** |
| 6-class accuracy | **88.9%** | 87.3% | ≥ 88.4% → **fails** |
| Dice (all fractures) | **.777** | .772 | ≥ .767 → passes |
| Errors (detection / location / grade) | **23 / 33 / 60** | 31 / 34 / 67 | – |

The training loss on the grades is already about .001 at epoch 40. The extra 40 epochs only fit the training labels more tightly, so the model makes more mistakes on femurs it has not seen. **This is the measured answer to "why 60 epochs".** All four push-round candidates fail (report 27):

| Candidate (seed 2026) | Macro-F1 |
|---|---|
| MaskGeo-Net, unchanged | **.838** |
| + outline-shape encoder | .820 |
| at 768 × 1152 | .817 |
| + mask-guided attention pooling | .811 |
| trained 100 epochs | .810 |

---

## 2. Step 2: what our own 44 runs say about where the limit is

Before choosing anything new, it matters **why** nothing has passed. Three measurements answer it.

### 2.1 Limit 1: the outline. Even a perfect outline gives at most .849

In the **oracle test**, the trained model is given the **annotated** outline instead of its own (report 27, Table 6):

| Model | With its own outline | With the true outline |
|---|---|---|
| MaskGeo-Net, seeds 2026 / 3026 / 4026 | .838 / .821 / .827 | .845 / .834 / .837 |
| + outline-shape encoder | .820 | **.849** |
| + attention pooling | .811 | .835 |
| at 768 × 1152 | .817 | .819 |

**Consequence:** a method whose only effect is a better outline (a better decoder, DySample, boundary losses, the Segment Anything family) has a ceiling of about .835–.849, **below the .850 bar.**

A second fact points the same way. Across 24 segmentation runs, **only 0.3% of the variation in Dice from femur to femur is due to which network was used; 78.5% is due to the femur itself** (report 14, `results/analysis/label_limit/`). The outline quality is decided by how each fracture was drawn, not by the network.

### 2.2 Limit 2: memorisation. Every model learns the training grades by epoch 40

The classification loss on the training femurs at epoch 40 is below .013 in every fold of every MaskGeo-Net variant (reports 26 and 27). Report 18 showed the same for the backbone by about epoch 20. Once a network fits its training grades almost perfectly, **more modelling power cannot lower its training error, and it does not lower the error on new femurs either.** That is exactly what happened:

| More power tried | Macro-F1 |
|---|---|
| Four attention queries | .811 |
| Larger encoder (ConvNeXt-Small) | failed on fold 0 |
| 100 epochs | .810 |
| Larger input | .817 |

### 2.3 Limit 3: the labels themselves

| Grading | Agreement between specialists | Source |
|---|---|---|
| Garden, four types on x-ray | κ .18–.43 (8 readers) | BMC Surgery 2022 |
| Garden, four types | κ .28–.73, average .49 (6 surgeons) | Cazzato et al. 2022 |
| Evans (trochanteric) | κ .47–.54 | studies summarised by Win et al. 2025 |
| Trochanteric stable versus unstable | κ .27 overall (22 observers); .39 for trauma surgeons | Win et al. 2025 |

When specialists agree at κ ≈ .3–.5, part of every "error" is a disagreement between two defensible readings. No network can learn away disagreement that is in the **test labels** themselves. This matches our numbers:
- **The best of 44 five-fold runs is .838** (MaskGeo-Net seed 2026).
- **32 different designs on the same backbone fall between .806 and .838.** That spread is the same as MaskGeo-Net's own seed-to-seed spread (.821–.838).
- **Averaging 20 networks gives only .842.**
- **Two identical trainings of the backbone give .825 and .825**, and the two averaged give .828.

The literature shows the same wall:
- Krogue et al. (2019): their network found non-displaced neck fractures with sensitivity 46%; experts reached 37.5–50%.
- The base article names the rare classes (non-displaced neck, subtrochanteric) as its weak point.
- A 2025 study in *The Bone & Joint Journal* (Zheng et al., 5,168 x-rays) reports a macro-average sensitivity of only .69 on its external set.

**What this means for "pushing":** to pass, a new single model must beat the best of 44 runs by .012 **and** beat the backbone by .025 with significance. Our data make that unlikely for any design. The honest goal of a last round is therefore narrow: try the **one** idea that brings genuinely new information, and make the comparison **fair**.

---

## 3. Step 3: your three ideas, judged

### 3.1 Attention modules (CBAM, coordinate attention, transformer blocks)

- **What we already tried:**
  - mask-guided attention pooling, .811 (report 27);
  - the attention-gated Weak-Spot-Targeted Fracture Network, .817 (report 16);
  - SegFormer-B2, which is a full attention network, .817 and .802.
- **Why it does not fit:** attention adds capacity, and capacity is not the limit (section 2.2). It is also the most common "module" in published papers, so it would not add novelty either.
- **Chance of passing:** about **1 in 30**. **Not recommended.**

### 3.2 A better feature extractor (encoder)

- **What we already tried:**

  | Encoder | Macro-F1 |
  |---|---|
  | ConvNeXt-Tiny (today's backbone) | .825 |
  | SegFormer MiT-B2 | .817 |
  | Wrist-fracture pre-training | .810 |
  | RAD-DINO (radiograph foundation model) | .784 |
  | DINOv3 | .760 |

  ConvNeXt-Small also failed on fold 0.
- **Why it does not fit:** better general features help when the model under-fits. Ours over-fits by epoch 40. Foundation encoders also need more labelled data to adapt than our 57 Garden I-II femurs.
- **Chance of passing:** about **1 in 30**. **Not recommended** as a swap.

### 3.3 DySample (learned upsampling in the decoder)

- **What it is:** an "ultra-lightweight" dynamic upsampler (Liu et al., ICCV 2023). Instead of fixed bilinear or nearest upsampling, it learns where to sample each output pixel from.
- **What it gave in the literature:**
  - SegFormer-B1 on ADE20K: mIoU 41.68 to 43.58 (+1.9), with only 12,300 extra weights;
  - MaskFormer Swin-B: +1.2 mIoU;
  - Mask R-CNN: +0.7 mask AP;
  - on medical images, a DySample-style decoder in DyGLNet (2025) gave +0.1 to +3.7 Dice over bilinear on seven datasets. The largest gain was on blurry polyp borders.
- **Why it can only partly fit us:** it improves **outlines**, and section 2.1 shows that even a perfect outline gives MaskGeo-Net at most .845–.849 macro-F1. Network choice explains only 0.3% of our Dice variation.
- **Where it could help:** **Dice.** Our test Dice (.745) is below the article's .77. Much of that gap comes from the smaller outlines drawn on the test set (neck outlines 35–40% smaller than in training; baseline analysis and report 14), but a sharper decoder is the one cheap thing not yet tried for it.
- **Chance of passing the macro-F1 rule:** about **1 in 100.** Chance of a measurable Dice gain: about 1 in 6.
- **Verdict:** include it **as a cheap check you asked for**, judged honestly by the same rule, with Dice reported alongside. It costs about 2.5 GPU hours.

---

## 4. Step 4: other new approaches checked in the literature, and which one fits

| Approach | What the literature reports | Fit with our evidence | Chance |
|---|---|---|---|
| **Dual encoder: ConvNeXt + SegFormer encoder fused in one network** (O-Net 2022; DECTNet 2024; ConvNeXt–Swin fusion) | CNN plus transformer fusion improves joint segmentation and classification on small medical sets | **The only idea with support in our own data.** The backbone and SegFormer-B2 make partly different errors (outline correlation .75), and averaging the two gave **.840**, the best pair we measured (report 17). Fusing them inside MaskGeo-Net lets the region and geometry modules read both kinds of features | **about 1 in 15** |
| Noise-robust training: sharpness-aware minimisation, early-learning regularisation (Luong et al., AISTATS 2026; Liu et al. 2020) | Slows memorisation of noisy labels | It targets the right limit (section 2.2). But our self-distillation (also noise-robust) failed at .809. It is a training recipe, not part of the method, so the baselines must be retrained the same way, and they would gain too | about 1 in 25 |
| Mask-privileged distillation (a teacher that sees the true outline; Rahi et al. 2026: macro-F1 .704 to .773 on skin lesions) | Large gains there, but its baseline never used masks | MaskGeo-Net already uses the outline at test time. The ceiling is the oracle .845–.849, below .850 | about 1 in 40 |
| Anatomical angles (neck-shaft angle, Garden alignment) as extra inputs | Clinicians grade displacement by these | We have no femur-anatomy annotations. Building them would need a new labelling or an outside model: weeks, not days | not feasible now |
| More data with grades | The real lever in every hip study (Akbarian et al. 2024: 6,361 x-rays; Zheng et al. 2025: 5,168) | No public hip dataset with Garden and Evans grades exists. FracAtlas has no grades | not available |

**A caution on the dual encoder, from our own history.** The Peer-Distilled Fracture Network (report 17) tried to use the same complementarity by distillation between two networks. It failed (.755). The reason was that its ConvNeXt started from DINOv3 weights, which fitted slowly under our recipe; the DINOv3 U-Net alone gave .760. The dual encoder differs in two ways:
- it keeps the ImageNet ConvNeXt-Tiny that works (the backbone, .825);
- it fuses the two encoders' features **inside one network**, so no teacher is needed.

Two identical ConvNeXt U-Nets averaged give only .824–.828; a ConvNeXt U-Net plus SegFormer averaged gives .840 (report 17, p = .12). The fused network still has to show that it captures that gain.

**Recommendation:** the dual-encoder MaskGeo-Net as the main candidate, plus DySample as the cheap check you asked for.

**Rejected, with reasons:**
- attention, encoder swaps, epochs and size: already tested, and limit 2 rules them out;
- privileged distillation: ruled out by limit 1;
- noise-robust recipes: generic, with recipe-matched baselines that would gain equally;
- anatomical angles and new data: not feasible in days.

---

## 5. Step 5: what actually removes the "level with the baselines" weak point

Reviewers do not reject a paper for being level with a strong baseline. They reject it for an **unfair** or **selective** comparison. Today our comparison has one weak spot:

| Model | Trained copies today | Macro-F1 of each |
|---|---|---|
| MaskGeo-Net | 3 seeds | .838, .821, .827 (mean .829) |
| ConvNeXt U-Net (backbone) | 2 | .825, .825 |
| SegFormer-B2 | 2 | .817, .802 (mean .810) |

A reviewer can say: *"MaskGeo-Net was given three chances and the baselines fewer."* Training **backbone seeds 3026 and 4026** (two runs) and **SegFormer-B2 seed 4026** (one run) gives each main model three seeds with the same recipe. Then every table can report mean ± SD for all three, and the significance tests of report 22 run seed by seed, three against three.

This does not need a win to be useful:
- if MaskGeo-Net's mean stays above both, the paper says so with equal evidence;
- if it does not, the paper is still protected against the "unequal effort" criticism.

It also matters **whatever** the two candidates give. If a candidate passes, its stage 2 needs these same baseline seeds.

---

## 6. Step 6: the plan for your approval (one final round)

| # | Kaggle run | What | Why | Time |
|---|---|---|---|---|
| 1 | `A3D_dysample` | MaskGeo-Net with DySample in each upsampling step of the decoder | Your idea; sharper outlines; checks Dice | about 2.5 h |
| 2 | `A3F_dual_encoder` | MaskGeo-Net with a second encoder (SegFormer MiT-B2) fused with ConvNeXt-Tiny at each scale; the decoder, region pooling, geometry and head read the fused features | The only complementary signal in our data (pair average .840) | about 4–5 h (estimate) |
| 3 | `S10_m0_convnext_unet_s3026` | Backbone, seed 3026 | Fair three-seed comparison | about 2.3 h |
| 4 | `S10_m0_convnext_unet_s4026` | Backbone, seed 4026 | Fair three-seed comparison | about 2.3 h |
| 5 | `S09_segformer_b2_s4026` | SegFormer-B2, seed 4026 | Fair three-seed comparison | about 2.8 h |

**Total: about 14.5 GPU hours.** All five can run at once, as before.

**Status (10 December): built and tested, waiting for your approval to launch.** These steps are reversible, so they were done while you decide:
1. Two new variants in `src/femurseg/slg.py`:
   - `A3D` adds DySample, 40,096 extra weights;
   - `A3F` adds the SegFormer MiT-B2 encoder with zero-initialised fusion, 24.7 million extra weights.
2. **MaskGeo-Net itself is unchanged bit for bit:** the same weights and outputs as the merged code.
3. Unit test `test_final_round_a3d_dysample_and_a3f_dual_encoder`:
   - DySample with zero offsets equals bilinear upsampling;
   - the decoder loop equals smp's own decoder;
   - the dual encoder starts with exactly MaskGeo-Net's outputs;
   - gradients reach the new parts.

   All 13 tests of `tests/test_slg.py` pass.
4. CPU end-to-end runs of both on synthetic data (5 folds, oracle test): exit code 0, all output files.
5. The five runs are in `kaggle/runs.json`. The three baseline seed runs also run the FracAtlas test, so attach the FracAtlas input as in Step 50. The backbone seed runs also run the region-deletion test.

**Note:** the two earlier backbone runs (`S10_m0_convnext_unet` and `A1_m0_deletion`) both used seed 2026. The new runs are the first backbone runs with seeds 3026 and 4026.

---

## 7. Step 7: the pass rule, fixed now, before any run

**Stage 1** (seed 2026, five folds, out of fold). The same four criteria as report 26, so the bar does not move:
1. macro-F1 **≥ .850**;
2. paired randomisation test against the backbone (seed 2026), **p < .05**;
3. 6-class accuracy **≥ 88.4%**;
4. Dice (all fractures) **≥ .767**.

For the dual encoder, criterion 1 also means it beats the plain average of the two networks it fuses (.840). Otherwise it would be "just an ensemble".

**Stage 2** (only for a candidate that passes stage 1): seeds 3026 and 4026, with the deletion and oracle tests. The final claim uses the rule of report 22, unchanged: significantly better after Holm across the ten baselines **in at least 2 of 3 seeds**, against the backbone and SegFormer-B2, **each now with three seeds**.

**Hard stop:** this is the **last** architecture round. If neither candidate passes:
- MaskGeo-Net stays as it is;
- all seven candidates of the push rounds go into the supplement as "extensions examined";
- the baseline seeds go into the main tables.

**Honesty note for the paper:** report 26 allowed a second round only if a candidate reached .840, and none did. Running this round is **your decision to go beyond that stop rule.** It is allowed, but the supplement must say so, and the two new candidates are counted in the multiple-testing correction of the screen. Stage 2, with two new seeds, still protects the final claim from luck.

---

## 8. What happens after the round (either way)

| Outcome | Next |
|---|---|
| A candidate passes stage 1 | Stage 2 runs (two seeds), then the claim |
| Neither passes | Paper work continues: journal short list → Kaggle figures run (overlays, Grad-CAM, deletion example) → confusion matrices and ROC curves → manuscript. The three-seed baseline tables go into the paper |

---

## 9. Sources

- Liu W, Lu H, Fu H, Cao Z. Learning to upsample by learning to sample (DySample). ICCV 2023. https://arxiv.org/abs/2308.15085
- DyGLNet: hybrid global-local feature fusion with dynamic upsampling for medical image segmentation. 2025. https://arxiv.org/abs/2509.12763
- Luong et al. Understanding SAM's robustness to noisy labels through gradient down-weighting. AISTATS 2026, PMLR 300. https://proceedings.mlr.press/v300/luong26a.html
- Rahi et al. Privileged lesion-context relational distillation for mask-free skin lesion classification. 2026. https://arxiv.org/abs/2607.18773
- Krogue JD et al. Automatic hip fracture identification and functional subclassification with deep learning. 2019. https://arxiv.org/abs/1909.06326
- Akbarian E et al. Development and validation of an artificial intelligence model for the classification of hip fractures using the AO-OTA framework. Acta Orthop 2024. https://pmc.ncbi.nlm.nih.gov/articles/PMC11184710/
- Murphy EA et al. Machine learning outperforms clinical experts in classification of hip fractures. Sci Rep 2022. https://pmc.ncbi.nlm.nih.gov/articles/PMC8825848/
- Zheng Z et al. Deep learning for automated hip fracture detection and classification: achieving superior accuracy. Bone Joint J 2025;107-B(2):213–220. https://boneandjoint.org.uk/doi/10.1302/0301-620X.107B2.BJJ-2024-0791.R1
- Win LHZ et al. Trochanteric fractures: are the classifications reliable? Acta Ortop Bras 2025. https://pmc.ncbi.nlm.nih.gov/articles/PMC11978310/
- Cazzato G et al. Garden classification reliability. BMC Musculoskelet Disord 2022. https://pmc.ncbi.nlm.nih.gov/articles/PMC8787877/
- Does Garden type I incomplete femoral neck fracture really exist in older adults? BMC Surgery 2022. https://doi.org/10.1186/s12893-022-01722-9
- González G et al. Classification and segmentation of hip fractures in x-rays: highlighting fracture regions for interpretable diagnosis. Insights Imaging 2025;16:86. https://pmc.ncbi.nlm.nih.gov/articles/PMC12000489/
- O-Net: deep fusion of CNN and transformer for simultaneous segmentation and classification. 2022. https://pmc.ncbi.nlm.nih.gov/articles/PMC9201625/
- DECTNet: dual-encoder network combining convolution and transformer for medical image segmentation. 2024. https://pmc.ncbi.nlm.nih.gov/articles/PMC10994332/
