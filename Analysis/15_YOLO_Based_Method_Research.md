# 15. Should the new method be built on YOLO? Research and recommendation

Date: 2026-12-04. Written because the person asked: every new method so far (SLG-Net, RefFrac, segment-and-zoom, the Boundary-Guided Consensus Network) was built on the ConvNeXt U-Net and tied it, while the base article used YOLOv8s-seg. Could a modified YOLO beat all our baselines? No training is started until the person picks.

---

## Short answer

1. **Yes, our test set is the article's test set.** The 210 femurs (146 x-rays) we test on are the released test split that González et al. used, so our test numbers can be put next to the article's numbers directly. The fair comparison is single model against single model (section 0).
2. **On our own 1,043 out-of-fold femurs, YOLO is weaker than the ConvNeXt U-Net in all three places that matter, not only one.** It misses more fractures (51 against 19), it grades less well even on the femurs both models find (514 against 540 of 624 right), and its outlines are slightly worse on those femurs (Dice .801 against .809).
3. **Fixing YOLO's detection alone would not be enough.** If YOLO were given the ConvNeXt U-Net's fracture/no-fracture decision and kept its own class, its out-of-fold macro-F1 would rise only from .744 to .763, against .825 for the ConvNeXt U-Net. If it drew an outline for every fracture, its Dice would be .768, against .777.
4. **The published YOLO improvements are small.** Eleven YOLO-based fracture and medical papers from 2024–2026 report +1 to +4 points of mAP or accuracy over plain YOLO. All of them use one split, one seed and no external hospital. To beat the ConvNeXt U-Net, a YOLO-based method would need about +.09 macro-F1 out of fold, which is two to four times what these papers report.
5. **Our test set looks better for YOLO, but it is too small to show it.** YOLO's 5-model ensemble has the best test macro-F1 (.845 against .779), but the difference is not significant, the single YOLO models are not better (84.6 ± 2.1% against 86.0 ± 0.5%), and the same "test favours, out of fold disagrees" pattern appeared with the ensembles (ensemble analysis).
6. **Recommendation:** do not make YOLO the base of the main method. Keep the recommended direction from `Analysis/14` (a robust network for unseen hospitals), and **add YOLO as a second arm**: apply the same training method to the article's YOLOv8s-seg. This keeps the main claim where it can win, and it shows the method also helps the article's own model on a new hospital, where YOLO is currently the weakest model (FracAtlas AUC .922, specificity .52).
   - Chance that a YOLO-based method beats all our baselines in-domain: about 1 in 10.
   - Chance that the YOLO arm improves YOLO itself on FracAtlas: about 1 in 2; it costs one more Kaggle run (about 3 h).
7. If the person still wants a YOLO-based main method, section 4 gives the best design we can justify (a fracture-aware multi-task YOLO), with each module aimed at a measured gap, and an honest pass rule.

---

## 0. Can we compare with the article on the test set? (your first question)

**Yes.** The test split we use is the one released with the dataset, unchanged: 210 femurs from 146 x-rays (65 healthy, 16 Garden I-II, 41 Garden III-IV, 34 Evans I-II, 42 Evans III-V, 12 subtrochanteric). The article reports its final numbers on the same split. So the numbers sit side by side:

| | Test 6-class accuracy | Fracture AUC | Dice |
|---|---|---|---|
| Article, final YOLOv8s-seg (one model, chosen by validation accuracy) | 86.2% (181/210) | .981 | .77 |
| Article, Table 2, YOLOv8-small at 1024 px (6 runs) | 84.4 ± 2.5% | .986 ± .008 | .761 (detected fractures) |
| Our YOLOv8s-seg, 5 fold models one by one | 84.6 ± 2.1% | .985 ± .005 | .741 (detected fractures) |
| Our YOLOv8s-seg, 5-model ensemble | 88.1% (185/210) | .994 | .725 (missed = 0) |
| Our ConvNeXt U-Net, 5 fold models one by one | 86.0 ± 0.5% | .999 ± .001 | .734 (missed = 0) |
| Our ConvNeXt U-Net, 5-model ensemble | 86.7% (182/210) | .999 | .744 (missed = 0) |

Three rules keep the comparison fair:
1. **Compare like with like.** One model against one model, or the article's Table 2 (several runs) against our fold models. An ensemble of five against one selected model is not a fair fight.
2. **Use the same Dice definition.** The article does not say exactly how it averages Dice. We report "missed fracture counts 0" as the primary and "detected fractures only" next to it. Our YOLO reproduction is about .02 below the article's Dice (Analysis of the YOLO baselines).
3. **Small differences on 210 femurs are noise.** One femur is 0.48 points of accuracy. The smallest difference the test set can show is about 4–5 accuracy points (`Analysis/10` section 4). So "86.7% against 86.2%" is a tie, not a win.

**What this means for the paper:** we can state that we reproduced the article on its own test set and give our numbers next to it. But "beats the article on the test set" cannot be claimed from a 1–2 point difference. The person's own requirement (beat all our trained baselines) is stricter and is tested out of fold on 1,043 femurs, where differences of about 2 macro-F1 points can be detected.

---

## 1. Where YOLO loses, from our own files (step by step)

Script: `scripts/yolo_gap_check.py`, output `results/analysis/yolo_gap/report.txt`. It reads only the filed per-femur files and uses the same decision rule as every other analysis (fracture if the score passes the out-of-fold Youden threshold; class = top class).

### Step 1: count the errors by kind (out of fold, 1,043 femurs)

| Model | Correct | Macro-F1 | Missed fracture | False alarm | Wrong location | Wrong grade |
|---|---|---|---|---|---|---|
| YOLOv8s-seg (article's model) | 868 | .744 | **51** | 11 | 37 | **76** |
| YOLO11s-seg | 857 | .719 | 49 | 16 | 45 | 76 |
| SegFormer-B2 | 917 | .817 | 16 | 11 | 34 | 65 |
| **ConvNeXt U-Net** | **922** | **.825** | **19** | **3** | **34** | **65** |
| Segment-and-zoom | 923 | .833 | 19 | 5 | 32 | 64 |

YOLO makes 54 more errors than the ConvNeXt U-Net: 32 more missed fractures, 8 more false alarms, 3 more location errors and 11 more grade errors. The missed fractures are spread over all classes (Garden I-II 15, Garden III-IV 13, Evans I-II 11, Evans III-V 5, subtrochanteric 7), so it is not one hard class.

### Step 2: compare on the femurs both models find

On the 624 fractured femurs that both YOLO and the ConvNeXt U-Net call:
- **Class right:** YOLO 514, ConvNeXt U-Net 540. So YOLO also grades worse, not only detects worse.
- **Dice:** YOLO .801, ConvNeXt U-Net .809. The outlines are close but still lower.

### Step 3: ceilings (what fixing one gap would buy)

These are not methods; they show the most a YOLO-based method could gain by fixing one gap.

| Ceiling | Out of fold | Test ensemble |
|---|---|---|
| YOLO keeps its classes but gets the ConvNeXt U-Net's fracture/no-fracture decision | 886 correct, macro-F1 **.763** (ConvNeXt U-Net .825) | 188 correct, macro-F1 .859 (ConvNeXt U-Net .779) |
| YOLO draws an outline for every fracture | Dice **.768** (ConvNeXt U-Net .777) | Dice .725 (ConvNeXt U-Net .744) |

**Meaning:**
- Out of fold, perfect detection closes only about a quarter of YOLO's macro-F1 gap. The rest is grading. A YOLO-based method would have to fix detection **and** grade much better **and** draw better outlines.
- The Dice ceiling is below the ConvNeXt U-Net, and `Analysis/14` showed the network explains only 0.3% of the Dice spread. So a Dice gain from YOLO is the least likely of all.

### Step 4: why the test set looks different

On the 210 test femurs, the YOLO ensemble makes the fewest location errors (2 against 7) and has the best macro-F1 (.845). Three facts say this is not a reliable advantage:
1. The difference against the ConvNeXt U-Net is not significant (baseline table, segmenter analysis).
2. The single YOLO models are not better on the test set (84.6 ± 2.1% against 86.0 ± 0.5%). The ensemble gain comes from averaging five models that disagree a lot (YOLO's spread is four times larger).
3. Out of fold, on five times more femurs, the ranking is the other way and significant (macro-F1 .744 against .825, Holm p ≤ .017).

### Step 5: on another hospital

On FracAtlas (zero-shot, 148 hips), YOLO is the weakest model: AUC .922 (YOLOv8s-seg) and .886 (YOLO11s-seg), against .972 for the ConvNeXt U-Net, and specificity .52 and .49. So YOLO is also not the better start for the external-test requirement.

---

## 2. What the literature offers (2024–2026 YOLO-based methods)

| Paper | Base | New modules | Data and task | Reported gain over plain YOLO | Rigour |
|---|---|---|---|---|---|
| Fracture-YOLO, "Critical Regional and Scale Aware" (Sun et al., arXiv 2509.23408, 2025) | YOLOv8s | Critical-region selector attention in the neck; scale-aware head | Paediatric wrist x-rays (GRAZPEDWRI-DX), detection | mAP50 61.3 → 65.3; mAP50-95 37.0 → 40.0 | One split, no seeds, no tests, no external set |
| FracDetNet (Sun et al., arXiv 2509.23416, 2025) | YOLOv8s | Dual-focus attention (local + global); multi-scale calibration head | Same wrist set, detection | mAP50-95 37.2 → 40.0; fracture mAP 54.5 → 56.1 | Same |
| YOLOv8-AM (Chien et al., arXiv 2402.09329; ICONIP 2024 extension) | YOLOv8-L, 1024 px | CBAM, GAM, ECA, shuffle attention; residual CBAM in the neck | Same wrist set, detection | mAP50 63.6 → 65.8 (residual CBAM) | Same |
| YOLO11 with GAM and SE blocks (Tariq et al., Mathematics 2025) | YOLO11 | Global attention, residual global attention, squeeze-and-excitation | Same wrist set, detection | mAP50 0.588 → 0.624 (nano, 1024 px) | Same |
| SCFAST-YOLO (Wang et al., Frontiers in Medicine 2025) | YOLOv8 | Spatial-channel reconstruction conv; faster C2f with multi-scale attention; feature-driven pyramid; task-aligned dual head with deformable conv | Distal radius CT, detection + AO grading | mAP50 89.7 → 91.8; AO type accuracy 84.9 → 87.2% | One hospital; paired t-test on mAP |
| Average-pooling YOLOv8 for intertrochanteric fractures (Shen et al., Frontiers in Medicine 2026) | YOLOv8n | Average-pooling downsampling in backbone and neck | 976 hip x-rays, AO/OTA A1–A3, detection + grading | mAP50 80.5 → 81.7 | One hospital, random 8:2 split, no tests |
| Hip fracture detection vs 35 clinicians (Yilmaz et al., Scientific Reports 2025) | YOLOv5 + classifiers | YOLO finds the hip, a separate classifier decides fracture / implant / none | 1,657 pelvic x-rays, 3 hospitals pooled | Two-stage classifier 97.7% against YOLO alone 92.7% | Pooled test, no held-out hospital |
| FALS-YOLO (Sun et al., Sensors 2025) | YOLOv8n-seg | Fourier low-rank downsampling; adaptive SimAM attention; light shared seg head | Brain MRI, detection + segmentation | Mask mAP50 .909 → .917; 32% fewer parameters | One split |
| AMAY-Net (Zhou et al., PeerJ Computer Science 2025) | YOLO | Multi-scale fusion; spatial + channel attention; class-balancing focal loss | Laparoscopic video, segmentation | Liver IoU .893 → .911 against YOLOv10 | One test video |
| Domain-guided YOLO26 (Nizar, arXiv 2603.26755, 2026) | YOLO26-seg | BCE + Dice + Lovász mask loss, class weights | Fetal head ultrasound, segmentation | Mask mAP50 .742 → .866 (large model); mean Dice .923 → .921 | One seed |
| YOLO–SAM 2 (Mansoori et al., arXiv 2409.09484) | YOLOv8 + SAM 2 | YOLO boxes prompt a frozen SAM 2 | Polyps, segmentation | Better on 3 of 5 sets, worse on 2 | No tests |

Newer YOLO generations and relatives:
- **YOLO26** (Ultralytics, released between September 2025 and January 2026; reviews arXiv 2509.25164, 2601.12882): no NMS, no distribution focal loss, small-target label assignment, progressive loss weighting, MuSGD optimiser. Small model COCO mask mAP 40.0 against 35.0 for YOLO11s-seg. These are COCO gains for small objects; our fractures are large objects (median outline 46k–135k pixels).
- **RF-DETR-Seg** (Robinson et al., arXiv 2511.09554): a real-time transformer with a DINOv2 encoder. Reported mask AP well above YOLO's at similar speed. It is not YOLO, but it is the strongest "one-stage, real-time" option and would sit close to the foundation-encoder arm of `Analysis/14`.

### What the literature pattern tells us

1. **Every gain is +1 to +4 points** of mAP or accuracy, over plain YOLO only, never over a strong encoder–decoder segmenter.
2. **None of these papers uses repeated runs, cross-validation, paired tests or an external hospital.** Our own identical retrains of the ConvNeXt U-Net differ by about 1 point; our YOLO fold models differ by 2–4 points on the test set. So most published YOLO module gains are inside the noise we measure.
3. **The hip paper closest to ours** (Shen et al. 2026) gains +1.2 mAP50 on one hospital. The best-performing hip pipeline (Yilmaz et al. 2025) wins by **removing** the classification decision from YOLO and giving it to a separate classifier. That is the same lesson as our Step 3: YOLO's weak part is the class decision, and dense networks do it better.
4. **No one has published a YOLO-based method on HUSJA-UA** except the article itself (our prior-use check of 2026-11-26 still holds; nothing new found today).

---

## 3. The decision, reasoned

| Question | Evidence | Answer |
|---|---|---|
| Is YOLO's gap one fixable thing? | Detection, grading and outline all lower (section 1, steps 1–2) | No, three gaps |
| How much does fixing detection buy? | Macro-F1 .744 → .763 at most; Dice .740 → .768 at most | Not enough to pass .825 / .777 |
| How much do YOLO modules buy elsewhere? | +1 to +4 points, single split | About a third of what we need |
| Is Dice reachable by any network? | Network explains 0.3% of Dice spread (`Analysis/14`) | No, for YOLO even less |
| Does YOLO start better on another hospital? | FracAtlas AUC .886–.922, lowest of all models | No, it starts worst |
| Does YOLO add anything? | It is the article's model; a gain on it is directly comparable with the article; it is fast (11.8M parameters) | Yes, as a second arm |

So: building the main method on YOLO would mean starting from the weakest of our baselines and needing two to four times the gain the literature reports. That is why the recommendation is to keep the main method where it can win, and to use YOLO where it adds evidence.

---

## 4. If we build a YOLO-based method: the best design we can justify

Name: **Fracture-Aware Multi-Task YOLO**. Base: YOLOv8s-seg at 1024 px (the article's model), so every gain is measured against the article's own design.

| Module | Measured gap it targets | What it does | Inspiration |
|---|---|---|---|
| 1. Image-level fracture and class head | 51 missed fractures and 11 false alarms; YOLO's score is the best box confidence (AUC .975 against .995) | A small head on the pooled deepest features predicts fracture/no fracture and the 6 classes for the whole femur; the final score averages it with the box confidence | Yilmaz et al. 2025 (separate classifier beats YOLO alone); our mask-task analysis (learning the mask helps the class) |
| 2. Location-then-grade head with task-aligned deformable sampling | 76 grade errors; 514 against 540 right on shared femurs | Classifies location first, then grade within the location, on features sampled inside the predicted mask | SCFAST-YOLO task-aligned dual head with deformable conv (2025); the dataset's own location → grade codes |
| 3. Critical-region attention in the neck | Subtle undisplaced fractures (Garden I-II, Evans I-II are 26 of the 51 misses) | Attention that weighs regions with fracture-like texture | Fracture-YOLO critical-region selector (2025); residual CBAM (YOLOv8-AM) |
| 4. Higher-resolution mask prototypes + Dice/boundary loss | Outline Dice .801 against .809 on shared femurs | Prototypes at 1/2 of the input resolution instead of 1/4, plus a Dice term in the mask loss (corrected 2026-12-04 after reading the Ultralytics code: YOLOv8-seg prototypes are already at 1/4, not 1/8; the Lovász term is dropped, see section 9) | Domain-guided YOLO26 composite loss (2026) |
| 5. Causality-inspired intensity augmentation | FracAtlas AUC .922, specificity .52 | Random shallow conv nets change intensity and texture while keeping shape | Ouyang et al., IEEE TMI 2023 (`Analysis/14` section 2.2) |

**Honest chances** (our judgement from section 1 and section 2, not a measurement):

| Claim | Chance |
|---|---|
| Beats YOLOv8s-seg (the article's model) out of fold on macro-F1 | About 2 in 3 (every dense model already does; module 1 targets exactly this) |
| Reaches the ConvNeXt U-Net (not significantly worse) out of fold | About 1 in 3 |
| Significantly beats **all** our baselines out of fold on macro-F1 | About 1 in 10 |
| Significantly beats all our baselines on Dice | About 1 in 20 |
| Beats all baselines on FracAtlas | About 1 in 6 (it starts last) |

**Cost:** about 2 days of code (Ultralytics needs a custom model file, a custom loss and a custom trainer for modules 1, 2 and 4), one 5-fold Kaggle run of about 3–3.5 h, then the ablations (4 more runs of about 3 h each) only if it passes.

---

## 5. Options for the person

| | Option | What it claims | Chance | Cost |
|---|---|---|---|---|
| **1 (recommended)** | **Robust network for unseen hospitals (`Analysis/14` direction), with a YOLO arm.** The same training method is applied to the ConvNeXt U-Net (main arm) and to the article's YOLOv8s-seg (second arm) | Main: beats all 10 baselines on FracAtlas detection, not worse in-domain. Second arm: the method also lifts the article's own model on a new hospital | Main about 1 in 2; YOLO arm improves YOLO about 1 in 2 | About 1 day of code; two Kaggle runs (about 4.5 h and 3 h, can run at the same time); one FracAtlas job |
| 2 | Fracture-Aware Multi-Task YOLO as the main method (section 4) | Beats all baselines in-domain | About 1 in 10 | About 2 days of code; one 3–3.5 h run before we know |
| 3 | Write the paper with what we have | Benchmark, label-limit finding, explainability | Certain, but no "beats our baselines" claim | Low |

**Why option 1 and not option 2:** option 2 starts from our weakest baseline and needs a gain two to four times larger than the literature reports. Option 1 works where models really differ (on FracAtlas, specificity ranges from .30 to .96 among models trained on the same data), and its YOLO arm still answers the person's question: it tests a YOLO-based model, and it links the paper directly to the article's own model.

---

## 6. Plan for option 1, step by step (nothing runs until the person picks)

1. **Fix the external set first.** Add the about 170 never-opened healthy FracAtlas hip images by the existing crop rule. Freeze the list.
2. **Fix the pass rule before any run** (draft in `Analysis/14` section 3), the same for both arms:
   - Main arm: FracAtlas AUC higher than all 10 baselines, or specificity at matched sensitivity significantly higher (McNemar, Holm across the 10); out-of-fold Dice no more than .010 below the ConvNeXt U-Net; accuracy not significantly lower than any baseline.
   - YOLO arm (supporting evidence only): FracAtlas AUC and specificity of the robust YOLO against plain YOLOv8s-seg; in-domain macro-F1 not significantly lower than plain YOLOv8s-seg.
3. **Code** (about 1 day): causality-inspired augmentation plus random amplitude spectrum synthesis as one image-only transform, used by our ConvNeXt U-Net trainer and, through an Ultralytics callback, by the YOLO trainer. Settings from the papers, never tuned on FracAtlas or the test set. Unit tests and a smoke run.
4. **Kaggle (Save Version):** two runs at the same time, the robust ConvNeXt U-Net (about 4.5 h) and the robust YOLOv8s-seg (about 3 h). Then one FracAtlas inference job for both.
5. **File and judge** with the usual scripts: run statistics, breakdown, the standard metric table, and a FracAtlas comparison against all 10 baselines.
6. **Explainability:** pointing game and deletion test, as for the earlier methods; for YOLO, the centre of its mask.

## 7. Plan for option 2, step by step (only if the person picks it)

1. Fix the pass rule: out-of-fold macro-F1 at least +.020 over the ConvNeXt U-Net with p < .05 against both ConvNeXt U-Net runs, Holm across all 10 baselines; Dice not lower than .777 − .010; test ensemble accuracy not lower than the ConvNeXt U-Net's 182/210 by more than the test set can detect.
2. Code modules 1–5 (section 4) as an Ultralytics custom model, loss and trainer; unit tests; smoke run on 50 femurs.
3. One 5-fold Kaggle run (about 3–3.5 h). If it fails the pass rule, stop and decide with the person (no reframing).
4. Only if it passes: ablations, each module removed once (4 runs), a second seed, the FracAtlas job.

---

## 8. Sources

- [González et al., Classification and segmentation of hip fractures in x-rays (Insights into Imaging 2025)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12000489/)
- [Sun et al., Enhanced fracture diagnosis based on critical regional and scale aware in YOLO (arXiv 2509.23408)](https://arxiv.org/html/2509.23408v1)
- [Sun et al., FracDetNet: dual-focus attention and multi-scale calibration (arXiv 2509.23416)](https://arxiv.org/pdf/2509.23416)
- [Chien et al., YOLOv8-AM: attention mechanisms for paediatric wrist fracture detection (arXiv 2402.09329)](https://arxiv.org/pdf/2402.09329)
- [Tariq et al., YOLO11-driven wrist fracture detection (Mathematics 2025)](https://www.mdpi.com/2227-7390/13/9/1419)
- [Wang et al., SCFAST-YOLO for AO classification of distal radius fractures (Frontiers in Medicine 2025)](https://www.frontiersin.org/articles/10.3389/fmed.2025.1635016/full)
- [Shen et al., Improved YOLOv8 with average pooling downsampling for intertrochanteric fractures (Frontiers in Medicine 2026)](https://www.frontiersin.org/journals/medicine/articles/10.3389/fmed.2026.1759383/full)
- [Yilmaz et al., Automated hip fracture detection and classification compared with 35 clinicians (Scientific Reports 2025)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12062471/)
- [Yang et al., YOLOv8-Seg for osteoporotic vertebral fractures (Frontiers in Radiology 2025)](https://www.frontiersin.org/articles/10.3389/fradi.2025.1651798/full)
- [Sun et al., FALS-YOLO for brain tumour detection and segmentation (Sensors 2025)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12526563/)
- [Zhou et al., AMAY-Net for liver and gallbladder segmentation (PeerJ Computer Science 2025)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12453648/)
- [Nizar, Domain-guided YOLO26 with composite loss for fetal head ultrasound (arXiv 2603.26755)](https://arxiv.org/html/2603.26755v2)
- [Mansoori et al., Self-prompting polyp segmentation with hybrid YOLO–SAM 2 (arXiv 2409.09484)](https://arxiv.org/html/2409.09484v1)
- [Sapkota et al., YOLO26: key architectural enhancements (arXiv 2509.25164)](https://arxiv.org/html/2509.25164v5)
- [Chakrabarty, YOLO26: an analysis of the NMS-free framework (arXiv 2601.12882)](https://arxiv.org/pdf/2601.12882)
- [Robinson et al., RF-DETR: real-time detection transformers (arXiv 2511.09554)](https://arxiv.org/html/2511.09554v2)
- [Ouyang et al., Causality-inspired single-source domain generalization (arXiv 2111.12525; IEEE TMI 2023)](https://arxiv.org/abs/2111.12525)

Some numbers for the 2025–2026 papers come from reading the papers' tables; where a paper's text and tables disagree (Fracture-YOLO's parameter count, FracDetNet's mAP50, SCFAST-YOLO's speed), we quote the table. Our own numbers come from `scripts/yolo_gap_check.py`, the baseline table (`results/analysis/M1_baseline_table/report.md`) and the FracAtlas zero-shot summary (`results/N_fracatlas_zero_shot/summary.md`).

---

## 9. The person's choice and the plan fixed before any code result (2026-12-04)

On 2026-12-04 the person chose **option 2, the Fracture-Aware Multi-Task YOLO**, as the main method. This section fixes every setting and the pass rule **before** the code is run on the data. Nothing here is tuned afterwards.

### 9.1 The method, module by module (fixed settings)

Base: YOLOv8s-seg from the official COCO weights, 1024 px, 100 epochs, batch 8, final weights, no validation-based choice: the same protocol as our YOLOv8s-seg baseline. Every new layer starts as "no change" (zero-initialised) where possible, so training begins from the article's model.

| Module | What is built | Fixed settings |
|---|---|---|
| 1. Fracture presence head | From the three neck outputs: a 1×1 conv on the finest one (stride 8) plus the deepest one (stride 32) projected and upsampled, giving one 128-channel map. Average- and max-pooled over the image, then a linear layer gives one "fracture present" logit | Binary cross-entropy. Target: the training image contains at least one fracture outline (this stays correct when Ultralytics' mosaic puts four femurs in one image) |
| 2. Location-then-grade head with deformable sampling | The same 128-channel map goes through a 3×3 deformable convolution (offsets start at zero, so it starts as a plain conv). A 1×1 conv gives a fracture attention map. Features are averaged with the attention as weights, then a small layer predicts the location (neck, pertrochanteric, subtrochanteric) and the grade within the location (low or high for neck and pertrochanteric; subtrochanteric has no grade) | Training: one pooled vector per outlined fracture, with the attention limited to that fracture's box. Losses: cross-entropy for the location, binary cross-entropy for the grade. The attention map is trained against the outline (binary cross-entropy). Prediction: the attention over the whole femur image |
| 3. Critical-region attention in the neck | A residual CBAM block (channel then spatial attention) on each of the three neck outputs that feed the YOLO head | Output = x + γ · CBAM(x), γ a learned scalar starting at 0 |
| 4. Finer mask prototypes and a Dice term | The prototype maps are upsampled ×2 (to 1/2 of the input) and refined by a residual 3×3 conv whose last batch-norm starts at zero. Training outlines are rasterised at 1/2 resolution (Ultralytics `mask_ratio` 2, default 4). The mask loss adds a soft Dice term, inside the box, to Ultralytics' cross-entropy | Dice weight 1.0 per fracture |
| 5. Causality-inspired intensity augmentation | With probability 0.5 per training image: either a random shallow conv net (4 layers, random 1×1 or 3×3 kernels, leaky ReLU, output rescaled to the input's norm) blended with the original by a random weight, or two such views blended through a smooth random map. Applied to the grey image, then copied to the 3 channels | Ouyang et al. settings: 4 layers, 2 intermediate channels; blend weight uniform in [0, 1]; smooth map from a 4 × 4 random grid, bilinear |

Loss weights: presence + location + grade = 1.0, attention map = 1.0, both scaled by the batch size like Ultralytics' own losses. These are round defaults set once, not tuned.

### 9.2 The decision rule at prediction (fixed)

For each femur image the model gives (a) YOLO's instances, each with a class, a confidence and a mask, and (b) the head's fracture probability p and its 5 class probabilities h₁…h₅ (location × grade).
- Per-class score: q_c = 0.5 · h_c + 0.5 · (highest YOLO confidence of class c, 0 if none).
- Fracture score: 0.5 · p + 0.5 · (highest YOLO confidence of any class). The fracture threshold is fitted on the out-of-fold femurs (Youden) and applied unchanged to the test set, as for every model.
- Class: the class with the highest q_c.
- Mask: the mask of YOLO's highest-confidence instance (class-agnostic).
- 5-model test ensemble: p, h and the YOLO confidences are averaged over the 5 models first, then the same formulas; the mask is the majority vote of the models that call a fracture, as for the YOLO baseline.

Also recorded in the same run, as secondary results (no extra training): "head only" (score p, class from h) and "YOLO only" (the article's rule on the same network).

### 9.3 Pass rule (fixed now, before any run)

The method passes only if **all three** hold:
1. **Out-of-fold macro-F1 at least .845** (ConvNeXt U-Net .825 + .020), better than **both** ConvNeXt U-Net runs with paired bootstrap p < .05, and better than every one of the 10 baselines after Holm correction.
2. **Out-of-fold Dice (missed fracture = 0) at least .767** (ConvNeXt U-Net .777 − .010). Dice cannot be raised much by any network on these outlines (`Analysis/14`), so it must not get worse; a gain is not required.
3. **Test set, 5-model ensemble:** 6-class accuracy and macro-F1 not significantly lower than the ConvNeXt U-Net's (paired bootstrap, p ≥ .05 for "lower"). The numbers are reported next to the article's.

Reported in any case, not part of the pass rule: the comparison with YOLOv8s-seg (the article's model) out of fold and on the test set, AUC, Garden I-II recall, specificity, IoU, HD95.

**If it fails:** we stop and decide together. No reframing, no new settings, no second try with changed weights.
**If it passes:** ablations (each of modules 1+2, 3, 4 and 5 removed once: 4 runs), a second seed, the FracAtlas zero-shot job and the explainability tests.

### 9.4 Run plan

1. Code: `src/femurseg/fracyolo.py` (model, loss, trainer, augmentation) and `scripts/train_fracyolo.py` (same folds, outputs and filing as the YOLO baseline). Unit tests and a CPU smoke run.
2. One Kaggle run, `N3_fracyolo` (Save Version, two T4 GPUs, folds two at a time): about 3.5 h (the YOLO baseline took 2.9 h; the finer prototypes and the extra head add an estimated 15–25%).
3. File the run and judge it with the scripts used for every earlier method, against the rule in 9.3.

### 9.5 First Kaggle run: trained, then stopped before predicting (2026-12-04)

1. **What happened.** `N3_fracyolo` (code at commit b9749a9) trained all 5 folds for the full 100 epochs, about 176 min per fold and 529 min in all (two folds at a time). Right after training, Ultralytics runs a last validation of the final weights in half precision. In that mode the new head's pooled vector (summed in float32) met half-precision weights, and every fold stopped with `RuntimeError: mat1 and mat2 must have the same dtype, but got Float and Half`. No out-of-fold or test predictions were written, so the pass rule could not be applied.
2. **Why the tests missed it.** Training uses automatic mixed precision, which casts the vector by itself; the unit tests and the CPU smoke run never use half precision. The run itself is not affected: the 100 training epochs ran as planned.
3. **Fix (Step 36).** The pooled vector is now returned in the dtype of the features, so the head runs in float32, mixed precision and half precision. Training is numerically unchanged, because under mixed precision the following layer already cast the vector to half. A new unit test runs the whole model in half precision and checks that its probabilities match float32; it fails on the old code.
4. **Recovery without retraining.** `scripts/train_fracyolo.py --weights-from N3_fracyolo` loads each fold's final weights (`last.pt`, the weights the protocol uses) from the earlier version's output and writes the predictions with the same settings, decision rule and threshold rule, exactly as the first run would have after training. The CPU smoke test checks that this mode gives the same per-case results as a run that trains and predicts in one go. Kaggle run `N3_fracyolo_predict` (about 35 min). The pass rule of section 9.3 applies to its results unchanged.
5. **Recovery run.** `N3_fracyolo_predict` (code at 79fdde4, 2026-12-05) loaded the 5 final weight files (each trained 100 epochs; md5 in each `fold_meta.json`) and wrote all out-of-fold and test predictions in 6.9 min. Filed as register line 51.

### 9.6 Verdict against the pass rule: the method FAILS (2026-12-05)

Statistics: `results/analysis/N3_fracyolo_vs_baselines/` (`scripts/run_stats.py`, paired bootstrap by x-ray, Holm across the 11 comparisons).

| Part of the pass rule | Required | Fracture-Aware Multi-Task YOLO | Result |
|---|---|---|---|
| 1. Out-of-fold macro-F1 | at least .845, and better than both ConvNeXt U-Net runs (p < .05) and all 10 baselines after Holm | **.724**; ConvNeXt U-Net .825 and .825 (difference −.101, p = .0002 each); significantly LOWER than 6 of the 10 baselines after Holm, better than none | **Fails** |
| 2. Out-of-fold Dice (missed = 0) | at least .767 | **.765** (ConvNeXt U-Net .777) | **Fails, narrowly** |
| 3. Test-set 5-model ensemble not significantly lower than ConvNeXt U-Net | p ≥ .05 for "lower" | accuracy 87.1% against 86.7% (p = 1.0); macro-F1 .792 against .779 (p = .73) | Holds |

All three parts had to hold, so the method fails. As fixed in section 9.3, we stop and decide together; no setting is changed and no second try is made under this rule.

**Why it failed (out of fold, 1,043 femurs):**
1. **Detection got better, as module 1 intended.** Missed fractures fell from 51 (the article's YOLOv8s-seg) to 24, and false alarms from 11 to 8. The ConvNeXt U-Net misses 19.
2. **Grading got worse, and that sank macro-F1.** Wrong classes on detected fractures rose from 113 (YOLOv8s-seg) to 133 (ConvNeXt U-Net: 99). Most of the loss is in neck Garden I-II, the smallest class (57 femurs): YOLO's own top box gets 35 of them right, the head's class argmax only 5 (it calls 37 of them Garden III-IV), and the fixed 50/50 mix gets 12. Per-class F1 of Garden I-II: .308 against .492 for YOLOv8s-seg and .620 for the ConvNeXt U-Net. The head's grade loss was not weighted by class, so it learnt the majority grade.
3. **The outline improved but not enough.** Dice .765 against .740 for YOLOv8s-seg (finer prototypes and the Dice term helped, and fewer missed fractures count as 0), still below the ConvNeXt U-Net's .777.
4. **Secondary results from the same run (reported, not used for the verdict):** "YOLO only" (the article's rule on this network) reaches out-of-fold macro-F1 .765, above YOLOv8s-seg's .744 but far below the .845 needed and the ConvNeXt U-Net's .825; "head only" .679. So no rule on this network would have passed.
5. **Test set:** accuracy 87.1% and macro-F1 .792 are level with the ConvNeXt U-Net (86.7%, .779) and the article (86.19%), with differences far inside what 210 femurs can detect (section 0).

**What this means.** Like segment-and-zoom (`Analysis/11`) and the Boundary-Guided Consensus Network (`Analysis/13`), the YOLO-based method does not beat the ConvNeXt U-Net on these labels. The finding that does hold: a presence head halves YOLO's missed fractures (51 to 24) with no extra cost at prediction, but on this dataset that does not carry into the 6-class result.

