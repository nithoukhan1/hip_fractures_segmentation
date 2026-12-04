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
| 4. Higher-resolution mask prototypes + Dice/boundary loss | Outline Dice .801 against .809 on shared femurs | Prototypes at 1/4 resolution instead of 1/8, plus a Dice + Lovász term in the mask loss | Domain-guided YOLO26 composite loss (2026) |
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
