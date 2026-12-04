# Report 13: A new method aimed at segmentation quality: what the article measured, every baseline, the Dice headroom, and three candidates

**Date:** 2026-12-02 · **Status:** proposal. Nothing trains until the person picks a candidate.

**Why this report exists.** Six approaches did not beat our own ConvNeXt U-Net on classification accuracy (SLG-Net, RefFrac, ensembles, segment-and-zoom, higher resolution, a larger encoder). With the person we agreed to change the main target to **segmentation quality** (Dice and IoU of the fracture region). The person asked:
1. Did the base article also judge its model on Dice, or is that only us?
2. How many baselines did we train, what are their results, and why compare mainly with ConvNeXt U-Net?
3. Proceed to a new method, and explain why it was chosen and where it comes from. It must be at SCI JCR Q2/Q3 level and come from deep research.

**Short answers.**
1. **Not only us.** The article reports Dice as one of its three main results (Dice 0.77 is the first number in its abstract). It chose its final model by classification accuracy, though.
2. **Ten baselines.** Seven of them produce masks. ConvNeXt U-Net has the best Dice of all of them, so it is the bar. The new method will still be tested against **every** baseline.
3. **Dice has some room, but not much.** A gain of about 0.01 Dice is the smallest we can prove, and realistic room is about 0.01 to 0.03. Twenty variants of our networks all land between 0.770 and 0.784. More capacity does not help, so the method has to attack **where the outline ends**, not the network size.
4. **Recommendation:** *consensus-aware training from single-reader outlines*. This is a noise-robust learning method for fracture-region masks, built on CVPR 2022, ICLR 2023, IPMI 2021 and Medical Image Analysis 2025 work. A cheap boundary-aware candidate runs beside it, and a SAM-based refiner is kept as the fallback.

---

## 1. What the base article measured

Source: González et al., *Insights into Imaging* 2025;16:86 (the PDF in the project files), sections "Evaluation", "Results" and Tables 2 and 3.

| Question | What the article does |
|---|---|
| Which tasks? | Segmentation **and** classification with one YOLOv8 segmentation network. The class of the drawn region gives the diagnosis (no fracture, or one of five fracture types). The conclusion says they "modeled femoral fracture detection and classification as an image segmentation problem" |
| Which metrics? | Three: **AUC** for fracture yes/no, **accuracy** (and a confusion matrix) for the 6 classes, and the **Dice coefficient** for the fracture region ("average Dice Similarity Coefficient between annotated fracture regions and the regions automatically detected") |
| Headline result | Abstract: "a Dice coefficient of 0.77 (95% CI 0.56–0.98) for segmenting fractures, an accuracy of 86.2% … and an AUC of 0.981" |
| How was the final model chosen? | By **classification accuracy**: "within those parameters, the model that had better validation accuracy". Table 2 shows that Dice and accuracy disagree (Dice was best at 640 px, accuracy at 1024 px), and they went with accuracy |
| IoU? | Not reported. We add it, because it is a standard segmentation metric |
| Comparison with other methods | Only on AUC and accuracy (Table 3), because the classifier baselines have no masks |

**So:** the article treats segmentation as its main task and reports Dice as a main result. Making Dice and IoU our primary target follows the article. It is not a change of rules. What is different is that we will choose and judge the method by Dice, while the article chose by accuracy.

Their Dice of 0.77 is not directly comparable with ours. They report one selected model, and the text does not say how missed fractures are counted. We count a missed fracture as 0. Our retraining of their exact model gets 0.725 on the test set (ensemble) and 0.740 out of fold.

---

## 2. Every baseline we trained

All ten were trained on the same 5 folds of the 1,043 training femurs and scored by the same code. *Out of fold* means each femur is predicted by the fold model that never saw it (1,043 femurs, 680 fractured). *Test* means the released 210 femurs (145 fractured), predicted by the ensemble of the 5 fold models. Dice and IoU are computed on fractured femurs, and a missed fracture counts 0. Sources: `results/analysis/standard_metrics_all_runs/standard_metrics.md` and `results/analysis/M1_baseline_table/report.md`.

| # | Baseline | Type | Out of fold: Dice / IoU | Out of fold: accuracy / macro-F1 | Test: Dice / IoU | Test: accuracy / macro-F1 |
|---|---|---|---|---|---|---|
| 1 | YOLOv8s-seg (the article's model, our retraining, 1024 px) | segmenter | .740 / .625 | 83.2% / .744 | .725 / .594 | 88.1% / **.845** |
| 2 | YOLOv8s-seg at 640 px | segmenter | .746 / .630 | 82.6% / .751 | .731 / .599 | 83.8% / .787 |
| 3 | YOLO11s-seg | segmenter | .743 / .628 | 82.2% / .719 | .730 / .599 | 85.2% / .801 |
| 4 | DenseNet-121 | classifier (no mask) | – | 86.8% / .802 | – | 85.7% / .760 |
| 5 | EfficientNet-B4 | classifier (no mask) | – | 84.8% / .755 | – | 81.0% / .744 |
| 6 | ConvNeXt-T classifier | classifier (no mask) | – | 86.4% / .784 | – | 84.8% / .742 |
| 7 | ResNet-34 U-Net | segmenter | .748 / .626 | 86.3% / .800 | .711 / .579 | 86.7% / .799 |
| 8 | ResNet-34 DeepLabV3+ | segmenter | .749 / .629 | 86.2% / .800 | .698 / .573 | 86.2% / .778 |
| 9 | SegFormer-B2 | segmenter | .766 / .644 | 87.9% / .817 | .737 / .604 | **88.1%** / .804 |
| 10 | **ConvNeXt U-Net** | segmenter | **.777 / .658** | **88.4% / .825** | **.744 / .611** | 86.7% / .779 |

**Why ConvNeXt U-Net is the one to beat.**
- It has the best Dice and IoU in every view: out of fold, test ensemble, and test fold models one by one.
- Out of fold, its Dice is significantly above every other segmenter: +.011 over SegFormer-B2 and +.028 to +.037 over the rest (Holm-corrected p ≤ .0003, the segmenter analysis).
- So if a new method significantly beats ConvNeXt U-Net, it almost certainly beats the others too. ConvNeXt U-Net is the hardest bar, not the only comparison.

**The new method is still compared with every baseline:**
- **Segmentation (Dice, IoU, HD95):** against all seven mask-producing baselines, with paired tests and a Holm correction across the seven.
- **Classification (accuracy, precision, recall, F1, AUC):** against all ten. The three classifiers have no masks, so they appear only in the classification tables.
- **Classification bar:** the method should not lose to any baseline. On the test set, YOLOv8s-seg's ensemble has the highest macro-F1 (.845) and SegFormer-B2 the highest accuracy. Neither differs significantly from ConvNeXt U-Net.

---

## 3. The key check: how much room is there in Dice?

This check was done before proposing anything. If the Dice gap had also been tiny, this report would say so. Computed from the filed per-femur results (`per_case_oof.csv`, `per_case_test_ensemble.csv`) of the runs listed.

### 3.1 The numbers

| What | Value | What it means |
|---|---|---|
| ConvNeXt U-Net, out of fold Dice | .777 (second identical run .778) | The bar |
| Best of all ~20 networks we trained (baselines, SLG-Net chain, RefFrac variants, segment-and-zoom) | .781 (segment-and-zoom; AASN-style and random-reference models also .781) | Architecture changes moved Dice by at most +.004. **More capacity does not help** |
| "Oracle": for each femur, the best of the six standard segmenters | .837 | The models disagree femur by femur. Up to +.06 exists in principle, but no real model can pick the best one per femur |
| The one training image annotated twice (pixel-identical pair 00397/00399) | IoU .70 = Dice .82 | A rough ceiling on how well two outlines of the same fracture agree. ConvNeXt U-Net, at .777, is already close to it (one pair only, so weak evidence) |
| Retraining ConvNeXt U-Net identically, change in one femur's Dice | SD .079 per femur | The network is unsure **where the outline ends**. Two identical runs draw noticeably different outlines on the same femur |
| **Smallest Dice gain we can prove** (paired, 80% power) | **.008 out of fold; .009 on the test ensemble; .013–.023 on a single fold** | Much better than classification, where about 2 accuracy points were needed. One fold alone cannot see gains under about .02 |

### 3.2 Where the Dice is lost (ConvNeXt U-Net, out of fold)

| Source of the lost Dice (total loss 1 − .777 = .223) | Share |
|---|---|
| Femurs with Dice below .5 (bad outlines, few) | .016 |
| Femurs with Dice .5 to .8 (outline in the right place, extent wrong) | **.097** |
| Femurs with Dice of at least .8 (good outlines, border slack) | **.082** |
| Missed fractures | almost 0 (19 of 680 called "no fracture") |

**By class** (out of fold Dice): Garden I-II **.624** (57 femurs), subtrochanteric **.682** (36), Garden III-IV .773, Evans I-II .766, Evans III-V .852. HD95 is about 60 px at full resolution, so the errors are about **how far the region extends**, not pixel-level edges.

**On the test set.** Neck fractures drop from .745 out of fold to .674, while pertrochanteric ones hold (.817 → .808). Every model draws test neck regions about **1.7 times larger** than the reference outlines. The test outlines were reviewed by a committee, while training outlines were drawn by one radiologist each (article, "Reference standard"). The earlier finding of 35 to 40% smaller test neck masks belongs here.

### 3.3 What this means, honestly

- **There is room, but it is modest.** Realistically +.01 to +.03 out of fold, and more on the test set for neck fractures. It is not the "big room" the classification target lacked, but it is enough, and a gain of about .01 can be proven statistically.
- **Bigger or different networks will not find it.** Twenty variants sit within .770–.784. A method that gains has to deal with the **uncertainty of the outline itself**: most of the loss comes from where the region ends, and identical runs disagree on it.
- **The pass bar must be set above noise:** at least +.010 out of fold, with p < .05 (section 6).
- **Risk, stated plainly:** if the training outlines themselves only agree to about .82, then out of fold (scored against single-reader outlines) is the hardest place to show a gain. The committee-reviewed test set and FracAtlas, with independent annotators, are where a method that learns the "consensus" outline should show the most.

---

## 4. What the literature offers (2021–2026)

The searches covered noisy-label segmentation, boundary and shape-aware supervision, foundation-model (SAM) refinement, and fracture segmentation on radiographs. They ran on 2026-12-02, with full sources in section 9.

| Line of work | Key papers (venue) | What they show | Fit for this dataset |
|---|---|---|---|
| **Learning from noisy or inconsistent segmentation labels** | Liu et al., ADELE (CVPR 2022); Yao et al., spatial label correction (ICLR 2023); Islam and Glocker, spatially varying label smoothing (IPMI 2021); Wang et al., GSD-Net (Medical Image Analysis 2025); Qian et al. 2025 and Dong et al. 2024 (arXiv) | Networks fit the consistent part of the labels first and memorise label errors later. Correcting labels near the boundary, or softening boundary targets, gains about +0.3 to +5 Dice points. Those gains were mostly measured with **synthetic** noise (masks eroded or dilated by 3–15 px) on organ, lesion and polyp data, including one X-ray set (Shenzhen lungs) | **High.** Our training outlines are single-reader and boundary-noisy: one duplicate pair at .82 Dice, seed spread .079 per femur. The test outlines are committee-reviewed, which is exactly the clean-test evaluation this literature asks for but rarely has with real data |
| **Boundary- and shape-aware supervision** | Xue et al., signed distance maps (AAAI 2020); Kervadec et al., boundary loss (Medical Image Analysis 2021); Sun et al., Boundary Difference over Union loss (MICCAI 2023) | About +0.5 to +2 Dice and lower HD95 on organs, usually by sharpening edges | **Medium.** Targets the border slack of good outlines (.082 of our loss), but the methods are well known, so novelty is low |
| **Foundation-model mask refinement** | Ma et al., MedSAM (Nature Communications 2024); Lin et al., SAMRefiner (ICLR 2025); Ahmed et al. (Eng Appl AI 2026, MedSAM-refined labels for fracture instance segmentation on FracAtlas) | Refining a coarse mask with SAM: mask IoU 81.4 → 86.9 on natural images (DAVIS). For fractures, only Ahmed et al. use it, and only to clean labels offline | **Medium, risky.** SAM follows crisp object edges, but our regions are loose areas around a fracture (already noted in `Analysis/03`). A close competitor exists |
| **Fracture segmentation on radiographs** | PENGWIN 2024 challenge (pelvic fragments in simulated X-rays, best IoU .77); FracSegmentator (AAAI 2026, trauma-prior contrastive learning); González et al. 2025 | Most work is detection or classification. Fracture **region** segmentation with type and grade exists only in the base article. Nobody else has published on HUSJA-UA (our check of 2026-11-26) | Confirms the gap |

---

## 5. Three candidate methods

None repeats the six earlier approaches. Those changed capacity, resolution, cropping, references or ensembling to raise accuracy. These change **what the network is taught about the outline**.

### Candidate 1 (recommended): consensus-aware training from single-reader outlines

**Idea in one sentence.** Treat the training outline as an uncertain annotation near its border, and let the network correct it as it learns. It should then learn the consistent core of the fracture region that independent readers agree on, instead of memorising one reader's margin.

**Where it comes from.**
- **ADELE** (Liu et al., CVPR 2022): segmentation networks learn clean labels early and memorise label noise later. Labels are corrected at the point memorisation begins, plus a cross-scale consistency term.
- **Spatial label correction** (Yao et al., ICLR 2023): segmentation label noise is spatially correlated and sits at the boundary. It is modelled as a Markov process and corrected progressively, with guarantees.
- **Spatially varying label smoothing** (Islam and Glocker, IPMI 2021): boundary targets are softened in proportion to annotation uncertainty.
- **GSD-Net** (Wang et al., Medical Image Analysis 2025): distance-aware weighting and label refinement for noisy medical segmentation, including X-ray.
- **The base article itself:** training outlines by one of two radiologists (3 and 20 years' experience), test outlines reviewed by a committee. Its future work names label quality and "semi-automated labeling".

**What we build** (same ConvNeXt U-Net, same classification head, input 768 × 512, schedule and augmentation; only the training targets and one loss term change):
1. **Boundary-band soft targets.** Inside a band of ±12 px around the outline (at 768 × 512), the target becomes a smooth function of the signed distance to the outline (temperature 4 px). Outside the band, targets stay hard. Defaults come from the spatially varying label smoothing paper, and nothing is tuned on our data.
2. **Teacher-guided correction inside the band only.** A weight-averaged teacher (EMA 0.999) of the network runs alongside it. From the early-learning point onward, a band pixel whose teacher probability is confidently against its label (above .8 or below .2) takes the teacher's value. The early-learning point is ADELE's rule, or fixed at 40% of training. Pixels outside the band are never changed, so the method cannot invent or erase a fracture.
3. **Cross-scale consistency** (from ADELE). The student's masks at scale 1.0 and 0.75 must agree.
4. **Inference** is a single network (the teacher), at the same cost as ConvNeXt U-Net. No ensembles and no test-time tricks.

**Why it fits this dataset's known weak points.**
- Most of the lost Dice is about where the region ends (.097 + .082 of the .223). This method works exactly on that band.
- Identical retraining changes a femur's Dice by .079 SD, a sign the network memorises inconsistent margins. Correction and consistency are designed to reduce this.
- Small, thin regions (Garden I-II, subtrochanteric) suffer most from a wrong margin, because the margin is a large share of a small region.
- **Train/test outline difference (neck masks 35–40% smaller in the test set).** The method has **no setting that shrinks masks** and uses nothing from the test set. Its motivation comes from the article's published labelling protocol and from training-set evidence. If it learns the consensus core, the committee-reviewed test set and FracAtlas (whose outlines are tight) should show it. If it does not, they will show that too.

**What is novel against the literature.**
1. Noise-robust segmentation methods have been tested almost only on **synthetic** noise (eroded or dilated masks) on organs and lesions. HUSJA-UA gives a **real** case: single-reader training outlines and committee-reviewed test outlines. That is, as far as our search found, the first real benchmark of this kind for **fracture regions on radiographs**.
2. It is the first fracture-region segmentation method that models outline uncertainty, jointly with fracture type and grade classification.
3. It is evaluated on three label sources: out of fold (single readers), test (committee) and FracAtlas (another hospital and other annotators). This directly answers the article's stated future work on label quality and generalisation.

**Ablation chain for the paper** (each step on 5 folds): ConvNeXt U-Net, then plus soft band, then plus teacher correction, then plus consistency.

**Expected gain** (our estimate, not a measurement). Out of fold +.005 to +.015 Dice. Test +.01 to +.03, mostly neck fractures. FracAtlas Dice up slightly. Classification unchanged (±.01 macro-F1). Literature gains (+0.3 to +5 points) are inflated by synthetic noise, so we expect the low end. **Chance of passing the out-of-fold bar: roughly one in three to one in two.**

**Kaggle cost.** About 1.3 times ConvNeXt U-Net (one extra teacher forward pass). That is about **3 h for 5 folds and the test set** on one T4 x2 session (ConvNeXt U-Net measured 2.3 h).

**Explainability.** The mask itself, as in the article. A per-pixel uncertainty map of the border band (standard: predictive probability). Plus the pointing game and deletion tests we already run.

### Candidate 2: boundary- and shape-aware supervision

**Idea.** Add a second output that predicts the **signed distance to the outline** (Xue et al., AAAI 2020), and train with a boundary-aware loss (Boundary Difference over Union, Sun et al., MICCAI 2023; boundary loss, Kervadec et al., Medical Image Analysis 2021). The network is then penalised for misplacing the outline, not only for wrong pixels.

- **Fits:** the border slack of good outlines (.082 of the lost Dice) and HD95.
- **Novel:** low on its own. These are well-known losses, so as a stand-alone paper it is closer to Q3/Q4. It is most useful as a cheap second arm. If it helps, it can become one component of Candidate 1.
- **Expected:** +.005 to +.01 out of fold, lower HD95. **Kaggle cost:** about 2.4 h for 5 folds (almost no extra compute).

### Candidate 3 (fallback): foundation-model refinement of our masks

**Idea.** Keep ConvNeXt U-Net, and refine its mask with a medical Segment Anything model, MedSAM (Nature Communications 2024). Its mask decoder is fine-tuned on our training folds and prompted with the ConvNeXt U-Net box and coarse mask, as in SAMRefiner (ICLR 2025). The image encoder is frozen and its features are cached once. The decoder learns from training outlines made coarse on purpose (random dilation, erosion and warping), so no fold leaks.

- **Fits:** mid-range outlines (.097 of the loss). Foundation features may also travel better to FracAtlas.
- **Against:** SAM follows crisp object edges, while our regions are loose areas. This was the reason it ranked low in `Analysis/03`. A close competitor (Ahmed et al. 2026) already uses MedSAM for fracture labels, which weakens novelty.
- **Expected:** 0 to +.02 out of fold, with high uncertainty. **Kaggle cost:** about 3 h (feature cache about 0.5 h, decoder about 0.5 h per fold). New code is needed for the SAM model and the prompts.

### Side by side

| | Candidate 1: consensus-aware training | Candidate 2: boundary- and shape-aware | Candidate 3: foundation-model refinement |
|---|---|---|---|
| Attacks | Where the outline ends; seed variance; train/test label quality | Border slack, HD95 | Mid-range outlines, domain shift |
| Literature level | CVPR 2022, ICLR 2023, IPMI 2021, Medical Image Analysis 2025 | AAAI 2020, MICCAI 2023, Medical Image Analysis 2021 | Nature Communications 2024, ICLR 2025 |
| Novelty for the paper | **High** (first real single-reader vs committee benchmark for fracture regions) | Low | Medium (close competitor) |
| Expected out-of-fold Dice gain | +.005 to +.015 | +.005 to +.01 | 0 to +.02 |
| Expected test and FracAtlas gain | **Largest** (consensus outlines) | Small | Uncertain |
| Kaggle, 5 folds | ~3 h | ~2.4 h | ~3 h + new code |
| Risk | Medium | Low risk, low reward | High |

---

## 6. Recommendation and the pass rule (to fix before any run)

**Recommendation.**
- Build **Candidate 1**, and run **Candidate 2** beside it in a second Kaggle session at the same time.
- Both reuse our existing ConvNeXt U-Net code, so the change is a few hundred lines with CPU tests here first.
- Keep **Candidate 3** as the fallback if both fail.

**Why 5 folds directly instead of fold 0 first.**
- On one fold, the smallest provable Dice gain is .013 to .023.
- The two identical ConvNeXt U-Net runs already differ by .012 on fold 0. A fold-0 screen therefore cannot tell a real +.01 gain from noise, and that is the size of gain we expect.
- Both candidates cost about 3 h for 5 folds, which is less than the last screening round took (3 to 5 h for three sessions).
- We would still stop after this one run if a candidate fails. Nothing else (seeds, FracAtlas, figures) starts until one passes.

**Pass rule** (proposed; fixed in this file before any run once the person agrees):
1. **Primary:** out-of-fold Dice (fractured femurs, missed = 0) is above ConvNeXt U-Net by **at least .010**, with a paired bootstrap over x-rays p < .05 against **both** filed ConvNeXt U-Net runs. IoU moves the same way.
2. **Against all baselines:** significantly higher out-of-fold Dice than each of the seven mask baselines (Holm-corrected).
3. **Classification not worse:** out-of-fold macro-F1 at least .815 (ConvNeXt U-Net .825 minus .010), and accuracy not significantly below any baseline.
4. **Test set (reported, judged once, nothing tuned on it):** test-ensemble Dice not lower than ConvNeXt U-Net's .744. We expect the larger gain here.
5. A passing method then gets a second seed, the FracAtlas zero-shot run, and the explainability tables.

**If neither passes**, we will say so plainly and stop to decide with you. We will not move to another idea or reframe the result.

---

## 7. What carries over unchanged

- The ten trained baselines and their tables: no retraining.
- The FracAtlas external test set and `scripts/eval_fracatlas.py`. The new method only needs its weights uploaded, as with segment-and-zoom.
- The standard-metric scripts (`scripts/run_standard_metrics.py`, `run_stats.py`, `run_breakdown.py`) and the explainability tests (pointing game, deletion).

## 8. Next steps (after the person picks)

1. Write the code for the chosen candidate(s) in `src/femurseg/`, with CPU tests here. Add the run entries to `kaggle/runs.json` and fix the pass rule in this file.
2. The person runs one or two Kaggle sessions with Save Version (about 3 h each, in parallel).
3. Analysis against every baseline with the standard metrics, then the decision.

## 9. Sources

Base article: González G, et al. Classification and segmentation of hip fractures in x-rays: highlighting fracture regions for interpretable diagnosis. *Insights Imaging* 2025;16:86. doi:10.1186/s13244-025-01958-y.

Noisy-label segmentation:
- Liu S, et al. Adaptive early-learning correction for segmentation from noisy annotations. *CVPR* 2022. https://openaccess.thecvf.com/content/CVPR2022/html/Liu_Adaptive_Early-Learning_Correction_for_Segmentation_From_Noisy_Annotations_CVPR_2022_paper.html (code: https://github.com/Kangningthu/ADELE)
- Yao J, et al. Learning to segment from noisy annotations: a spatial correction approach. *ICLR* 2023. https://iclr.cc/virtual/2023/poster/11471 · https://arxiv.org/abs/2308.02498
- Islam M, Glocker B. Spatially varying label smoothing: capturing uncertainty from expert annotations. *IPMI* 2021. https://arxiv.org/abs/2104.05788
- Wang T, et al. From noisy labels to intrinsic structure: a geometric-structural dual-guided framework for noise-robust medical image segmentation (GSD-Net). *Medical Image Analysis* 2025. https://arxiv.org/abs/2509.02419 (code: https://github.com/ortonwang/GSD-Net)
- Qian C, et al. Adaptive label correction for robust medical image segmentation with noisy labels. arXiv 2025. https://arxiv.org/abs/2503.12218
- Dong J, et al. Deep self-cleansing for medical image segmentation with noisy labels. arXiv 2024. https://arxiv.org/abs/2409.05024
- Mu C, et al. Not all pixels are equal: pixel-wise meta-learning for medical segmentation with noisy labels. arXiv 2025. https://arxiv.org/abs/2511.18894

Boundary and shape-aware supervision:
- Xue Y, et al. Shape-aware organ segmentation by predicting signed distance maps. *AAAI* 2020. https://arxiv.org/abs/1912.03849
- Kervadec H, et al. Boundary loss for highly unbalanced segmentation. *Medical Image Analysis* 2021.
- Sun F, Luo Z, Li S. Boundary difference over union loss for medical image segmentation. *MICCAI* 2023. https://arxiv.org/abs/2308.00220

Foundation-model refinement:
- Ma J, et al. Segment anything in medical images (MedSAM). *Nature Communications* 2024. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10803759/
- Lin Y, et al. SAMRefiner: taming Segment Anything Model for universal mask refinement. *ICLR* 2025. https://proceedings.iclr.cc/paper_files/paper/2025/hash/90800f46f84381b7891e1378ee850013-Abstract-Conference.html (code: https://github.com/linyq2117/SAMRefiner)
- Ahmed et al. Beyond prompt-only segmentation: foundation model-guided trust-region label refinement for single-stage bone fracture instance segmentation. *Eng Appl Artif Intell* 2026;115849. doi:10.1016/j.engappai.2026.115849

Fracture segmentation context:
- Sang Y, et al. Benchmark of segmentation techniques for pelvic fracture in CT and X-ray: summary of the PENGWIN 2024 challenge. arXiv 2025. https://arxiv.org/abs/2504.02382
- FracSegmentator: fracture instance segmentation with trauma-prior-guided contrastive learning. *AAAI* 2026. https://ojs.aaai.org/index.php/AAAI/article/view/37675

Our own numbers: `results/analysis/standard_metrics_all_runs/`, `results/analysis/M1_baseline_table/`, `results/analysis/C04_segmenters_vs_yolo/report.md`, and the per-femur files of the runs named in section 3, computed on 2026-12-02.

---

## 10. The three methods explained step by step, judged against the paper goal (added 2026-12-03 at the person's request)

**The paper goal, restated.** The proposed method must:
1. beat **all** our trained baselines on segmentation (Dice and IoU), with a significant difference, and not lose on classification;
2. generalise to **FracAtlas**, the external dataset;
3. be **explainable**;
4. use **standard metrics only**.

It must also be novel enough for an SCI JCR Q2 or Q3 journal.

### 10.1 First method: consensus-aware training from single-reader outlines (recommended)

**The problem it solves, in plain words.**
- Each training outline was drawn by one radiologist. Where a fracture region "ends" is a judgement call, so two readers draw different borders.
- The one image in the training set that was annotated twice shows this: the two outlines agree only to Dice .82.
- A normal network is told that every border pixel is certain. It learns each reader's personal border, and so it is unsure where to stop on a new femur. Retraining the same network changes a femur's Dice by .079 on average.
- Most of our lost Dice (.179 of .223) is exactly this border and extent error.

**Inspiration (where it comes from).**
1. *The base article.* Training outlines were drawn by single radiologists; test outlines were reviewed by a committee. Its future work names label quality.
2. *Adaptive early-learning correction* (Liu et al., CVPR 2022). A segmentation network first learns what is consistent across many labels, and only later memorises the errors. If you correct the labels at that turning point, the network keeps the consistent part.
3. *Spatial label correction* (Yao et al., ICLR 2023). Annotation errors in segmentation are not random pixels; they sit along the border and are spatially connected. Correction should therefore work on the border.
4. *Spatially varying label smoothing* (Islam and Glocker, IPMI 2021). Border pixels should get soft targets (for example 0.7 instead of 1), because readers disagree there.
5. *GSD-Net* (Wang et al., Medical Image Analysis 2025). Distance-aware weighting and label refinement for noisy medical segmentation, including X-ray data.

**Framework (what happens during training).**
1. The X-ray crop (768 × 512) goes into the same ConvNeXt U-Net, with the same mask output and the same classification head as our best baseline.
2. *Soft border.* For each training mask, the distance of every pixel to the drawn border is computed once. Pixels deep inside stay "fracture = 1", pixels far outside stay "0". Pixels within 12 px of the border get a soft value between 0 and 1 that depends on their distance.
3. *Teacher.* A slow-moving copy of the network (its weights are a running average of the student's weights) gives a steadier prediction.
4. *Correction, border band only.* Once the network passes its early-learning point, a border pixel whose teacher prediction is confidently opposite to the drawn label takes the teacher's value. Pixels outside the band never change, so a fracture can never be invented or deleted.
5. *Consistency.* The student must give the same mask on the image at full size and at 75% size.
6. The classification loss is unchanged.

**At test time** only one network runs, the teacher. The cost and speed are the same as ConvNeXt U-Net.

**Implementation, step by step.**
1. Add a border-distance function and the soft target to `src/femurseg/` (about 60 lines), with CPU tests on a few training masks.
2. Add the teacher, the correction rule and the consistency loss to the ConvNeXt U-Net training script as options (about 200 lines). Default settings come from the papers above; nothing is tuned on our data.
3. Add one run entry per ablation step to `kaggle/runs.json`. The ablation steps are: soft border only; plus correction; plus consistency (the full method).
4. You run it on Kaggle with Save Version: one session, about 3 h for 5 folds and the test set.
5. We score it with our existing scripts against all ten baselines, then on FracAtlas.

**Can it achieve the goal?**

| Goal | Can it? | How |
|---|---|---|
| Beat all baselines on Dice and IoU | **Possible, not certain** (about one in three to one in two) | It works on the border errors, which hold most of the lost Dice. It must reach at least +.010 out-of-fold Dice with p < .05. Only ConvNeXt U-Net is close, so beating it means beating the other six mask baselines too |
| Classification not worse | Likely | The classification part is unchanged |
| Generalise to FracAtlas | **The best of the three** | FracAtlas outlines come from other annotators and are tight. A network that learns the shared core rather than one reader's border should transfer better. The committee-reviewed HUSJA-UA test set is a second check of the same thing |
| Explainable | Yes | The mask shows where the fracture is (as in the article), plus a border-uncertainty map. Measured with the pointing game and deletion tests we already run |
| Standard metrics only | Yes | Dice, IoU, HD95, accuracy, precision, recall, F1, AUC |

**Is it Q2/Q3 level?** **Yes, if it passes the bar.** The paper would offer:
1. a method for a real, published problem (single-reader training labels against committee-reviewed test labels);
2. the first test of noise-robust segmentation on real, not simulated, fracture annotations;
3. a full baseline comparison on a dataset nobody else has used;
4. external validation on FracAtlas.

This is the level of papers in, for example, *Computers in Biology and Medicine*, *Biomedical Signal Processing and Control*, *Journal of Imaging Informatics in Medicine* or *BMC Medical Imaging*. The quartile of the chosen journal must be checked in the current JCR before submission. **If it does not pass**, it is not a Q2/Q3 method paper, and we will say so.

### 10.2 Second method: boundary- and shape-aware supervision

**The problem it solves.** Even good outlines (Dice .8 or more) lose .082 of Dice through a loose border, and the border distance error (HD95) is about 60 px. The usual Dice and cross-entropy losses do not care how far a wrong pixel lies from the true border.

**Inspiration.**
- *Signed distance maps* (Xue et al., AAAI 2020): a second output predicts, for every pixel, its distance to the border, which teaches the network the region's shape.
- *Boundary loss* (Kervadec et al., Medical Image Analysis 2021) and *Boundary Difference over Union loss* (Sun et al., MICCAI 2023): these losses punish border errors in proportion to how far off they are.
- Our own finding about border slack.

**Framework.**
1. Same ConvNeXt U-Net and classification head.
2. A second small output layer predicts the signed distance to the border.
3. The training loss = the existing loss + distance-map loss + boundary loss.
4. At test time only the mask output is used.

**Implementation.** A distance-map target (shared with the first method), one extra output layer, and two loss terms (about 120 lines with tests). Then one Kaggle session of about 2.4 h.

**Can it achieve the goal?**
- *Beat all baselines on Dice and IoU:* **less likely** (about one in four). Typical gains in the literature are +.005 to +.01, which sits at our pass bar of +.010.
- *FracAtlas:* little expected change.
- *Explainability and standard metrics:* yes; the distance map can be shown as a figure.

**Is it Q2/Q3 level?** **Alone, no; it is more Q3/Q4.** These losses are well known, and a reviewer would call it engineering. It is useful as a cheap second arm. If it helps, it joins the first method as one component, and that makes the first method stronger.

### 10.3 Third method: foundation-model refinement (fallback)

**The problem it solves.** In about a third of the fractured femurs, the outline is in the right place but its extent is wrong (Dice .5 to .8). A model trained on millions of medical images might know where tissue boundaries are better than a network trained on 680 fractures.

**Inspiration.**
- *MedSAM* (Ma et al., Nature Communications 2024): the Segment Anything model retrained on about 1.5 million medical image–mask pairs. Given a box or a rough mask, it draws an outline.
- *SAMRefiner* (Lin et al., ICLR 2025): uses SAM to improve the rough masks of any other model.
- *Ahmed et al.* (Engineering Applications of Artificial Intelligence 2026): used MedSAM to clean fracture labels on FracAtlas. That is a close competitor, but they clean labels offline instead of refining predictions.

**Framework.**
1. ConvNeXt U-Net predicts a rough mask and its box, as now.
2. The MedSAM image encoder (frozen) turns the X-ray into features. These are computed once and stored.
3. The MedSAM mask decoder takes the features plus the box and rough mask, and draws the refined outline.
4. Only the decoder is trained on our training folds. The rough masks it learns from are made by distorting the true outlines on purpose (growing, shrinking, warping), so no fold's answers leak.

**Implementation.** New code: download the MedSAM weights, store the features, train the decoder with the distorted masks, and refine at test time (about 400 lines). Then one Kaggle session of about 3 h, after a short check that MedSAM's weights load on Kaggle.

**Can it achieve the goal?**
- *Beat all baselines on Dice and IoU:* **uncertain** (about one in five). SAM is built to follow sharp object edges, such as the edge of a bone. A fracture region is a loose area around a fracture line, often without a sharp edge, so SAM may snap to the wrong edge.
- *FracAtlas:* possibly helps, because its features come from many hospitals.
- *Explainability and standard metrics:* yes, the before and after masks can be shown side by side.

**Is it Q2/Q3 level?** **Possible if it works**, because foundation models are a popular topic. However, novelty is weaker because Ahmed et al. 2026 already use MedSAM for fractures, and "SAM applied to dataset X" papers are common. It is the riskiest of the three.

### 10.4 Why the first method is recommended

1. **It aims where the Dice is lost.** 80% of the lost Dice is border and extent error, and this method changes exactly how the border is learned. The earlier six approaches changed network capacity, cropping or references, and all tied.
2. **It is the only one with a strong, clear novelty.** The dataset itself creates the problem it solves (single readers for training, a committee for test), and no fracture paper has addressed it.
3. **It serves the FracAtlas requirement directly.** Learning the shared core of a fracture region, instead of one reader's habit, is the reason it should transfer to new annotators and a new hospital.
4. **It is fair and cheap.** It uses the same network as the best baseline, so any gain comes from the idea, not from a bigger model. It costs about 3 h on Kaggle and needs no new model downloads.
5. **It has an honest weakness.** Out of fold, we score against single-reader outlines, which is the hardest place to show the gain. That is why the second method runs beside it at the same time, and why the pass bar was fixed before any run.

**Plan if you agree:** build the first and second methods together, run them in two Kaggle sessions in parallel (about 3 h each), and judge both by the pass rule in section 6. If neither passes, we stop and decide together. We will not reframe the result.

---

## 11. One training change, or a multi-component method? (added 2026-12-03 at the person's request)

**The person's point.** Published methods usually combine several targeted changes to an architecture. A single training change rarely beats strong baselines on its own. No other paper uses this dataset, so we should borrow from other segmentation work that targets our weaknesses.

**Short answer.**
- **Yes:** the earlier recommendation was Method 1 and Method 2 built and run together, to be merged into one method if both help.
- **After this research, the recommendation changes to a stronger, multi-component method.** It keeps the training changes from Methods 1 and 2 and adds two decoder modules aimed at the border. Methods 1 and 2 together without the new modules become this method's own ablation run, so no work is wasted.
- Method 3 (foundation-model refinement) stays the fallback.

### 11.1 What the research says (2023–2026)

| Paper (venue) | What it adds | Reported gain | Lesson for us |
|---|---|---|---|
| Isensee et al., nnU-Net Revisited (MICCAI 2024) | A rigorous re-test of new architectures | Many claimed gains over U-Net vanish under strong baselines and proper validation; well-tuned CNN U-Nets (ResNet or ConvNeXt) remain state of the art | Our ConvNeXt U-Net is exactly such a strong baseline. A new **encoder** is unlikely to win (we saw this with ConvNeXt-S and with higher resolution). Modules must target a specific measured error |
| Bui et al., MEGANet (WACV 2024) | Edge-guided attention at every decoder level: a high-frequency (Laplacian) edge map plus boundary attention, with a prediction at every level | Dice +1.1 to +1.6 on most polyp sets; +7.3 on the hardest (ETIS), where borders are weakest | Fracture regions have weak, low-contrast borders, the same problem |
| Chen et al., FreqFusion (IEEE TPAMI 2024) | Replaces plain upsample-and-add in the decoder: a low-pass filter smooths inside the region, a high-pass filter restores border detail from the skip features, and an offset step fixes inconsistent border features | +2.0 to +2.8 mIoU on ADE20K over SegFormer and SegNeXt | Our errors are about where the region ends. This module was built to fix blurred, inconsistent borders after upsampling |
| He et al., boundary guidance for crack segmentation (2023 preprint) and Deng et al., cascade refinement with active boundary loss (Automation in Construction 2024) | A separate boundary branch with high-frequency enhancement, crossed with the region branch; boundary loss | Removing the boundary branch costs 2.8 Dice | Thin and loose structures benefit from an explicit boundary branch |
| Xue et al., signed distance maps (AAAI 2020); Kervadec et al., boundary loss (Medical Image Analysis 2021); Sun et al., Boundary Difference over Union loss (MICCAI 2023); Liu et al., distance-weighted fracture segmentation (FracSegNet, MICCAI 2023) | Supervise the distance to the border, and weight errors near fracture surfaces | +0.5 to +2 Dice, lower HD95 | Method 2 |
| Hassan et al., uncertainty-driven boundary refinement (UDBRNet, PLoS ONE 2024) | Auxiliary decoders give an uncertainty map, used to refine the border | +0.01 to +0.04 Dice per organ | Supports using border uncertainty explicitly; we take the uncertainty idea through Method 1 instead of extra decoders |
| Liu et al. (CVPR 2022), Yao et al. (ICLR 2023), Islam and Glocker (IPMI 2021), Wang et al. (Medical Image Analysis 2025) | Learning from noisy or inconsistent outlines | +0.3 to +5 Dice (mostly synthetic noise) | Method 1 |

Fracture-specific X-ray segmentation papers found in this search (2024–2025) are mostly attention-added U-Nets or YOLO variants. They are tested against weak baselines and in lower-tier venues, so they offer no module that targets borders better than the ones above.

### 11.2 The new method: a boundary-guided, consensus-aware ConvNeXt U-Net

Each component answers a weakness we **measured** on this dataset. Nothing is added just to be added.

| # | Component | Where | Weakness it targets (our evidence) | Literature support |
|---|---|---|---|---|
| 1 | **ConvNeXt-T encoder, kept** | Encoder | Few images (1,043 femurs). Larger encoders and higher resolution tied | nnU-Net Revisited (MICCAI 2024); our own screening |
| 2 | **Frequency-aware skip fusion** at the three highest-resolution decoder steps | Decoder | Borders blur when the decoder upsamples. Most lost Dice is extent and border (.179 of .223) | FreqFusion (TPAMI 2024) |
| 3 | **Edge-guided attention with a boundary head** at each decoder level, supervised by the outline's edge, plus deep supervision | Decoder | Weak, low-contrast fracture borders; small regions (Garden I-II Dice .624, subtrochanteric .682) | MEGANet (WACV 2024); crack boundary-guidance work (2023–2024) |
| 4 | **Signed-distance head and boundary loss** | Training | Border slack in good outlines (.082 of lost Dice); HD95 about 60 px | Xue (AAAI 2020), Kervadec (Medical Image Analysis 2021), Boundary DoU (MICCAI 2023), FracSegNet (MICCAI 2023) |
| 5 | **Consensus-aware targets:** soft border band, teacher correction inside the band only, cross-scale consistency | Training | Single-reader outlines (twice-annotated image Dice .82; seed spread .079 per femur); committee-reviewed test set; FracAtlas annotators | ADELE (CVPR 2022), Yao (ICLR 2023), spatially varying label smoothing (IPMI 2021), GSD-Net (Medical Image Analysis 2025) |
| 6 | **Classification head, unchanged** | Output | Classification must not get worse | Our mask-task analysis |

**How the pieces work together.**
- The boundary head (component 3) and the distance head (component 4) tell the decoder *where* the border is.
- Frequency-aware fusion (component 2) keeps that border sharp while upsampling.
- Consensus-aware training (component 5) tells the network which part of each drawn border to trust.
- So the architecture sharpens the border, and the training decides which border to sharpen toward. Without component 5, the sharper decoder would copy each reader's personal border more faithfully.

**Explainability comes built in:**
- the fracture mask;
- the predicted boundary map, showing where the network places the fracture edge;
- the border-uncertainty band.

These are checked with the standard pointing-game and deletion tests.

**Novelty claim for the paper.**
1. The first segmentation method for graded hip fracture regions that combines boundary-guided decoding with learning from single-reader outlines.
2. The first evaluation of such a method on real single-reader training labels against committee-reviewed test labels.
3. External validation on FracAtlas, and a full baseline comparison on a dataset no one else has published on.

The individual modules are published. The combination, its fit to measured weaknesses, and its evaluation setting are new. This is the usual novelty level of Q2/Q3 method papers.

### 11.3 Implementation, step by step

1. **Code (here, with CPU tests).**
   - The border-distance and soft-target functions.
   - The frequency-aware fusion block (port of the published code, MIT-style license to be checked).
   - The edge-guided attention block and boundary head.
   - The signed-distance head and boundary losses.
   - The teacher, correction rule and consistency loss.
   - All as options of the existing ConvNeXt U-Net training script. About 600 lines.
2. **Main run (one Kaggle session, about 4 h):** the full method, 5 folds and the test set.
3. **Parallel run (second session, about 3 h):** training components only (Methods 1 and 2 together). This is both the "training only" ablation and a second chance if the modules do not add.
4. **Judgement** by the pass rule in section 6, against all ten baselines.
5. **If it passes:**
   - The remaining ablations: architecture modules only; without frequency-aware fusion; without edge attention. About 3 to 4 h each.
   - A second seed.
   - FracAtlas.
   - The explainability figures.

### 11.4 Comparison: which option has the better chance?

The chances are our estimates, not measurements. They are based on literature gains, which are usually measured against weaker baselines, and on the fact that six earlier approaches tied.

| | Option A: Methods 1 + 2 combined (training only) | **Option B: boundary-guided, consensus-aware ConvNeXt U-Net (recommended)** | Option C: foundation-model refinement |
|---|---|---|---|
| Targets border errors (80% of lost Dice) | From the training side only | **From both the architecture and the training side** | From a separate refiner |
| Targets the single-reader / committee label difference | Yes | **Yes** | No |
| Expected out-of-fold Dice gain | +.005 to +.015 | **+.01 to +.025** | 0 to +.02 |
| Chance of beating all baselines on Dice and IoU (+.010, p < .05) | About 1 in 3 | **About 1 in 2** | About 1 in 5 |
| FracAtlas | Good | **Good** (same training idea) | Uncertain |
| Explainability | Mask and uncertainty band | **Mask, boundary map and uncertainty band** | Masks before and after |
| Q2/Q3 level if it passes | Q3, Q2 possible | **Q2/Q3: a clear architecture-plus-training contribution with ablations** | Q3, weaker novelty (close competitor) |
| Kaggle cost to the first decision | About 3 h | **About 4 h** (plus 3 h for Option A in parallel) | About 3 h plus new model setup |

**Why Option B has better chances, and why not much better.**
- *Better:* it attacks the same 80% of the loss from two sides. Its modules each reported +1 to +3 Dice on weak-border problems, and the gains are partly additive because they act on different things (feature fusion, attention, targets).
- *Not much better:*
  - nnU-Net Revisited shows that module gains often shrink against a strong CNN U-Net, and ours is strong.
  - SLG-Net also had several modules and tied, although its modules aimed at classification, not the border.
  - So about 1 in 2 is honest, not a promise.

**Why not something entirely new?**
- The research did not find a better-supported direction for our measured errors.
- A new encoder or a transformer is what nnU-Net Revisited warns against, and what tied in our own screening.
- Option B is the strongest version of the current direction, built from parts that each have literature support, and every part is tested in its ablation.

**Recommendation:**
1. Build **Option B** as the proposed method.
2. Run it together with Option A (its training-only ablation) in two parallel Kaggle sessions.
3. Judge both by the fixed pass rule.

If neither passes, we stop and decide together, and we do not reframe the result.

**Additional sources for this section:**
- Isensee F, et al. nnU-Net Revisited: a call for rigorous validation in 3D medical image segmentation. *MICCAI* 2024. https://arxiv.org/abs/2404.09556
- Bui N-T, et al. MEGANet: multi-scale edge-guided attention network for weak boundary polyp segmentation. *WACV* 2024. https://openaccess.thecvf.com/content/WACV2024/html/Bui_MEGANet_Multi-Scale_Edge-Guided_Attention_Network_for_Weak_Boundary_Polyp_Segmentation_WACV_2024_paper.html (code: https://github.com/UARK-AICV/MEGANet)
- Chen L, et al. Frequency-aware feature fusion for dense image prediction (FreqFusion). *IEEE TPAMI* 2024. https://arxiv.org/abs/2408.12879 (code: https://github.com/Linwei-Chen/FreqFusion)
- He Z, et al. Infrastructure crack segmentation: boundary guidance method and benchmark dataset. arXiv 2023. https://arxiv.org/abs/2306.09196
- Deng L, et al. Cascade refinement extraction network with active boundary loss for segmentation of concrete cracks from high-resolution images. *Automation in Construction* 2024;162:105410.
- Hassan R, et al. UDBRNet: a novel uncertainty driven boundary refined network for organ at risk segmentation. *PLoS ONE* 2024;19(6):e0304771. https://pmc.ncbi.nlm.nih.gov/articles/PMC11182520/
- Liu Y, et al. Pelvic fracture segmentation using a multi-scale distance-weighted neural network (FracSegNet). *MICCAI* 2023. https://github.com/YzzLiu/FracSegNet

---

## 12. The complete guide, step by step (added 2026-12-03; this section replaces the earlier options as the plan)

**The goal this plan serves:** a new, literature-verified method on the HUSJA-UA dataset that **beats all ten of our trained baselines on Dice and IoU** (and does not lose on classification), **generalises to FracAtlas**, is **explainable**, uses **standard metrics only**, and is publishable in an **SCI JCR Q2 or Q3** journal.

### 12.1 The decision

1. **Yes, build the new method.** It is called the **Boundary-Guided Consensus Network**. It is the option with the best chance of beating all baselines (about 1 in 2, our estimate) and the strongest novelty.
2. **Yes, also run Methods 1 and 2 alone (the training changes only) at the same time.** It is not a separate idea. It is part of the same experiment, for three reasons:
   - every reviewer will ask whether the gain comes from the new architecture or the new training, and this run answers it;
   - if the decoder modules do not add anything, this run is a second chance to pass;
   - it costs about 3 h and runs in parallel, so it adds no waiting time.
3. **Method 3 (Segment Anything refiner) is set aside** as a fallback only.

### 12.2 Is it really new? What is borrowed and what is new

| Borrowed (published, cited) | New in our method |
|---|---|
| ConvNeXt U-Net (our strongest baseline) | **Consensus-guided boundary supervision:** the boundary head and the distance head learn the border *after* the consensus correction, not the raw single-reader border. Border pixels the teacher trusts get full weight in the edge attention; uncertain ones get less. This coupling is the core technical novelty |
| Frequency-aware feature fusion (FreqFusion, IEEE TPAMI 2024) | The first segmentation method for **graded hip-fracture regions** that sharpens borders and learns from inconsistent single-reader outlines at the same time |
| Edge-guided attention with a boundary head (ET-Net, MICCAI 2019; MEGANet, WACV 2024) | The first evaluation of a noise-robust segmentation method on **real** single-reader training labels against **committee-reviewed** test labels (HUSJA-UA gives this setting; most papers simulate noise) |
| Signed distance and boundary losses (AAAI 2020; Medical Image Analysis 2021; MICCAI 2023) | External validation on FracAtlas, and the first full benchmark of ten models on HUSJA-UA (nobody else has published on it, checked 2026-11-26) |
| Learning from noisy outlines (CVPR 2022; ICLR 2023; IPMI 2021; Medical Image Analysis 2025) | |

**Novelty check against the literature (2026-12-03).**
- *Edge-guidance networks* (ET-Net 2019, MEGANet 2024, Phi-SegNet 2026 preprint) have a boundary branch but **assume the labels are correct**.
- *Noisy-label methods* (ADELE 2022, spatial correction 2023, Huang et al. Medical Image Analysis 2023 pseudo-label correction, GSD-Net 2025) correct labels but have **no boundary branch**, and their noise is simulated or comes from a model, not from real readers.
- We found **no paper that couples the two, and none on fracture regions**.
- Two possibly related papers could not be opened: INA-Net (Expert Systems with Applications 2024) and "Learning a single network for robust medical image segmentation with noisy labels" (2024). They must be read before the manuscript is written.
- Each module alone is published. The coupling, its design around measured weaknesses, and the evaluation setting are new. This is the usual novelty level of Q2/Q3 method papers.

### 12.3 The components: what each does, its inspiration, and the weakness it targets

| # | Component | What it does, simply | Inspiration | Weakness in our data it targets (measured) |
|---|---|---|---|---|
| 1 | ConvNeXt-T encoder (kept) | Reads the X-ray and makes features at four scales | Our strongest baseline; nnU-Net Revisited (MICCAI 2024): strong CNN U-Nets are hard to beat | Only 1,043 femurs; a larger encoder and higher resolution tied |
| 2 | Frequency-aware skip fusion | When the decoder enlarges features, it smooths inside the region and restores sharp detail at the border | FreqFusion (IEEE TPAMI 2024) | Most lost Dice is border and extent (.179 of .223); blurred borders after upsampling |
| 3 | Edge-guided attention with boundary heads (every decoder level) | Each level predicts the fracture border and uses it to focus on border pixels; each level is also supervised (deep supervision) | ET-Net (MICCAI 2019), MEGANet (WACV 2024), crack boundary guidance (2023–2024) | Weak, low-contrast fracture borders; small regions (Garden I-II Dice .624, subtrochanteric .682) |
| 4 | Signed-distance head and boundary loss | Learns how far each pixel is from the border, and punishes border errors by distance | Xue (AAAI 2020), Kervadec (Medical Image Analysis 2021), Boundary DoU (MICCAI 2023), FracSegNet (MICCAI 2023) | Loose borders of good outlines (.082 of lost Dice); HD95 about 60 px |
| 5 | Consensus module (training only) | Softens labels near the drawn border; a slow "teacher" copy corrects border pixels it confidently disagrees with; masks must agree at two image sizes | ADELE (CVPR 2022), spatial correction (ICLR 2023), spatially varying label smoothing (IPMI 2021), GSD-Net (Medical Image Analysis 2025) | Single-reader outlines (twice-annotated image agrees only to Dice .82); retraining changes a femur's Dice by .079; committee-reviewed test set; different annotators in FracAtlas |
| 6 | Consensus-guided boundary supervision (the coupling) | Components 3 and 4 learn the corrected border from component 5, weighted by how much the teacher trusts each border pixel | New | Without it, sharper borders would copy each reader's personal border more faithfully |
| 7 | Classification head (unchanged) | Gives the 6-class diagnosis (no fracture, 5 fracture types) | Our mask-task analysis | Classification must not get worse than any baseline |

### 12.4 The framework: how data flows

**Training:**
1. **Input:** the femur crop, grey-scale, 768 × 512, with the same preprocessing and augmentation as every baseline.
2. **Encoder** (component 1): features at 1/4, 1/8, 1/16 and 1/32 of the image size.
3. **Decoder**, three steps up. At each step:
   - frequency-aware fusion (component 2) joins the enlarged deep features with the skip features;
   - edge-guided attention (component 3) predicts this level's border and strengthens border features.
4. **Outputs:**
   - the fracture mask;
   - the border maps (one per level);
   - the signed-distance map;
   - the 6-class diagnosis.
5. **Targets** come from the consensus module (component 5): a soft border band, then, after the early-learning point, teacher corrections inside the band. The border and distance targets are made from these corrected targets, weighted by teacher trust (component 6).
6. **Losses:**
   - Dice + cross-entropy on the mask;
   - border loss at each level;
   - distance and boundary loss;
   - cross-scale consistency;
   - classification cross-entropy (unchanged).
7. The **teacher** is updated as a running average of the network after each step.

**Testing:**
1. One pass of the teacher network.
2. It gives the mask, the class, the border map and the border-uncertainty band.
3. The same speed class as ConvNeXt U-Net. There is no ensembling trick and no test-time tuning.

### 12.5 Implementation steps

| Step | Who | What | Time |
|---|---|---|---|
| 1 | Me | Code the components in `src/femurseg/`: consensus targets, frequency-aware fusion, edge-guided attention and boundary heads, distance head, losses, teacher. All are options of the existing training script, with settings at the published defaults (no tuning on our test set) | About 1 day |
| 2 | Me | CPU tests here: shapes, target building on real training masks, losses, a 2-step training smoke test; then a pull request with the two run entries in `kaggle/runs.json` | Same day |
| 3 | You | Merge the pull request; start two Kaggle sessions with Save Version: the full method, and training changes only | About 4 h of background running |
| 4 | Me | File both runs and judge them by the pass rule (section 6) | A few hours |

### 12.6 Experiment plan

**Stage A, decision runs (5 folds and the test set each, in parallel):**
- *Run 1:* the full Boundary-Guided Consensus Network.
- *Run 2:* training changes only (Methods 1 and 2).
- *Pass rule* (fixed before the runs):
  - out-of-fold Dice at least +.010 over ConvNeXt U-Net, with p < .05 against both of its filed runs;
  - IoU moves the same way;
  - significantly above all seven mask baselines (Holm-corrected);
  - macro-F1 at least .815;
  - test-ensemble Dice at least .744.
- **If neither passes, we stop and decide together. We do not reframe the result.**

**Stage B, only if Stage A passes (ablations and robustness, about 5 runs, 2–3 days of Kaggle in two parallel sessions):**
1. Architecture only (components 2–4 without the consensus module).
2. Full method without frequency-aware fusion.
3. Full method without edge-guided attention.
4. Full method without the coupling (border heads learn the raw drawn border).
5. A second seed of the full method.

**Stage C, comparison with all ten baselines** (out of fold and test, with scripts we already have):
- *Segmentation:* Dice, IoU and HD95, overall and per class.
- *Classification:* accuracy, precision, recall, F1 (per class and macro), specificity, AUC, confusion matrix.
- *Statistics:* 95% bootstrap intervals over x-rays; paired bootstrap and Wilcoxon for Dice and IoU; McNemar for accuracy; DeLong for AUC; Holm correction across baselines.
- The article's own published numbers are quoted for reference.

**Stage D, FracAtlas external test** (the 148 hips already built, the existing script; the ten baselines are already scored):
- fracture AUC, sensitivity and specificity;
- Dice and IoU on the 23 fractured hips;
- the same table for all ten baselines.

**Stage E, explainability and figures:**
1. Framework diagram.
2. Example grid per fracture class: X-ray, reference outline, YOLOv8s-seg (the article's model), SegFormer-B2, ConvNeXt U-Net, and our method.
3. Border map and border-uncertainty band overlays.
4. Edge-attention maps at each decoder level.
5. Pointing game and deletion curves (standard explainability tests).
6. Per-class Dice box plots against all baselines.
7. Predicted against reference region area on the training folds and on the committee-reviewed test set.
8. FracAtlas examples.
9. Confusion matrices.
10. Ablation bar chart.

**Stage F, manuscript.** Introduction (the base article and its future work), method, experiments, results, discussion (including the honest limits), and submission to a Q2/Q3 journal whose quartile is checked in the current JCR.

---

## 13. As built, and the pass rule (fixed 2026-12-03, before any run)

The person approved the plan of section 12 on 2026-12-03 ("Proceed"). This section records the method as coded and the pass rule. Both were fixed before either decision run started, and nothing here will be changed after seeing a result.

### 13.1 The code

| File | What it holds |
|---|---|
| `src/femurseg/bgcnet.py` | The network, the consensus targets, the mean teacher and the losses |
| `src/femurseg/nets.py` | The new network name `bgc:<encoder>:<variant>` |
| `scripts/train_net.py` | The training step with the teacher and its correction; the teacher is saved and tested |
| `tests/test_bgcnet.py` | 7 unit tests |
| `tests/smoke_train_bgcnet.py` | An end-to-end CPU training run |

**What the tests check.** At the start of training, every added part is switched off: its gates start at zero and its offsets are zero. So the new network starts out computing exactly what the ConvNeXt U-Net computes (tested to 0.0 difference). Any change therefore comes from training, not from a different starting point.

The tests also check:
- that the distance function is within 2 px of the exact Euclidean distance;
- that the teacher's correction changes only pixels inside the border band;
- that the coupling makes the border targets follow the corrected mask;
- the teacher's running average;
- that the full training script runs end to end, and that the saved teacher loads back as the FracAtlas script will load it.

All 111 older tests still pass.

**Variants.** The network name ends in one of six variants, fixed now so that the later ablations need no new code:
- `full`, the proposed method;
- `train`, the training changes only;
- `arch`, the architecture only;
- `nofreq`, `noedge` and `nocouple`, the full method without one part each.

### 13.2 Settings (published defaults or chosen now; nothing tuned on our data)

| Setting | Value | Source or reason |
|---|---|---|
| Soft border band | ±12 px at 768 × 512, softness 4 px | Spatially varying label smoothing (IPMI 2021); about 0.8 mm at full resolution, the scale of the border disagreement |
| Teacher | Running average, decay 0.995 per optimizer step | Mean teacher uses 0.99–0.999. With about 3,100 steps in 60 epochs, 0.995 keeps the teacher about 4 epochs behind; 0.999 (named in section 12) would lag about 20 epochs, a third of training |
| Correction starts | After 40% of training (epoch 24 of 60) | The early-learning point of ADELE (CVPR 2022), fixed in advance instead of fitted per run |
| Correction threshold | Teacher probability above 0.8 or below 0.2, inside the band only | ADELE and spatial label correction (ICLR 2023) |
| Cross-scale consistency | Scale 0.75, mean squared difference, from the start of correction | ADELE |
| Distance target | Clipped at ±32 px, scaled to ±1, L1 loss | Signed distance maps (AAAI 2020) |
| Border targets | Pixels within 2 px of the (corrected) border; class-balanced cross-entropy plus Dice | ET-Net (MICCAI 2019), MEGANet (WACV 2024) |
| Boundary DoU loss | The authors' reference formula | Sun et al. (MICCAI 2023) |
| Loss weights | Mask 1, classification 1, level masks 0.5, borders 0.5, distance 1, Boundary DoU 0.5, consistency 1 | Usual values in these papers; not tuned |
| Frequency-aware fusion | Our compact re-implementation of FreqFusion's three parts (low-pass kernel, offset, high-pass kernel) with 3 × 3 kernels | Chen et al. (IEEE TPAMI 2024). The original needs special operators that do not install on Kaggle; we state this as a simplification in the paper |
| Everything else | As the ConvNeXt U-Net: input 768 × 512, 60 epochs, batch 16, AdamW 2e-4, seed 2026, the same 5 folds, the same threshold rule | So that only the method differs |

### 13.3 The two decision runs (Stage A)

| Run | Variant | Estimated time on Kaggle T4 x2 |
|---|---|---|
| `N2_bgc_full` | The Boundary-Guided Consensus Network, with the region-deletion test | About 5.5 h |
| `N2_bgc_train` | The training changes only (Methods 1 and 2) | About 4.7 h |

The times in section 12 (about 3 to 4 h) were too low. They left out the teacher's pass and the 0.75-scale pass, which run from 40% of training on. Both runs stay well under Kaggle's 12-hour limit and run at the same time in two sessions.

### 13.4 The pass rule

A run **passes** only if **all** of these hold:
1. **Out-of-fold Dice gain.** Out-of-fold Dice on the 680 fractured femurs (missed = 0) is at least **.010 higher** than each of the two filed ConvNeXt U-Net runs (`S10_m0_convnext_unet`, .777; `A1_m0_deletion`, .778). The paired bootstrap over x-rays must give **p < .05 against both**.
2. **IoU agrees.** Out-of-fold IoU is higher than both ConvNeXt U-Net runs.
3. **Beats every mask baseline.** Out-of-fold Dice is significantly higher than each of the seven mask-producing baselines (paired bootstrap, Holm correction across the seven).
4. **Classification holds.** Out-of-fold macro-F1 is at least .815, and accuracy is not significantly lower than any of the ten baselines (McNemar, Holm).
5. **Test set holds.** Test-ensemble Dice is at least .744 (the ConvNeXt U-Net's).

**What happens next:**
- If both runs pass, the full method is the proposed method, provided it is not worse than the training-only run. If it is worse, the training-only run becomes the method and the architecture is reported as not helping.
- If only one passes, that one is the method.
- **If neither passes, we stop and decide together. We do not reframe the result.**

FracAtlas, the ablations of Stage B and the figures start only after a pass.

---

## 14. Results of the two decision runs, judged by the pass rule (2026-12-03)

**Short answer: neither run passes.** The full Boundary-Guided Consensus Network has the highest out-of-fold Dice of all our runs (.781), but it is only .003 to .005 above the two ConvNeXt U-Net runs, a half to a third of the +.010 we required. On the test set it is lower than the ConvNeXt U-Net (.728 against .744). The run with the training changes only ties the ConvNeXt U-Net everywhere. As fixed in section 13.4, we stop here and decide together. We do not reframe the result.

### 14.1 What ran

| Run | What it trained | Folds | Runtime on Kaggle T4 x2 | Register line |
|---|---|---|---|---|
| `N2_bgc_full` | The full method: frequency-aware skip fusion, edge-guided attention, boundary and distance heads, consensus-aware training, with the region-deletion test | All 5 and the test set | 485 min (estimate was 330) | 48 |
| `N2_bgc_train` | The training changes only (Methods 1 and 2): consensus-aware targets, signed-distance and boundary supervision, on the plain ConvNeXt U-Net | All 5 and the test set | 285 min (estimate was 280) | 49 |

Both runs used the merged code (commit `20b8355`), exited cleanly, and wrote every expected file. The scores come from `results/analysis/N2_bgc_vs_mask_baselines/`, `results/analysis/N2_bgc_vs_classifiers/` and `results/analysis/standard_metrics_all_runs/`.

### 14.2 The main numbers

Dice and IoU are on fractured femurs, and a missed fracture counts 0. *Out of fold* = 1,043 femurs (680 fractured). *Test* = 210 femurs (145 fractured), ensemble of the 5 fold models.

| Model | Out-of-fold Dice | Out-of-fold IoU | Dice, detected fractures only | Fractures missed | Out-of-fold macro-F1 | Test Dice | Test IoU | Test macro-F1 |
|---|---|---|---|---|---|---|---|---|
| ConvNeXt U-Net | .777 | .658 | .799 | 19 of 680 | .825 | **.744** | .611 | .779 |
| ConvNeXt U-Net, second run | .778 | .660 | .802 | 20 of 680 | .825 | .738 | .605 | .783 |
| **Boundary-Guided Consensus Network** | **.781** | **.664** | .795 | **12 of 680** | **.833** | .728 | .599 | .768 |
| Training changes only | .776 | .659 | .795 | 16 of 680 | .821 | **.746** | **.614** | **.787** |

### 14.3 The pass rule, test by test

| Test (section 13.4) | Full method | Training changes only |
|---|---|---|
| 1. Out-of-fold Dice at least .010 above both ConvNeXt U-Net runs, p < .05 against both | **Fails.** +.005 and +.003. Paired bootstrap over x-rays: p = .061 and .364 (Wilcoxon: p = .044 and .045) | **Fails.** −.000 and −.002 (p = .97 and .71) |
| 2. IoU higher than both | Passes. +.006 and +.004 (not significant against the second run, p = .19) | **Fails.** +.001 and −.001 |
| 3. Dice significantly above all seven mask baselines (Holm) | Passes, narrowly. Holm-adjusted p ≤ .044 for all seven; the margin over the ConvNeXt U-Net is the narrow one | **Fails** against the ConvNeXt U-Net (p = .96). Passes against the other six |
| 4. Macro-F1 at least .815, and accuracy not significantly lower than any of the ten baselines | Passes. .833; accuracy is equal to or higher than every baseline | Passes. .821; no baseline is significantly better |
| 5. Test-ensemble Dice at least .744 | **Fails.** .728, and significantly lower than the ConvNeXt U-Net (−.015, p = .018) | Passes. .746 (+.002 over the ConvNeXt U-Net, p = .21) |
| **Verdict** | **Does not pass** (tests 1 and 5) | **Does not pass** (tests 1, 2 and 3) |

### 14.4 Why, step by step

**Step 1: the consensus correction worked mechanically.** From epoch 25, the teacher overruled 5–11% of the pixels in the ±12 px border band. By the last epoch this fell to about 1–2% in every fold, because the student had learned the corrected borders (`train_curve.csv`, column `corrected_share`, all 10 folds). So the component did what it was designed to do. It did not change Dice.

**Step 2: the small out-of-fold gain of the full method is not a better outline.** On the fractures that both models detect, the full method's Dice is .795, against .799 and .802 for the two ConvNeXt U-Net runs. Its gain over them comes from missing fewer fractures (12 instead of 19–20 out of 680). Each missed fracture counts as Dice 0, so 7 fewer misses add about .008 to the mean. Slightly worse outlines on the detected fractures take about .004 back. The boundary distance did not improve either: the median HD95 is 60 px against 60–61 px.

**Step 3: the extra architecture hurts on the test set, and only on neck fractures.** Against the training-changes-only run, the full method loses .017 test Dice (p = .001). By class, the loss is in Garden I-II (.555 against .599 for the ConvNeXt U-Net) and Garden III-IV (.680 against .704). On the other three classes it is equal. These are the classes whose test outlines are drawn 35–40% smaller than the training outlines, the annotation shift found in the baseline analysis. Every model draws test neck regions about 1.7 times the reference area. Our reading is that the extra architecture follows the training readers' style more closely, and that this style does not carry over to the committee-reviewed test outlines. The neck classes have only 16 and 41 test femurs, so this is a likely explanation, not a proven one.

**Step 4: this is the seventh approach that ties the ConvNeXt U-Net on outline quality.** The seven are: a larger encoder, a higher resolution, the segment-and-zoom network, SLG-Net and its ablations, RefFrac and its variants, and now the two runs of this method. All land between .770 and .784 out-of-fold Dice. The last two were built specifically to correct uncertain borders. The evidence now points to a ceiling set by the outlines themselves (one reader per training image, with the test set drawn differently), not by the network or the loss.

### 14.5 What this means for the paper goal

- **Outperform our own baselines on Dice/IoU:** not achieved. The full method is ahead out of fold by an amount below what we set as meaningful, and behind on the test set.
- **Classification:** held. The full method has the best out-of-fold macro-F1 (.833) and the fewest missed fractures, but these gains are not significant either (macro-F1 p = .59).
- **What we must not do:** pick the test set or the out-of-fold numbers after the fact, or tune settings on the test set. The pass rule was fixed in advance, and it says stop.

As agreed in section 13.4, FracAtlas, the Stage B ablations and the figures do not start. The next step is the person's decision.
