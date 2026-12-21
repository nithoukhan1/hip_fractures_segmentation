# 45. A new Q1 method idea: learning fractures from datasets that annotate them differently

Step 73 · 2026-12-21 · answers the person's question of 21 December: "What if we totally change the research idea? We need an SCI JCR Q1 level, method-based idea that meets all Q1 requirements."

---

## 1. The short answer

Yes, change the idea, but keep everything we built.

The recommended new paper is a **method for learning one fracture model from several public X-ray fracture datasets that annotate fractures in different ways**. The hip dataset becomes one of three or four sources instead of the only one.

- **Working name:** Protocol-Aware Fracture Network. The name still needs a clash check before writing.
- **Core idea:** separate *what the image shows* (where the fracture evidence is) from *how each dataset draws it*.
  - Some datasets draw a big region, some a tight line, some only a box, some only a yes/no label.
  - A small "annotation renderer" for each dataset turns the shared evidence map into that dataset's drawing style.
- **Why this can reach Q1:**
  - The problem is real and documented. Our own measurements show models trained on the hip data draw outlines 2.2 to 3.3 times the FracAtlas ones, and the hip test outlines are 35 to 40% smaller than the training ones.
  - Nobody has solved it for fracture X-rays (section 3).
  - It is method-based and uses three or more public datasets.
  - It has room to win. FracAtlas fracture segmentation is still weak: the best Q1 paper on it reports a mask mAP50 of only 0.63.
- **Honest odds:**
  - About 1 in 2 that a one-week pilot passes.
  - If it passes, about 1 in 2 that the full paper is accepted in a Q1 journal.
  - Overall, about 1 in 4 from today.
  - Staying with a hip-only method has close to no chance of a Q1 method paper (section 2.2).
- **Before any big compute:** a small pilot of about 11 GPU-hours with a pass rule fixed now (section 6). If the pilot fails, we stop this idea and move to the second option.

---

## 2. What a Q1 method paper needs, and why the hip-only route cannot reach it

### 2.1 The Q1 checklist

Q1 journals that publish medical-imaging methods all expect the same ten things. The journals are Computers in Biology and Medicine, Engineering Applications of Artificial Intelligence, Biomedical Signal Processing and Control, Computerized Medical Imaging and Graphics, IEEE Journal of Biomedical and Health Informatics, Expert Systems with Applications and, as a stretch, Medical Image Analysis.

| # | What reviewers expect | Do we have it today? |
|---|---|---|
| 1 | A clinically motivated problem, with evidence that it matters | Partly: hip classification is well motivated, but our method gives no gain on it |
| 2 | A method built on a **new principle**, not a stack of known modules | No: MaskGeo-Net's region pooling is new, but ties the backbone |
| 3 | **Three or more datasets**, public, with at least one cross-dataset or external test | No: one dataset plus 148 FracAtlas hips (23 fractured) |
| 4 | Recent baselines re-trained under one protocol, plus published numbers | Yes (62 five-fold runs) |
| 5 | **Significant** gains with confidence intervals and several seeds | No: every new method so far tied the ConvNeXt U-Net |
| 6 | An ablation of every component | Yes (infrastructure exists) |
| 7 | Explainability with quantitative tests | Yes (deletion test, pointing game, oracle) |
| 8 | Efficiency: parameters, FLOPs, inference time | Easy to add |
| 9 | Code and splits released | Yes (public repository) |
| 10 | Honest limitations, reporting checklist (CLAIM 2024) | Yes |

Items 2, 3 and 5 are the gap. A new idea must fix all three together.

### 2.2 Why staying hip-only cannot fix item 5

Over 72 steps we tested about twenty method families on the hip dataset. All of them tied or lost against the ConvNeXt U-Net: architectures, encoders, losses, pretraining, language guidance, foundation models and ensembles. The reason is now measured, not guessed:

1. **The labels set the ceiling.**
   - 62 femurs are wrong in at least 90% of 38 strong runs.
   - The majority vote of 38 runs reaches only macro-F1 .844.
   - Fine-grained grade labels are bounded by expert disagreement. A 2026 study in *Injury* reports kappa .81 for only 3 classes.
2. **The Dice score is set by outline style, not by the network.**
   - Of the out-of-fold Dice spread, 78.5% comes from the femur itself and 0.3% from the choice of network.
3. **The training labels are memorised by epoch 20.**
   - The class loss drops to near zero for every model.

Any new hip-only model meets the same wall. That is why the new idea moves the claim to where there is room: several datasets, different annotation styles, and cross-dataset use.

---

## 3. What the 2024-2026 literature shows

**Clinical Q1 hip papers need hospitals and readers.**
- Recent Q1 hip-fracture AI papers are multicentre studies with reader studies:
  - [Lin 2026](https://doi.org/10.1148/radiol.253931) (not read in full) in *Radiology*
  - [Xu 2026](https://doi.org/10.1016/j.jare.2026.04.013) (not read in full) in *Journal of Advanced Research*
  - [Huo 2026](https://doi.org/10.1097/JS9.0000000000005138) (not read in full) in *International Journal of Surgery*
- We have no hospital data and no clinician, so this route is closed. Our route is the technical Q1 journals listed in section 2.1.

**A single-dataset fracture segmentation method can reach a Q1 engineering journal.**
- [Ahmed 2026](https://doi.org/10.1016/j.engappai.2026.115849) (not read in full) published FracAtlas fracture instance segmentation in *Engineering Applications of Artificial Intelligence*.
- Their method uses foundation-model-guided label refinement. It gave only a "modest improvement" and a final mask mAP50 of 0.63.
- Two lessons: the bar on FracAtlas is low, so there is headroom; and their own text says the annotations are noisy.

**The field names our problem as its open gap.**
- A 2026 critical review of radiographic fracture AI, [Sheikh 2026](https://doi.org/10.4103/jmp.jmp_67_26), finds that:
  - most public datasets cover one body region;
  - annotations are heterogeneous, mostly presence or location only, with pixel masks rare;
  - external validation and calibration are rare;
  - only 1 of 53 studies tested explainability.
- An independent audit of FracAtlas masks, [Zallipalli 2026](https://doi.org/10.4103/jmp.jmp_146_26) (not read in full), graded mask quality as inconsistent across the dataset. Its rater agreement was weighted kappa .76.

**Learning from mixed annotation types exists, but only within one annotation style family.**
- [Chai 2024](https://doi.org/10.1109/tmi.2024.3353248) in *IEEE TMI* trains a rib-fracture detector on boxes, masks, dots and unlabelled images together.
  - It gained +3.8 to +5.0 mAP over box-only training.
  - The authors note that box sizes differ between their datasets and explain the mAP gap by it. They do not model it.
- So the idea of mixing annotation types is accepted in Q1. The style difference is the part nobody has handled for fractures.

**Annotation style across datasets has been modelled once, for brain MRI only.**
- [Nichyporuk 2022](https://doi.org/10.59275/j.melba.2022-2d93) gave each MS-lesion trial its own normalisation parameters.
  - Naive pooling of trials did worse than single-trial models.
  - Style-conditioned pooling matched or beat them (Dice .787 against .766 on one trial).
  - Fitting 10 samples of a new style worked (.834).
- It handles masks only, one modality, proprietary data, and does not separate evidence from drawing style.
- Related work on annotators (not datasets) models each rater's errors:
  - [Tanno 2019](https://doi.org/10.1109/cvpr.2019.01150) (not read in full)
  - [Zhang 2020](https://arxiv.org/abs/2007.15963) (not read in full)
  - A 2025 preprint, ProSona, conditions segmentation on a written style prompt for multi-expert data.

**The public data are enough for a multi-source study.**
- GRAZPEDWRI-DX, [Nagy 2022](https://doi.org/10.1038/s41597-022-01328-z):
  - 20,327 paediatric wrist X-rays of 6,091 patients, with fracture boxes and AO classification codes on 14,158 images
  - CC BY 4.0. We already downloaded it inside a Kaggle run in Step 46.
- FracAtlas, [Abedeen 2023](https://doi.org/10.1038/s41597-023-02432-4) (not read in full):
  - 4,083 adult X-rays, 717 fractured, with polygons. CC BY 4.0. It is already on the person's PC.
- PlaTiF, [Kazemi 2026](https://doi.org/10.1038/s41597-026-06560-5) (not read in full):
  - Tibial plateau radiographs of 186 patients with Schatzker classes and bone masks.
- A Zenodo "Bone Frac" set of 3,715 upper-limb images with polygons (CC BY 4.0) has no paper and an unknown source. It is usable only after a duplicate check against FracAtlas.

**Foundation models do not close the gap.**
- Our own runs put RAD-DINO, DINOv3 and MedSigLIP below the ConvNeXt U-Net.
- Saliency methods are not trustworthy on musculoskeletal X-rays:
  - [Venkatesh 2024](https://doi.org/10.1007/s10278-024-01136-4) (not read in full)
  - [Arun 2021](https://doi.org/10.1148/ryai.2021200267) (not read in full)
- That supports explanations that come from the model's own evidence map, not post-hoc heat maps.

---

## 4. Candidate ideas, ranked

| Rank | Idea | New principle | Room to beat baselines | Datasets | GPU-hours | Odds of a Q1 paper |
|---|---|---|---|---|---|---|
| **1 (recommended)** | **Protocol-Aware Fracture Network:** one model learns from datasets with different annotation styles and types, through per-dataset annotation renderers; a new dataset's style is fitted from 5 to 20 images | Separate fracture evidence from annotation protocol | Yes: FracAtlas segmentation is weak (mAP50 .63); cross-dataset and few-shot use has large room | HUSJA-UA, FracAtlas, GRAZPEDWRI-DX (+ optional Bone Frac, PlaTiF) | Pilot about 11; full study about 70-90 | About 1 in 4 overall (1 in 2 for the pilot, then 1 in 2) |
| 2 | **Treatment-aware risk-controlled fracture classification:** prediction sets that guarantee a chosen rate of treatment-changing errors (for example stable against unstable), recalibrated for a new hospital | Conformal risk control over a fracture taxonomy | Moderate: compared with other set methods (set size at equal guarantee), not with the backbone | HUSJA-UA (Garden, Evans), GRAZPEDWRI-DX (AO codes), PlaTiF (Schatzker) | About 15-25 | About 1 in 5; novelty still to check (hierarchical conformal methods exist) |
| 3 | **Thin fracture-line segmentation** with centre-line and topology losses | Topology prior for thin structures | Small: centre-line losses exist and Ahmed 2026 already measures centre-line coverage | FracAtlas, GRAZPEDWRI-DX | About 30 | About 1 in 8 |
| 4 | Another hip-only method | none left untested | None measured (section 2.2) | HUSJA-UA | any | Close to 0 for Q1 |

Idea 1 is the only one that fixes items 2, 3 and 5 of the checklist together. It also turns our biggest problem, annotation style, into the paper's contribution.

---

## 5. The recommended idea in detail

### 5.1 The problem, in one paragraph

Public fracture X-ray datasets are small and each covers one body region, so a fracture model should learn from several of them. But each dataset follows its own annotation protocol:

- **Type:** polygons (HUSJA-UA, FracAtlas), boxes (GRAZPEDWRI-DX) or image labels only (negatives everywhere).
- **Extent:** HUSJA-UA outlines the whole fractured region. FracAtlas draws tight polygons along the fracture. Even within HUSJA-UA, the committee-reviewed test outlines are 35 to 40% smaller for neck fractures.
- **Taxonomy:** Garden and Evans grades, AO wrist codes, or fracture yes/no.

Pooling the datasets into one target mixes incompatible drawings: the model learns an average outline that fits no dataset. Training one model per dataset wastes the data. Our project measured this conflict directly, which no published fracture paper has done.

### 5.2 The method, module by module (what each part is and why it is there)

1. **Shared fracture-evidence network.**
   - *What:* the ConvNeXt U-Net we already have. Its decoder outputs one map, the "evidence map", which scores how strongly each pixel shows fracture, independent of any dataset's drawing style.
   - *Why:* the ConvNeXt U-Net is the strongest model we have on hips. All datasets train this one network, so the small datasets borrow strength from the large one.
2. **Annotation renderers, one small module per dataset.**
   - *What:* each renderer turns the evidence map into the drawing that dataset would make. It has a handful of learnable numbers:
     - how far to grow or shrink the outline (a soft, differentiable dilation or erosion with a learned radius);
     - a learned threshold;
     - a short style vector that lightly adjusts the decoder (feature-wise scaling, the mechanism Nichyporuk 2022 used for MRI trials).
   - *Why:* the network no longer has to choose between the large-region style and the tight-line style. Each dataset's loss is computed on its own rendered drawing.
3. **Granularity adapters, for datasets without polygons.**
   - *What:*
     - For box-only data (GRAZPEDWRI-DX), the rendered mask is projected onto the x and y axes and must fill the box: the box-projection loss of [Tian 2021](https://doi.org/10.1109/cvpr46437.2021.00540) (not read in full).
     - For image labels, the fracture score is the mean of the most confident pixels. This is the same top-k rule our project already uses.
   - *Why:* 20,000 boxed wrist X-rays can train the evidence map without anyone drawing a polygon.
4. **Nesting constraint.**
   - *What:* when two protocols differ only in extent, the tighter drawing must lie inside the larger one. A penalty enforces this ordering on the evidence map.
   - *Why:* it keeps the evidence map anatomically meaningful, so styles cannot drift into arbitrary shapes.
5. **Taxonomy heads, one per dataset.**
   - *What:* each dataset's own classes are predicted from features pooled inside the evidence region, with region geometry. For the hip dataset this head is MaskGeo-Net's head.
   - *Why:* it keeps MaskGeo-Net's proven property that decisions depend on the fracture region (deletion test, p < .001) and gives each dataset its own classes.
6. **Few-shot protocol fitting for a new dataset.**
   - *What:* freeze the whole network and fit only a new renderer (a few dozen numbers) from 5, 10 or 20 annotated images of a new dataset.
   - *Why:* this is the practical claim. A new hospital annotates 10 images in its own style and gets a segmentation in that style. It is cheap to test, because no network training is needed.

### 5.3 The claims, fixed before the full study

| Claim | Test | Main metric (standard only) |
|---|---|---|
| A. Naive pooling hurts at least one dataset (the problem is real) | Naive pooling against the single-dataset model on each dataset | Dice on fractured images; AUC |
| B. The method beats single-dataset models and naive pooling on FracAtlas | 5-fold FracAtlas, 3 seeds, paired tests with Holm correction | Dice, IoU, mask AP50; AUC, sensitivity, specificity |
| C. The method is non-inferior on the hip dataset | 5-fold HUSJA-UA against the ConvNeXt U-Net and MaskGeo-Net | Macro-F1, accuracy, Dice (margin .010) |
| D. Better cross-dataset use | Leave one dataset out: zero-shot detection, then 5/10/20-shot renderer fitting, against fine-tuning baselines | AUC, Dice, IoU |
| E. Explanations are faithful | Evidence-map deletion against a matched control, pointing game | Accuracy drop, hit rate |

Claim B is where the paper needs significance. Claim C is a non-inferiority claim, honestly stated. Section 2.2 shows why a gain on hips is unlikely.

### 5.4 Baselines (re-trained under one protocol)

| Group | Baselines |
|---|---|
| Per-dataset models | ConvNeXt U-Net (ours), SegFormer-B2, YOLOv8-seg and YOLO11-seg, a 2D nnU-Net configuration ([Isensee 2021](https://doi.org/10.1038/s41592-020-01008-z), not read in full) |
| Multi-dataset models | Naive pooling; dataset-conditioned normalisation (Nichyporuk 2022); mixed-annotation training in the style of Chai 2024 |
| Hip-specific | MaskGeo-Net (our 3-seed results already exist) |
| Published numbers | Ahmed 2026 on FracAtlas (mask mAP50 .63); González 2025 on the hip test set |

### 5.5 Statistics and reporting

- We reuse everything already built: grouped folds, cluster bootstrap intervals, DeLong, McNemar and Wilcoxon tests, Holm correction, three seeds, temperature calibration reported only, and CLAIM 2024.
- FracAtlas has no patient IDs, so its folds will group images by chained file numbers, as in our FracAtlas hip set.
- This must be stated as a limitation and never called a "patient-level" split.

---

## 6. Pilot first: one week, about 11 GPU-hours, pass rule fixed now

### 6.1 Design (fold 0 only, one seed)

- **Data:**
  - HUSJA-UA: our folds; fold 0 held out.
  - FracAtlas: new 5-fold split grouped by chained file numbers; fold 0 held out.
  - GRAZPEDWRI-DX: a subset of about 5,000 images, all fracture-positive patients plus an equal number of negatives, split by patient.
  - All images are letterboxed to 768 × 512, the size of all our hip runs.
- **Runs, with the same recipe as our Step 2 baselines** (AdamW, cosine, fp16; 30 epochs over the pooled data):
  1. *FracAtlas-only ConvNeXt U-Net* (about 2 GPU-hours).
  2. *Naive pooling:* one mask head for all three datasets (about 4.5 GPU-hours).
  3. *Protocol-Aware Fracture Network* (about 4.5 GPU-hours).
  - Runs 2 and 3 share one Kaggle session (one per T4). Wall time is about 5 hours.
- **Hip reference:** the two ConvNeXt U-Net fold-0 models already filed (macro-F1 .822 and .811, mean .817; Dice .749 and .761, mean .755).

### 6.2 Pass rule (fixed today, before any code or run)

The pilot passes only if all three hold:

1. On FracAtlas fold 0, the method's Dice on fractured images is at least **.03 above the FracAtlas-only model** and at least **.02 above naive pooling**. A gap of .03 is about twice the expected noise of a paired difference over about 140 fractured images.
2. On FracAtlas fold 0, the method's fracture AUC is no more than .01 below the FracAtlas-only model.
3. On HUSJA-UA fold 0, the method's macro-F1 is at least **.807** and its Dice at least **.745**. Both thresholds are the filed fold-0 mean minus .010.

**If it passes,** the full study goes ahead (section 7). **If rule 1 fails,** the idea stops there. We spend no more compute on it and move to idea 2. Run 2 against run 1 also tells us whether the problem in claim A is real. That is publishable context either way, but it is not the paper.

### 6.3 What it needs from the person

- Upload the FracAtlas folder from the PC as a private Kaggle dataset (335 MB). Numbered steps will come with the build.
- GRAZPEDWRI-DX downloads inside the Kaggle run from figshare. This already worked in Step 46 and took 340 seconds.
- Launch two Kaggle sessions with Save Version.

### 6.4 What I build (about 2-3 days)

- **Data loaders:**
  - FracAtlas polygons and the grouped split.
  - GRAZPEDWRI-DX boxes (reusing the Step 46 code).
  - A pooled sampler that balances datasets.
- **Model parts:** the renderers, the box-projection and top-k label losses, the nesting penalty, and the per-dataset heads.
- **Checks:**
  - Unit tests and a CPU smoke run.
  - Hip-only outputs byte-identical to the current ConvNeXt U-Net when the new options are off.

---

## 7. Full study and timeline (only if the pilot passes)

| Week | Work | GPU-hours |
|---|---|---|
| 1 | Build, tests, pilot, verdict | about 11 |
| 2-4 | Protocol-Aware Fracture Network, 3 seeds × 5 folds; 4 ablations (no renderers, no box data, no nesting, no taxonomy heads); baselines on FracAtlas; leave-one-dataset-out (3 runs); few-shot fitting (no training) | about 70-90 (about 3 weeks of Kaggle quota) |
| 3-7 | Manuscript written in parallel: introduction and related work from this report, methods from the code, results tables from the existing scripts, figures (architecture in draw.io, evidence maps, renderer examples, few-shot curves) | 0 |
| 8 | Internal review, name check, JCR check, submission | 0 |

**Target journals, in order:**
1. Computers in Biology and Medicine
2. Engineering Applications of Artificial Intelligence (it published the FracAtlas precedent)
3. Computerized Medical Imaging and Graphics
4. Biomedical Signal Processing and Control
5. IEEE Journal of Biomedical and Health Informatics

All five were Q1 in the JCR edition I know. I could not open the current JCR from here, so the person should confirm each quartile in JCR through the university library before submission.

---

## 8. Risks, stated plainly

| Risk | How likely | What we do |
|---|---|---|
| Pooling does not help FracAtlas (adult multi-region and child wrist differ too much) | About 1 in 2 | The pilot's rule 1 detects it in one week; stop there |
| No gain on hips | Likely (section 2.2; GRAZPEDWRI-DX pretraining did not help hips in Step 47) | Claim only non-inferiority on hips; the gain claim is on FracAtlas and cross-dataset use |
| A reviewer calls it "style conditioning applied to fractures" | Moderate | The new parts are the explicit renderers with nesting, mixed granularity in one model, few-shot protocol fitting, and per-dataset taxonomy heads. Re-check the literature before submission |
| FracAtlas label noise (audit) | Certain | It affects every model equally. It is also part of the motivation |
| Kaggle quota | Moderate | Pilot first; GRAZPEDWRI-DX subset; one-GPU runs in parallel pairs |
| Losing FracAtlas hips as an external test | Certain (FracAtlas becomes training data) | Leave-one-dataset-out replaces it; Bone Frac or PlaTiF can serve as untouched external sets after checks |

---

## 9. What happens to the work done so far

- **Nothing is wasted.** The new model reuses:
  - the ConvNeXt U-Net, MaskGeo-Net's hip head and the deletion test;
  - the Kaggle launcher, register, statistics scripts and the FracAtlas code;
  - the measurements of outline style (Analysis/14), which become the paper's motivating evidence.
- **The MaskGeo-Net results are complete and can still become a separate Q2 or Q3 paper.** This is optional and does not compete for GPU time.

---

## 10. Decision needed

1. **Recommended:** approve idea 1 and its pilot with the pass rule of section 6.2. I start the build at once.
2. Idea 2, treatment-aware risk-controlled classification. A novelty check comes first (about half a day).
3. Neither: discuss another direction first.

---

## References (links checked)

- Abedeen 2023, FracAtlas dataset: https://doi.org/10.1038/s41597-023-02432-4 (not read in full)
- Ahmed 2026, trust-region label refinement for fracture instance segmentation, *Eng Appl Artif Intell*: https://doi.org/10.1016/j.engappai.2026.115849 (not read in full)
- Arun 2021, trustworthiness of saliency maps, *Radiology: AI*: https://doi.org/10.1148/ryai.2021200267 (not read in full)
- Chai 2024, omni-supervised rib fracture detection, *IEEE TMI*: https://doi.org/10.1109/tmi.2024.3353248
- González 2025, base article, *Insights into Imaging*: https://doi.org/10.1186/s13244-025-01958-y
- Huo 2026, paediatric hip fracture detection, *Int J Surg*: https://doi.org/10.1097/JS9.0000000000005138 (not read in full)
- Isensee 2021, nnU-Net, *Nature Methods*: https://doi.org/10.1038/s41592-020-01008-z (not read in full)
- Kazemi 2026, PlaTiF dataset, *Scientific Data*: https://doi.org/10.1038/s41597-026-06560-5 (not read in full)
- Lin 2026, femoral-neck fracture AI and reader efficiency, *Radiology*: https://doi.org/10.1148/radiol.253931 (not read in full)
- Nagy 2022, GRAZPEDWRI-DX dataset, *Scientific Data*: https://doi.org/10.1038/s41597-022-01328-z
- Nichyporuk 2022, annotation style in medical image segmentation, *MELBA*: https://doi.org/10.59275/j.melba.2022-2d93
- Sheikh 2026, critical review of radiographic fracture AI, *J Med Phys*: https://doi.org/10.4103/jmp.jmp_67_26
- Tanno 2019, annotator confusion, *CVPR*: https://doi.org/10.1109/cvpr.2019.01150 (not read in full)
- Tian 2021, BoxInst, *CVPR*: https://doi.org/10.1109/cvpr46437.2021.00540 (not read in full)
- Venkatesh 2024, saliency maps on musculoskeletal X-rays, *J Imaging Inform Med*: https://doi.org/10.1007/s10278-024-01136-4 (not read in full)
- Xu 2026, multicentre hip radiograph screening, *J Adv Res*: https://doi.org/10.1016/j.jare.2026.04.013 (not read in full)
- Zallipalli 2026, audit of open musculoskeletal radiograph datasets, *J Med Phys*: https://doi.org/10.4103/jmp.jmp_146_26 (not read in full)
- Zhang 2020, disentangling human error from ground truth, *NeurIPS* (arXiv): https://arxiv.org/abs/2007.15963 (not read in full)

Papers marked "not read in full" were read as abstract or record only. The ones the recommendation rests on (Chai 2024, Nichyporuk 2022, Sheikh 2026, Nagy 2022) were read through their full text.
