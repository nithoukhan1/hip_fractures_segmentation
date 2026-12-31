# 46. The Q1 architecture plan: project review, deep research and the full framework to submission

Step 74 · 2026-12-31 · answers the person's message of 31 December. The person asked for:

- an architecture-level novelty, made from existing techniques combined or modified in a new way, that can reach an SCI JCR Q1 journal and outperform the state of the art using our dataset;
- a deep literature check, a review of the whole project with lessons and workflow fixes;
- a full plan: the thinking behind the idea, the framework, implementation, training, experiments, comparison and visualisation, up to the submission of the manuscript.

Rules for this report:

- Every paper cited here was opened in this session or an earlier one of this project. Papers marked "(abstract only)" were read only as abstract or record.
- Every number about our own work comes from a file in this repository. The file is named where the number is used.
- What I could not check is said where it matters.

---

## 0. The short answer

1. **An honest finding first.** A new architecture tested *only* on HUSJA-UA out-of-fold classification will not beat our ConvNeXt U-Net with significance. This is measured, not guessed (section 2.2):
   - About twenty method families tied with it, including bigger encoders, transformers, Mamba, SAM, foundation models, new losses, pretraining and language guidance.
   - Even a *perfect* fracture outline gives MaskGeo-Net only macro-F1 .845, short of the .850 needed.
   - The labels set that ceiling.
   - So any idea that promises "+3 points macro-F1 on our out-of-fold data" would be a promise we cannot keep.
2. **On our dataset there is one large, measured gap that no paper has addressed.**
   - Out of fold, our models draw fracture outlines of the right size: median predicted-to-true area 0.96.
   - On the released test set, which a committee reviewed, the same models draw neck-fracture outlines **1.64 to 1.93 times too large** (Garden I-II and III-IV).
   - Neck Dice drops from .77 to .69-.70 there (`results/S10_m0_convnext_unet/per_case_*.csv`).
   - That is why no model of ours reaches the base article's test Dice of .77 (best .754 for one model, .767 for an ensemble).
   - It is an **annotation-protocol shift inside our own dataset**. The same shift exists between datasets: our hip outlines are 2.2 to 3.3 times FracAtlas's.
3. **The recommended architecture attacks exactly that gap.** Working name: Protocol-Aware Evidence Network. It is built from known parts:
   - a ConvNeXt encoder and a U-Net decoder;
   - feature-wise conditioning (FiLM);
   - smooth morphological layers;
   - box-projection and multiple-instance losses;
   - MaskGeo-Net's region-geometry head.

   They are combined in a new way:
   - The network predicts one **protocol-free fracture evidence map**.
   - Small **learnable morphological renderer** layers turn that map into each annotation protocol's outline. Because the renderers can only grow the evidence, the outlines are nested by design.
   - The **classifier reads the protocol-free evidence**, not one dataset's outline style.
   - One model can therefore learn from datasets with polygons, boxes or labels only, and adapt to a new protocol from 5 to 20 images by fitting a few dozen numbers.
4. **Where it can outperform the state of the art, honestly:**
   - the HUSJA-UA test set under its committee protocol (Dice, against the article's .77 and all our baselines);
   - FracAtlas fracture segmentation (the best Q1 paper reports mask mAP50 .63);
   - cross-dataset transfer.

   On HUSJA-UA out of fold, it is judged as non-inferior, which the record says is the truthful claim.
5. **Cost and odds.**
   - First a one-hour pre-check on saved weights.
   - Then a pilot of about 11 GPU-hours, both with pass rules fixed now.
   - Then about 100 GPU-hours (about 3.5 weeks of Kaggle quota) and about 10 weeks to submission.
   - I put the Q1 acceptance chance at **about 1 in 4**.
   - For comparison, a hip-only architecture paper has about 1 in 10, and only if a lenient reviewer accepts non-significant gains.

---

## 1. How I read the request

| What the person asked | How this plan answers it |
|---|---|
| Architectural novelty, not a training trick | The contribution is a new network structure: evidence decoder + conditioned renderers + evidence-pooled heads (section 6). Every new part is a module with its own ablation |
| Built from existing techniques | Each module names the published technique it starts from and what we change (section 6.3) |
| Outperform the SOTA using our dataset | Section 4 shows where our dataset has measurable headroom and where it does not; the claims target the headroom |
| Q1 requirements | Section 3 lists them; section 13 maps the plan onto them |
| Detailed plan to submission | Sections 7 to 12 |
| Review of the project and workflow | Section 2 |
| No hallucination | Only opened papers are cited, and the reading depth is marked |

A note on MaskGeo-Net: it is an architectural change (region pooling and region geometry in the head), not a training change. It is a *small* one, and it did not beat its own backbone with significance. The new framework is a larger change of structure, and it is aimed where the data allow a win.

---

## 2. Review of the whole project: what we did, what it taught us, what to change

### 2.1 What we did (Steps 1 to 73, 26 November to 21 December 2026)

| Phase | Steps | What happened | Result |
|---|---|---|---|
| Foundation | 1-15 | Base article read, EDA, five folds grouped by x-ray, ten baselines re-trained with one protocol, YOLOv8 method of the article reproduced | Article's accuracy and AUC reproduced; ConvNeXt U-Net strongest (OOF macro-F1 .825) |
| Two papers (SLG-Net, RefFrac) | 16-23 | Region pooling, geometry, hierarchy, healthy reference femurs | No significant gain; region dependence proven (deletion test) |
| New-method search | 24-47 | Segment-and-zoom, Boundary-Guided Consensus, Multi-Task YOLO, Weak-Spot network, DINOv3, RAD-DINO, peer distillation, self-distillation, wrist pre-training | All tied or lost |
| Paper runs | 48-53 | MaskGeo-Net (region geometry) with three seeds, FracAtlas, explainability, full tables | Best model (3-seed .829), significantly better than 5 of 10 baselines, comparable with the backbone |
| Push and last rounds | 54-72 | Attention pooling, shape encoder, longer training, larger input, DySample, dual encoder, self-supervised pre-training, early-learning regularisation, SegFormer trunk, MedSAM, loss functions, Swin-Base, MambaVision, MedSigLIP text head | All failed their pass rules; 62 five-fold runs filed |
| New direction | 73 | Multi-protocol idea proposed (`Analysis/45`) | Waiting |

### 2.2 What the results taught us (with the evidence)

1. **The labels set the ceiling, and we measured it early, but kept searching the same space.**
   - Step 33 showed the outline style, not the network, sets the Dice: femur 78.5% and network 0.3% of the out-of-fold Dice variance (`results/analysis/label_limit/report.txt`).
   - Step 44 showed the training labels are memorised by about epoch 20.
   - Step 58 showed a 38-run majority vote reaches only .844 (`P_headroom_check`).
   - Step 63 showed a perfect outline gives MaskGeo-Net .845 against .850 needed.
   - About forty more steps went into the same in-domain search afterwards.
   - *Lesson: measure the headroom first, and only build a method aimed at measured headroom.*
2. **Cheap checks on saved predictions were our best decisions.** The selective-prediction check, the loss headroom and the perfect-outline oracle each closed a direction in minutes, without a Kaggle run.
   - *Lesson: every new idea starts with a pre-check on saved outputs or saved weights.*
3. **Our pass rules were stricter than the field's norm**, which was right scientifically. But we never fixed the target journal's evidence norm at the start: a significant gain over our own best model, with Holm correction.
   - *Lesson: read three to five recent papers of the target journal before designing, and fix the claim set to that norm, stated honestly.*
4. **One dataset limits a Q1 paper whatever the method.**
   - The external set has 148 hips, of which 23 are fractured, so every external claim is underpowered.
   - Step 33 already listed generalisation as the best direction (about 1 in 2), but it was never run.
   - *Lesson: plan the datasets at the start of a Q1 project, not at the end.*
5. **The test-set protocol shift was visible from the first EDA** (test neck masks 35-40% smaller, Step 2). We treated it as a nuisance to report, not as the research problem.
   - *Lesson: when a dataset property hurts every model the same way, it may be the paper.*
6. **Novelty was not agreed before building.** The person now reads MaskGeo-Net as a training change.
   - *Lesson: agree on the type of novelty (architecture, training, data, evaluation) and draw the architecture before writing code.*
7. **Decisions waited days, and pull requests stayed open** (52 and 53 are still open), while writing was on hold.
   - *Lesson: a decision within 48 hours, merging after each step, and a living manuscript from week 1.*
8. **One-seed decisions on small gains were noise.** For example, MaskGeo-Net .838 with one seed is .829 ± .008 over three seeds.
   - *Lesson: decide on two seeds or on the fold-0 pilot rule, never on one full run.*
9. **Name clashes cost time.** SLG-Net was already taken.
   - *Lesson: check the name before the first figure.*
10. **What worked and stays:**
    - the untouched test set;
    - folds grouped by x-ray;
    - one scoring module for every model;
    - the run register;
    - fixed pass rules;
    - the deletion test;
    - the Kaggle launcher.

### 2.3 Workflow changes from now on

| # | Rule | Why |
|---|---|---|
| 1 | Every idea starts with a **headroom pre-check** on saved predictions or weights (at most 1 GPU-hour), with a fixed stop rule | Lessons 1 and 2 |
| 2 | Then a **fold-0 pilot** with a fixed pass rule; full five-fold runs only after a pass | Lesson 8 |
| 3 | At most **two attempts per direction**; a failed pilot closes it | Avoids a second forty-step search |
| 4 | The **manuscript starts in week 1**: introduction, related work and methods are written while runs train | Lesson 7 |
| 5 | **Decision within 48 hours**, PR merged after each step, a weekly plan of GPU-hours | Lesson 7; Kaggle quota |
| 6 | **Architecture diagram and name check before code** | Lessons 6 and 9 |
| 7 | Claims fixed to the target journal's norm and written down before the main runs | Lesson 3 |

---

## 3. What a Q1 method paper needs (checked against published examples)

### 3.1 The examples I opened

- **Hip fracture method papers in Q1 engineering and computing journals use one dataset when the gain over their baselines is clear.**
  - [Chung 2025](https://doi.org/10.1016/j.compbiomed.2024.109627) (abstract only), in *Computers in Biology and Medicine*, added a patch-based adversarial auxiliary module to standard classifiers on pelvic radiographs.
  - It raised accuracy by 1 to 4 points (EfficientNet-B0 93.61% → 95.97%), and measured the heat-map overlap with the fracture (IoU .32 → .54).
  - Their baselines were plain classifiers. Ours is a ConvNeXt U-Net that already sits near the label ceiling, so the same kind of gain is not available to us in-domain (section 2.2).
- **Fracture segmentation on a public dataset reached a Q1 journal with a modest gain.**
  - [Ahmed 2026](https://doi.org/10.1016/j.engappai.2026.115849) (abstract only) used foundation-model-guided label refinement on FracAtlas in *Engineering Applications of Artificial Intelligence*.
  - They report a "modest improvement" and a final mask mAP50 of .63.
- **Multi-source and mixed-annotation architectures appear at the top venues.**
  - [Chai 2024](https://doi.org/10.1109/tmi.2024.3353248), in *IEEE TMI*: one detector trained from boxes, masks, dots and unlabelled rib-fracture data, +3.8 to +5.0 mAP.
  - [Gao 2024](https://doi.org/10.1109/cvpr52733.2024.01064), Hermes at *CVPR*: learnable task and modality tokens fused into the network; 11 datasets.
  - [Chen 2024](https://doi.org/10.1109/cvpr52733.2024.01116) at *CVPR*: one model from eight partially labelled sources; 88.7% Dice against 83.5% (DoDNet) and 83.3% (CLIP-driven model).
  - Their baselines include [Zhang 2021](https://doi.org/10.1109/cvpr46437.2021.00125) (DoDNet, abstract only) and [Liu 2023](https://doi.org/10.1109/iccv51070.2023.01934) (CLIP-driven universal model, abstract only).
  - **None of them models a difference in annotation *extent* between sources.** Hermes treats differently defined targets as separate tasks; Chen 2024 handles missing labels.
- **Annotation style has been modelled across MRI trials only.**
  - [Nichyporuk 2022](https://doi.org/10.59275/j.melba.2022-2d93) used per-trial conditional normalisation. Naive pooling did worse than single-trial models; the conditioned model matched or beat them; 10 samples adapted it to a new style.
  - Multi-rater methods model raters who all annotated the *same* images: [Ji 2021](https://doi.org/10.1109/cvpr46437.2021.01216) (abstract only) and [Wu 2024](https://doi.org/10.1109/cvpr52733.2024.01090) (D-Persona, which also bounds predictions between the raters' intersection and union).
  - Our datasets annotate *different* images with different protocols and granularities. That is not covered.
- **Explainability that comes from the model's own structure is preferred.** In musculoskeletal x-rays, saliency methods fail trustworthiness tests: [Venkatesh 2024](https://doi.org/10.1007/s10278-024-01136-4) (abstract only). A 2026 review found only 1 of 53 fracture studies tested explainability: [Sheikh 2026](https://doi.org/10.4103/jmp.jmp_67_26).

### 3.2 The checklist

1. A clinically motivated problem with evidence that it matters.
2. A method with a clear new principle, built from justified parts.
3. Several datasets, at least one external or cross-dataset test.
4. Recent, strong baselines re-trained under one protocol, plus published numbers.
5. Consistent gains with confidence intervals, several seeds and paired tests.
6. An ablation of every new part.
7. Quantitative explainability.
8. Efficiency: parameters, compute, inference time.
9. Code, splits and trained weights released.
10. Honest limitations and a reporting checklist (CLAIM 2024).

---

## 4. Where our dataset has headroom, and where it does not

| Target on HUSJA-UA | Published state of the art | Our best now | Ceiling evidence | Headroom |
|---|---|---|---|---|
| Fracture detection AUC (test) | .981 (article) | .997-1.000 | near 1 | none left, already beaten |
| 6-class accuracy (test) | 86.19% (article) | 87.0% one model, 88.6% ensemble | 210 femurs: ±4.8 points, so not significant | small |
| Macro-F1 (out of fold) | not reported | .838 (one seed), .829 ± .008 (three seeds) | majority vote of 38 runs .844; perfect outline .845 | **about +.01, cannot reach significance** |
| Dice (out of fold) | not reported | .781 | network explains 0.3% of the variance | very small |
| **Dice (test, committee protocol)** | **.77 (article)** | **.754 one model, .767 ensemble** | neck outlines 1.64-1.93× too large; out-of-fold neck Dice .77 | **about +.02 to +.04 if the outline protocol is matched** |
| **External hips (FracAtlas)** | none | AUC .97; specificity .57 (backbone) to .82 (MaskGeo-Net) at the HUSJA threshold; Dice .44-.52 | outlines 2.2-3.3× FracAtlas's | **large** |
| **FracAtlas segmentation** | mask mAP50 .63 (Ahmed 2026) | not run yet | thin structures, noisy labels | **large** |

The test-Dice row is new in this report. Its source is the ConvNeXt U-Net five-model ensemble, `results/S10_m0_convnext_unet/per_case_test_ensemble.csv`, against `per_case_oof.csv`:

| Class | Out-of-fold area ratio (predicted / true) | Out-of-fold Dice | Test area ratio | Test Dice |
|---|---|---|---|---|
| Neck, Garden I-II | 0.89 | .624 | **1.93** | .685 |
| Neck, Garden III-IV | 0.93 | .773 | **1.64** | .704 |
| Pertrochanteric, Evans I-II | 0.98 | .766 | 1.07 | .766 |
| Pertrochanteric, Evans III-V | 0.98 | .852 | 1.08 | .842 |
| Subtrochanteric | 0.98 | .682 | 0.94 | .665 |

The model is well calibrated to the training protocol and wrong only for the committee's neck outlines. A network that separates fracture evidence from outline protocol, and can be fitted to a protocol from a few examples, is the natural architecture for this.

---

## 5. Candidate architectures, judged

The odds are for a Q1 acceptance, given our measured ceilings.

| # | Architecture | Built from | Novelty check | Attacks which headroom | Odds |
|---|---|---|---|---|---|
| 1 | **Protocol-Aware Evidence Network** (recommended, section 6) | ConvNeXt U-Net, FiLM, smooth morphological layers, box projection, multiple-instance pooling, MaskGeo-Net head | No fracture or radiograph paper models annotation extent across sources; multi-source models (Hermes, Chen 2024) and multi-rater models (D-Persona) do not cover different images with different protocols | Test Dice under committee protocol, FracAtlas, external hips | **about 1 in 4** |
| 2 | Anatomy-conditioned dual stream: x-ray + automatically segmented femur, fused by cross-attention | SAM-family bone masks, cross-attention | Already published for pelvic fractures: PelFANet ([Bhuiyan 2026](https://doi.org/10.1007/978-3-032-24182-5_10), abstract only); our healthy-reference and outline-shape models tied | Location errors (34 of 1,043) | about 1 in 12 |
| 3 | Hybrid transformer or Mamba U-Net | Swin, MambaVision, SegFormer | Crowded field; our Swin-Base (.808), MambaVision (.786), SegFormer trunk (.791) and dual encoder (.793) were all lower | none (in-domain ceiling) | about 1 in 20 |
| 4 | Foundation-model adapter (SAM, MedSAM, DINOv3, RAD-DINO) | adapters | Crowded; our MedSAM (.837), DINOv3 (.760), RAD-DINO (.784) did not help | none | about 1 in 25 |
| 5 | Diffusion segmentation | denoising decoders | Expensive on T4s; Dice is capped by the outline protocol, not by the decoder | none | about 1 in 30 |
| 6 | Frequency or wavelet attention | wavelet blocks | Boundary-Guided Consensus with FreqFusion tied | none | about 1 in 30 |
| 7 | MaskGeo-Net as it stands, in a Q1 journal | finished | Only if a reviewer accepts gains without significance over the backbone | none new | about 1 in 10 |

Candidate 1 is the only one that targets measured headroom on our own dataset *and* fixes the multi-dataset requirement.

---

## 6. The framework: Protocol-Aware Evidence Network

The name is a working name. A clash check comes before the first figure (workflow rule 6).

### 6.1 How the idea was born (the reasoning)

1. Twenty methods tied, so the network is not the bottleneck. Something outside the network limits every model the same way.
2. Our measurements point at the outline protocol:
   - Dice variance comes from the femur, not the network.
   - Outline size carries label information: the released outline alone grades Garden with AUC .81 and Evans with .80 (`Analysis/18`).
   - Out of fold, outlines are the right size. On the committee test set, neck outlines are 1.6-1.9 times too large.
   - FracAtlas outlines are 2.2-3.3 times smaller still.
3. So "fracture" is drawn under at least three protocols, even before boxes and labels-only data:
   - HUSJA-UA training (two radiologists);
   - HUSJA-UA test (committee review);
   - FracAtlas (tight polygons).
4. A network trained on one protocol learns *evidence plus that protocol's habit*, inseparably. That has two costs:
   - It fails when the protocol changes (our test set, FracAtlas).
   - Its classifier partly reads the habit. MaskGeo-Net's geometry features are computed on the outline, and the outline size is protocol-dependent.
5. The fix is structural: give the network a place for the evidence and a separate place for the habit. Then train it on several protocols so that the two are forced apart. Known parts can do each job:
   - conditioning layers to carry the protocol;
   - morphological layers to model outline extent;
   - box and multiple-instance losses to use coarser labels;
   - our own region-geometry head to classify from the evidence.

### 6.2 The architecture in one picture

```
x-ray (768 x 512) ──► ConvNeXt-Tiny encoder (ImageNet weights, as in all our runs)
                          │  features at 1/4, 1/8, 1/16, 1/32
                          ▼
                 U-Net decoder, each stage with Protocol-Conditioned FiLM
                 (scale and shift from a learned embedding of the protocol p)
                          │
                          ▼
             Fracture evidence map E  (one channel, protocol-free, tightest drawing)
               │                         │                                │
               ▼                         ▼                                ▼
   Morphological renderer R_p     Granularity adapter                Evidence-pooled
   (learned non-negative           (box: projection of R_p(E)        class head per taxonomy
    radius mixture + threshold)     on the x and y axes;             (MaskGeo-Net region pooling
               │                    label only: top-k pooling)        + region geometry on E)
               ▼                         │                                │
   outline in protocol p's style   box / fracture score             Garden, Evans, subtrochanteric,
   (HUSJA train, HUSJA committee,                                     or fracture yes/no
    FracAtlas, new hospital)
```

### 6.3 Each module: what it is, why it is there, what it starts from, what is new

1. **ConvNeXt-Tiny encoder.**
   - *What:* the backbone of all our best models.
   - *Why:* it is the strongest encoder we measured on this data. Swin-Base, MambaVision, SegFormer, DINOv3 and RAD-DINO were all lower.
   - *New:* nothing. Reviewers see a fair backbone.
2. **Protocol-conditioned decoder (FiLM per decoder stage).**
   - *What:* each protocol p has a learned 16-number embedding. A small network turns it into a scale and shift for every decoder stage.
   - *Starts from:* FiLM, [Perez 2018](https://doi.org/10.1609/aaai.v32i1.11671) (abstract only), and per-trial normalisation in Nichyporuk 2022.
   - *Why:* lets each protocol adjust low-level decoding (for example the sharpness of thin lines) without separate networks.
   - *New:* used here together with module 3, so that conditioning carries the texture of a protocol while the renderer carries its *extent*.
3. **Morphological renderer R_p.**
   - *What:* the protocol's outline is m_p = σ((D_p(E) − τ_p) / T), where D_p is a smooth dilation. D_p is a learned soft mixture over a small set of disc radii (0, 4, 8, 16, 32 pixels at half resolution), with mixture weights w_p and threshold τ_p. That is about a dozen numbers per protocol.
   - *Starts from:* smooth morphological layers, [Hermary 2022](https://doi.org/10.1007/s10851-022-01091-1), which make dilation differentiable by an α-softmax. A MIDL 2023 short paper used scheduled dilation and erosion of *labels* for knee radiographs ([Suh 2023](https://2023.midl.io/papers/S018), abstract only).
   - *Why:* outline extent is the measured difference between protocols. A dilation with a learned radius models it in a way a person can read: "this dataset draws 12 pixels wider".
   - *New:*
     - Renderers can **only grow** the evidence, so E is the tightest drawing and every protocol's outline contains it. Nesting is guaranteed by construction, not by a loss.
     - The renderer's parameters are the *only* thing that must be fitted for a new protocol.
4. **Granularity adapters.**
   - *What:*
     - For box-only data, the rendered mask's maximum along rows and along columns must match the box's projections: the projection loss of BoxInst ([Tian 2021](https://doi.org/10.1109/cvpr46437.2021.00540), abstract only).
     - For image labels only, the fracture score is the mean of the top-k pixels of R_p(E), as our models already do.
   - *Why:* GRAZPEDWRI-DX's 13,550 boxed fracture images and every negative image can train E without anyone drawing polygons.
   - *Starts from:* BoxInst; Chai 2024 mixed annotation types in one detector.
   - *New:* the adapters act *after* the renderer, so a box from one protocol never forces another protocol's outline.
5. **Evidence-pooled class heads.**
   - *What:* MaskGeo-Net's head (features pooled inside the region, plus region geometry). It is now computed from σ(E), not from the protocol-specific outline. There is one head per taxonomy:
     - HUSJA-UA: 6 classes;
     - FracAtlas: fracture yes/no;
     - GRAZPEDWRI-DX: fracture yes/no (AO codes optional).
   - *Why:* the geometry features are no longer tied to one dataset's outline habit, so a protocol change at test time does not shift them.
   - *Starts from:* our MaskGeo-Net (deletion test passed, p < .001).
   - *New:* classification decoupled from annotation protocol.
6. **Few-shot protocol fitting (an inference mode).**
   - *What:* for a new protocol, freeze everything and fit only a new renderer (w, τ) and a FiLM embedding from k = 5, 10 or 20 annotated images.
   - *Why:* this tests that the evidence is protocol-free. It is also practical: a new hospital annotates 10 images.

### 6.4 Losses

| Data | Loss on the rendered output | Loss on the class head |
|---|---|---|
| HUSJA-UA (polygons, training protocol) | Dice + binary cross-entropy on m_HUSJA | 6-class cross-entropy (as MaskGeo-Net) |
| FracAtlas (polygons, tight protocol) | Dice + binary cross-entropy on m_FracAtlas | fracture yes/no cross-entropy |
| GRAZPEDWRI-DX (boxes) | box projection on m_GRAZ | fracture yes/no |
| Negatives of every dataset | top-k score → binary cross-entropy | as above |
| All | small penalty when protocol thresholds break the nesting order | |

All loss weights are fixed before any run: segmentation 1.0, class 1.0, box 1.0, nesting 0.1. A pilot is not used to tune them.

### 6.5 Size and speed

- About the size of our ConvNeXt U-Net: about 35 million parameters, plus under 0.1 million for FiLM, renderers and heads.
- Inference cost is that of one U-Net pass plus a few pooling operations.
- Parameters, FLOPs and milliseconds per image will be measured and reported.

---

## 7. Implementation plan (code)

| File | Content | Reuses |
|---|---|---|
| `src/femurseg/protocol_net.py` | FiLM decoder, evidence head, renderer (soft disc-mixture dilation), adapters, nesting penalty | `nets.py` ConvNeXt U-Net, `slg.py` MaskGeo-Net head |
| `src/femurseg/multisource.py` | Datasets: HUSJA-UA (our folds), FracAtlas (polygons, folds grouped by chained file numbers, **all 338 hip-flagged images held out** so the external hip test stays clean), GRAZPEDWRI-DX (boxes, split by patient); balanced sampler | `fracpretrain.py` (GRAZPEDWRI-DX download and boxes), FracAtlas crop code |
| `scripts/train_net.py` | `--net protocol:convnext_tiny`, `--sources husja,fracatlas,graz`, `--source-mix 0.5,0.3,0.2`, `--fit-protocol k` | existing training loop, evaluation, register |
| `scripts/protocol_headroom_check.py` | headroom pre-check (section 8.1) | saved fold weights |
| `scripts/fewshot_protocol.py` | few-shot fitting over 20 random draws, scored on the rest | evaluation module |
| `tests/test_protocol_net.py`, `tests/smoke_train_protocol.py` | unit tests (renderer extensive, nesting, gradients, shapes); CPU smoke run; **hip-only outputs byte-identical to the ConvNeXt U-Net when the new options are off** | our test style |
| `kaggle/runs.json` | entries for the headroom pre-check, the pilot, the main runs | launcher |

Build time: about 3 days, tests included.

---

## 8. Experiments

### 8.1 Experiment 0: headroom pre-check, about 1 GPU-hour, rule fixed now

- *What:* load the filed ConvNeXt U-Net fold weights; predict test probability maps; on k = 10 randomly chosen fractured test femurs, fit a post-hoc dilation or erosion radius and a threshold; score Dice on the other 135 fractured femurs; repeat for 20 draws.
- **Rule:**
  - If the mean test-Dice gain is at least +.02, the committee-protocol claim stays a headline claim.
  - If not, it is dropped. The rest of the plan is unaffected.
- *Bonus:* this post-hoc fit becomes a baseline the new architecture must beat in the protocol-adaptation experiment. Reviewers will ask "why not just erode the old model's mask?".

### 8.2 Experiment 1: pilot (fold 0, one seed), rule fixed on 21 December (`Analysis/45` section 6.2), unchanged

| Run | GPU-hours |
|---|---|
| FracAtlas-only ConvNeXt U-Net | about 2 |
| Naive pooling of the three datasets (one mask head) | about 4.5 |
| Protocol-Aware Evidence Network | about 4.5 |

**Pass rule** (all three must hold):

1. On FracAtlas fold 0, Dice on fractured images at least .03 above FracAtlas-only and .02 above naive pooling.
2. On FracAtlas fold 0, AUC no more than .01 below FracAtlas-only.
3. On HUSJA-UA fold 0, macro-F1 at least .807 and Dice at least .745.

If rule 1 fails, the direction stops (workflow rule 3).

### 8.3 Experiment 2: main runs (only after a pass)

- Five folds of HUSJA-UA and of FracAtlas held out together.
- A fixed patient-wise GRAZPEDWRI-DX split.
- **Three seeds** of the proposed network.
- An epoch = 2,000 mixed images, 60 epochs: about 1.9 GPU-hours per fold, about 9.5 per seed.

### 8.4 Experiment 3: ablations (five folds, one seed each)

| Ablation | Question it answers |
|---|---|
| No renderer (FiLM only) | Does explicit extent modelling matter beyond conditioning (Nichyporuk-style)? |
| No FiLM (renderer only) | Does texture conditioning add to extent? |
| Classifier on the protocol outline instead of on E | Does decoupling the classifier from the protocol help? |
| No box data (HUSJA-UA + FracAtlas only) | What does GRAZPEDWRI-DX contribute? |
| Unconstrained renderer (can erode, nesting by loss only) | Is nesting by construction better? |

### 8.5 Experiment 4: protocol adaptation

1. **HUSJA-UA committee protocol.**
   - k = 5, 10, 20 test femurs are used for fitting and excluded from scoring; 20 draws.
   - Against: the post-hoc fit on the ConvNeXt U-Net (the headroom pre-check), fine-tuning the last decoder stage of each baseline on the same k, and zero-shot.
   - The untouched zero-shot test result is always reported beside it.
2. **Leave one dataset out.** Train on two sources and fit the third from k images.

### 8.6 Experiment 5: external hips

The 148 FracAtlas hips, never seen in training:

- AUC;
- sensitivity and specificity at the HUSJA-UA threshold;
- Dice zero-shot and with the FracAtlas renderer.

The 23 fractured hips are a limitation, stated as such.

### 8.7 Experiment 6: explainability

- Deletion test on E against a matched control (our code).
- Pointing game.
- Renderer parameters reported as readable protocol differences ("committee draws neck fractures X pixels tighter").
- Grad-CAM of the classifiers shown beside E for contrast.

### 8.8 Experiment 7: efficiency

Parameters, FLOPs, inference time on a T4.

### Budget

| Block | GPU-hours |
|---|---|
| The headroom pre-check | 1 |
| The pilot | 11 |
| The main runs | 28 |
| The ablations | 47 |
| Baselines on FracAtlas | about 15 |
| Protocol adaptation and external hips | about 4 |
| **Total** | **about 106, about 3.5 weeks of a 30-hour weekly quota** |

---

## 9. Comparison (baselines and fairness)

| Group | Models | Status |
|---|---|---|
| Published state of the art on HUSJA-UA | YOLOv8s-seg (the article's method), reproduced; the article's own numbers | done |
| Per-dataset networks | ConvNeXt U-Net, SegFormer-B2, ResNet-34 U-Net, DeepLabV3+, YOLOv8s-seg, YOLO11s-seg, MaskGeo-Net; 2D nnU-Net ([Isensee 2021](https://doi.org/10.1038/s41592-020-01008-z), abstract only) with a shortened schedule, stated | HUSJA-UA done; FracAtlas to run |
| Multi-source networks | naive pooling; per-source conditioning only (Nichyporuk 2022); task-conditioned dynamic head (DoDNet idea in 2D); mixed-annotation training (Chai 2024 idea) | to run |
| Post-hoc | ConvNeXt U-Net + fitted dilation or erosion (the headroom pre-check) | to run |
| Published numbers, other datasets | FracAtlas mask mAP50 .63 (Ahmed 2026, own split); GRAZPEDWRI-DX box mAP50 .648 (FracDet-v11, [Qiu 2026](https://doi.org/10.1038/s41598-026-35827-5), own split) | quoted with "not the same split" |

**Fairness rules (unchanged):**

- one input size;
- one recipe;
- one scoring module;
- thresholds fitted on out-of-fold data only;
- test untouched except where the protocol-adaptation experiment declares the k fitting images.

**Statistics (unchanged):**

- cluster bootstrap intervals;
- DeLong for AUC;
- McNemar for decisions;
- randomisation test for macro-F1;
- Wilcoxon for Dice;
- Holm within each family;
- three seeds;
- the FracAtlas grouping is stated as not patient-level.

---

## 10. Visualisation plan (figures and tables of the manuscript)

1. Motivation figure: the same fracture under three protocols (HUSJA-UA training, HUSJA-UA committee, FracAtlas), with the area ratios of section 4.
2. Architecture figure (draw.io), modules numbered as in section 6.3.
3. Renderer figure: one evidence map rendered in every protocol, with the learned radii.
4. Main table per dataset: all metrics, all baselines, 95% intervals, best in bold.
5. Ablation table.
6. Few-shot curves: Dice against k for the proposed model and the baselines.
7. External hips: ROC curves and the specificity table.
8. Explainability: deletion curves, pointing game, evidence maps beside Grad-CAM.
9. Failure cases with honest notes.
10. Confusion matrices for HUSJA-UA (out of fold and test).
11. Efficiency table.

---

## 11. Manuscript plan

- **Working title:** "Learning fracture evidence across annotation protocols: a protocol-aware network for radiograph fracture segmentation and classification".
- **Structure:**
  - Introduction (the protocol problem with our measurements);
  - Related work (fracture AI, multi-source and multi-rater segmentation, morphological layers);
  - Methods (section 6);
  - Experiments (sections 8 and 9);
  - Results;
  - Discussion (limits: no patient IDs, small external set, single-centre HUSJA-UA);
  - Conclusion.
- **Statements:** public datasets only, so no new ethics approval; code, splits and weights released; CLAIM 2024 checklist; AI-assistance statement as the journal requires.
- **Target journals**, quartiles to be confirmed in JCR through the university library at submission:
  1. Computers in Biology and Medicine
  2. Engineering Applications of Artificial Intelligence
  3. Computerized Medical Imaging and Graphics
  4. Biomedical Signal Processing and Control
  5. IEEE Journal of Biomedical and Health Informatics

### Timeline from approval

| Week | Work |
|---|---|
| 1 | headroom pre-check; build and tests; architecture figure; name check; introduction and related work drafted |
| 2 | Pilot; verdict |
| 3-6 | Main runs, ablations, baselines (about 100 GPU-hours) |
| 4-8 | Methods and results written as runs land; figures |
| 9 | Full draft; internal review against the checklist of section 3.2 |
| 10 | Submission |

---

## 12. Risks, kill rules and fallback

| Risk | How likely | Response |
|---|---|---|
| The pre-check shows no test-Dice room | about 1 in 4 | Drop the committee claim; the plan continues on FracAtlas and transfer |
| Pilot rule 1 fails (pooling does not help FracAtlas) | about 1 in 2 | Direction closed after one attempt; fall back to the MaskGeo-Net paper for a Q2/Q3 journal while choosing the next direction |
| No gain on HUSJA-UA out of fold | likely | Claimed as non-inferiority only, as the record requires |
| "Components are known" | moderate | The combination, the nesting by construction and the decoupled classifier are the contributions; ablations show each one |
| Kaggle quota | moderate | Weekly GPU plan; ablations can run on fold 0 first if the quota is short |

---

## 13. How the plan meets the Q1 checklist

| Requirement | How it is met |
|---|---|
| Clinically motivated problem | Annotation-protocol shift measured on our own dataset and across datasets |
| New principle | Protocol-free evidence with nested learnable renderers and a protocol-decoupled classifier |
| Several datasets | HUSJA-UA, FracAtlas, GRAZPEDWRI-DX, plus external hips |
| Strong baselines | Our 10 re-trained baselines + nnU-Net + 4 multi-source baselines + published numbers |
| Consistent gains with statistics | Claims only where headroom exists; three seeds; paired tests with Holm |
| Ablation | Five ablations, one per new part |
| Explainability | Deletion test, pointing game, readable renderer parameters |
| Efficiency | Parameters, FLOPs, time |
| Reproducibility | Public repository, splits, weights |
| Honesty | Non-inferiority on HUSJA-UA out of fold stated plainly; limitations listed |

---

## 14. Decision needed

1. **Recommended:** approve the Protocol-Aware Evidence Network with the headroom pre-check first and the pilot rule unchanged. I start the pre-check script and the build at once.
2. Write MaskGeo-Net for a Q2/Q3 journal now and keep the new idea for later.
3. Discuss another direction first.

---

## References (links checked)

- Ahmed 2026, *Eng Appl Artif Intell*: https://doi.org/10.1016/j.engappai.2026.115849 (abstract only)
- Bhuiyan 2026, PelFANet, *LNCS*: https://doi.org/10.1007/978-3-032-24182-5_10 (abstract only)
- Chai 2024, *IEEE TMI*: https://doi.org/10.1109/tmi.2024.3353248
- Chen 2024, *CVPR*: https://doi.org/10.1109/cvpr52733.2024.01116
- Chung 2025, *Comput Biol Med*: https://doi.org/10.1016/j.compbiomed.2024.109627 (abstract only)
- Gao 2024, Hermes, *CVPR*: https://doi.org/10.1109/cvpr52733.2024.01064
- González 2025, base article, *Insights into Imaging*: https://doi.org/10.1186/s13244-025-01958-y
- Hermary 2022, *J Math Imaging Vis*: https://doi.org/10.1007/s10851-022-01091-1
- Isensee 2021, nnU-Net, *Nature Methods*: https://doi.org/10.1038/s41592-020-01008-z (abstract only)
- Ji 2021, *CVPR*: https://doi.org/10.1109/cvpr46437.2021.01216 (abstract only)
- Qiu 2026, FracDet-v11, *Sci Rep*: https://doi.org/10.1038/s41598-026-35827-5
- Liu 2023, CLIP-driven universal model, *ICCV*: https://doi.org/10.1109/iccv51070.2023.01934 (abstract only)
- Nichyporuk 2022, *MELBA*: https://doi.org/10.59275/j.melba.2022-2d93
- Perez 2018, FiLM, *AAAI*: https://doi.org/10.1609/aaai.v32i1.11671 (abstract only)
- Sheikh 2026, *J Med Phys*: https://doi.org/10.4103/jmp.jmp_67_26
- Suh 2023, *MIDL short paper*: https://2023.midl.io/papers/S018 (abstract only)
- Tian 2021, BoxInst, *CVPR*: https://doi.org/10.1109/cvpr46437.2021.00540 (abstract only)
- Venkatesh 2024, *J Imaging Inform Med*: https://doi.org/10.1007/s10278-024-01136-4 (abstract only)
- Wu 2024, D-Persona, *CVPR*: https://doi.org/10.1109/cvpr52733.2024.01090
- Yang 2025, Garden classification, *Sci Rep*: https://doi.org/10.1038/s41598-025-27766-4 (abstract only)
- Zhang 2021, DoDNet, *CVPR*: https://doi.org/10.1109/cvpr46437.2021.00125 (abstract only)

Not checked: the current JCR quartiles (the JCR site needs a library login), and whether the working name clashes with a published model.
