# Report 31: the last round, built and checked; how to launch it; open datasets, augmentation, and the articles that cite the base article

**Date:** 10 December 2026 · **Step:** 59
**Your decision (10 December):** run all four runs of report 30: `A3_selfpretrain`, `S10_selfpretrain`, `A3_elr` and `S10_elr`. The write-up is on hold; the focus is on beating the backbone.
**Your questions:** What else do you suggest for data augmentation? Are there open-source datasets related to our research? What do the 25 articles that cite the base article offer?
**Pass rule:** fixed in report 30, section 7, before this code was written. It is unchanged here.

---

## 0. The short answer

1. **The code is built and checked.**
   - 34 unit tests pass, 6 of them new.
   - A CPU end-to-end run of all four runs, exactly as named in the launcher, trains, predicts and records its option.
   - With the new options off, MaskGeo-Net and the backbone give **byte-identical predictions** to the code that produced every earlier result (checked against `main`).
2. **The launch guide is in section 2.** There are four notebooks in parallel, with only the HUSJA-UA dataset attached. They take about 4.8, 4.7, 2.7 and 2.6 hours.
3. **Augmentation (section 4).** Our recipe already uses the standard set: flip, small rotation, scale and shift, brightness, contrast, gamma, noise and blur. Stronger intensity augmentation was tried in the Weak-Spot-Targeted network and did not help. Mixup and CutMix would break MaskGeo-Net's geometry. Two ideas fit our evidence:
   - x-ray artifact simulation, from OccuNet in *Radiology* 2026;
   - random erasing.

   Both are recipes, so both models would need them. I recommend holding them until the four runs return, so the GPU time stays on the two ideas we fixed first.
4. **Datasets (section 5).** No open dataset has hip fractures with Garden or Evans grades and masks, so HUSJA-UA is still unique. The only large hip-image set is **synthetic**: Hip-35, *Scientific Data* 2026, 35,000 images generated from 76 real ones. It is a weak candidate for self-supervised pre-training. Every real labelled hip set we found is private, very small, or does not release its images. That is why the self-supervised arm uses our own training x-rays.
5. **Citing articles (section 6).** Google Scholar refuses automated access. I used the citation index check of 26 November (25 citing works, matching your count) and re-read the useful ones for methods, augmentation and data. **None used HUSJA-UA.** None released new hip data. Useful ideas:
   - OccuNet's artifact augmentation and contrastive pre-training (*Radiology* 2026), the strongest new hip study;
   - Ahmed et al. (*Engineering Applications of AI* 2026): refining masks with a foundation model;
   - Yang et al. (*Scientific Reports* 2025): CT-confirmed labels and lateral views, which confirms what we are missing.

---

## 1. Step 1: what was built, module by module, in plain words

### 1.1 Self-supervised pre-training (runs `A3_selfpretrain` and `S10_selfpretrain`)

**File:** `src/femurseg/selfpretrain.py`. **Option:** `--selfpretrain-epochs 50`.

**What it does.** Before the network ever sees a label, it plays a fill-in-the-blanks game on the x-rays of its own training folds. For 50 epochs, each step works like this:

1. **Hide.** Each training image is cut into 32 × 32-pixel squares, and 60% of them are hidden at random. A hidden square is set to the average grey. *Why:* to redraw a hidden piece of femur, the network must learn how a hip x-ray is built: cortex, neck, trochanters and trabecular pattern.
2. **Read.** The ConvNeXt-Tiny encoder reads the masked image.
   - After **every encoder stage**, the hidden positions are emptied again and filled with a learned "mask token".
   - *Why:* convolution would otherwise leak information around the holes, and the U-Net's skip connections could copy it straight to the output. This is the dense form of SparK (ICLR 2023) and of ConvNeXt V2's masked autoencoder (CVPR 2023).
   - A unit test proves no leak: changing what lies under the hidden squares does not change the output at all.
3. **Redraw.** The U-Net decoder and a temporary 3 × 3 convolution redraw the grey image at full size.
4. **Score.** The loss is the squared error on the **hidden squares only**.
   - Each square is normalised by its own mean and spread, as in MAE (CVPR 2022), so the network must redraw structure, not just brightness.
   - Squares that are pure black padding (about a third of each crop) are left out, because redrawing black is trivial.
5. **Throw away the helpers.** The mask tokens and the drawing convolution are discarded.
   - The encoder and decoder keep what they learned.
   - Then normal training starts exactly as before: same 60 epochs, same losses, same random state as without this stage.

**No leakage.** Each fold pre-trains on that fold's training x-rays only. The held-out fold and the test set are never seen, and no labels are used.

**Same for both models.** The same function finds the U-Net inside MaskGeo-Net and inside the backbone, so the two runs get identical pre-training.

### 1.2 Early-learning regularisation (runs `A3_elr` and `S10_elr`)

**File:** `src/femurseg/elr.py`. **Option:** `--elr`.

**What it does.** Our runs memorise the training grades by about epoch 40 (report 28). Liu et al. (NeurIPS 2020) showed that a network first learns the pattern most labels share, and only later memorises ambiguous or wrong labels. Early-learning regularisation works in two parts:

1. **Remember.** For every training femur, it keeps a running average of the network's own class probabilities: 70% old average, 30% new prediction.
2. **Hold back.** It adds a term to the loss that rewards the network for **agreeing with that early average**. When a label disagrees with what the network learned early, as with the 62 femurs that 90% of our runs get wrong, the network is no longer pushed hard to memorise it.

We use the paper's defaults (average weight 0.7, strength 3). Only the classification loss changes; the mask loss and the predictions are as before.

### 1.3 Checks done

| Check | Result |
|---|---|
| Unit tests: patch mask ratio exact; no leak under hidden squares (both models); loss counts only hidden, non-padding squares; pre-training changes only encoder and decoder weights and adds none; ELR term equals the paper's formula and is off at strength 0; options off by default | 6 new tests pass; 34 pass with the MaskGeo-Net, network and self-distillation tests |
| End-to-end on CPU, the four runs exactly as in `kaggle/runs.json` (2 folds, shortened) | All four train, predict, run the deletion test, and record their option (pre-training curve and settings, or the ELR loss part) |
| Without the options, against `main`: MaskGeo-Net and the backbone, 1 fold, 11 and 9 output files | Every prediction file byte-identical; only the per-epoch seconds differ |

---

## 2. Step 2: the launch guide

**Before you start:** merge [PR 46](https://github.com/nithoukhan1/hip_fractures_segmentation/pull/46). It carries Steps 57, 58 and 59, including this code. The runs must start from `main`.

Then, for **each** of the four runs:

1. Open a copy of your launcher notebook (`hipfx-launcher`, a copy of `kaggle/launcher.ipynb`).
2. **Inputs:** keep only `utopianstar/dataset` attached. FracAtlas is not needed for these runs, and an extra input can confuse the data finder.
3. **Settings:** GPU T4 × 2, Internet on.
4. In the first cell set `BRANCH = "main"` and `RUN` to one of the four names below.
5. Click **Save Version → Save & Run All (Commit)**. The four notebooks can run at the same time.

| RUN | What it is | Expected time |
|---|---|---|
| `A3_selfpretrain` | MaskGeo-Net with self-supervised pre-training | about 4 h 50 min |
| `S10_selfpretrain` | Backbone with the same pre-training | about 4 h 40 min |
| `A3_elr` | MaskGeo-Net with early-learning regularisation | about 2 h 40 min |
| `S10_elr` | Backbone with early-learning regularisation | about 2 h 35 min |

**What you should see in the log.**
- For the self-pretrain runs: lines `self-pretrain epoch 1/50 … mim_loss …` for each fold, with the loss falling from about 1.0. Then the usual `epoch 1/60` lines.
- For the ELR runs: the line `early-learning regularisation: beta 0.7, lambda 3.0`, and an `elr` column in each epoch line. It is negative, which is normal.

**When they finish:** put the four `results_<RUN>.zip` files and the notebooks in `results\_inbox\` (or `\filed\`) as usual and tell me. I file them, apply the pass rule of report 30, section 7, and report.

---

## 3. Step 3: the pass rule (unchanged, from report 30, section 7)

An arm passes stage 1 only if its MaskGeo-Net run meets **all four** conditions:
1. out-of-fold macro-F1 ≥ .850;
2. better than the original backbone (seed 2026), with p < .05 after Holm across the two arms and a positive difference;
3. at least +.010 above the backbone trained with the **same** recipe;
4. accuracy ≥ 88.4% and Dice (all fractures) ≥ .767.

A passing arm goes to stage 2: seeds 3026 and 4026 of both models with that recipe, then the rule of report 22. If neither arm passes, the method is final (hard stop).

---

## 4. Step 4: data augmentation. What fits our evidence

**What we already use** (`src/femurseg/torchdata.py`, every model):
- horizontal flip;
- scale 0.9–1.1, rotation ±10°, shift ±5%;
- brightness and contrast ±20%;
- gamma 80–120;
- mild noise or blur.

| Augmentation | Source | Fit with our evidence | Verdict |
|---|---|---|---|
| Stronger intensity augmentation (random shallow networks, global intensity) | Ouyang et al., *IEEE TMI* 2023 | **Already tried** in the Weak-Spot-Targeted Fracture Network (.817) and the multi-task YOLO; no gain | not again |
| Mixup, CutMix (blending two images and labels) | Zhang et al., ICLR 2018; Yun et al., ICCV 2019 | Blends two femurs' outlines, so MaskGeo-Net's geometry (height, area, position) becomes meaningless | rejected |
| Copy-paste of fracture regions to rare classes | Ghiasi et al., CVPR 2021 | A pasted fracture does not change displacement or angle, so the Garden or Evans grade would be wrong. It creates label noise, our main limit | rejected |
| Generated images of rare classes (diffusion) | many 2024–2026 | Grade correctness of generated femurs cannot be checked without a specialist | rejected for now |
| **X-ray artifact simulation**: grid or cable shadows, motion blur, overexposure | **OccuNet, *Radiology* 2026**, a citer of the base article: used for contrastive pre-training; sensitivity 97.5% on 1,766 pooled test patients | Fits the **outside-hospital** question (FracAtlas). It is unlikely to change out-of-fold macro-F1, because the 62 systematic errors are label limits | possible later, for robustness |
| **Random erasing** (blank a random rectangle) | Zhong et al., AAAI 2020 | A simple regulariser against memorisation; the mask target is kept, so the network learns to outline under occlusion. Same lever as early-learning regularisation | possible later |
| Test-time flip averaging | standard | Free at prediction time, but both models gain equally | not a method contribution |

**My recommendation.** Do not add an augmentation arm now. Every augmentation is a recipe, so it would again need both models (two more runs), and it targets the same memorisation lever as the ELR arm. If the ELR arm shows that slowing memorisation helps MaskGeo-Net more than the backbone, random erasing plus artifact simulation is the natural follow-up.

---

## 5. Step 5: open datasets related to our research

| Dataset | What it holds | Usable for us? |
|---|---|---|
| **HUSJA-UA** (ours) | 1,253 femurs, 5 fracture classes, masks | The only public hip set with Garden/Evans grades **and** masks |
| FracAtlas (*Scientific Data* 2023) | 4,083 musculoskeletal x-rays, 338 hip studies (63 fractured), masks, no grades | **Our external test.** Training on it would make the outside-hospital result worthless |
| **Hip-35** (*Scientific Data* 2026; Hugging Face `PuWang0/hip_joints`) | 35,000 **synthetic** hip radiographs in 35 pathology folders, generated by a diffusion model from 76 real images (not released) | Only as unlabelled pre-training images. Weak: 76 real sources means little true variety, and the article licence is CC BY-NC-ND (the dataset licence must be checked). Possible extension of the self-supervised arm if it shows a gain |
| Developmental dysplasia pelvic set (*Scientific Data* 2025) | Pelvic x-rays of **children** | Different anatomy (open growth plates); not suitable |
| Bath hip classification (Murphy et al., *Scientific Reports* 2022) | The paper used 3,659 hip radiographs | **Images not released.** The deposit holds only figure data |
| KAUH Jordan (Mohaidat et al., *J Imaging Inform Med* 2026, a citer) | 768 hip images, 3 classes | Release "promised"; not found public |
| Roboflow "hip-xray" | 83 images (osteoporosis, implant tags), CC BY 4.0 | Too small; no fracture grades |
| Mendeley "fractured vs non-fractured" (2026) | 580 mixed-bone images, CC BY 4.0 | No hip grades; mixed anatomy |
| GRAZPEDWRI-DX | 20,327 paediatric wrist x-rays with fracture boxes | **Already used** (fracture pre-training, report 19): no gain |
| RSNA ATLAS cards (Mayo Clinic, SNUH) | Large hip/pelvis cohorts | Descriptions of **private** data, not downloadable |

**Conclusion:** no open dataset adds graded hip fractures. HUSJA-UA's uniqueness is a strength worth stating in the paper. For unlabelled images, our own training x-rays are the cleanest source. That is what the self-supervised arm uses. Hip-35 is a possible extension only.

---

## 6. Step 6: the articles that cite the base article

**How.** Google Scholar refused automated reading of your link (robots rule), and this session cannot reach the OpenAlex index. I used the full check of 26 November (OpenAlex, 25 citing works; Springer listed 23), which matches your count of 25. I then re-read the useful ones for **methods, augmentation and data**. A web search for newer citers found no new title.

| Citing article | Data | Method / augmentation | What is useful for us |
|---|---|---|---|
| **OccuNet**, *Radiology* 2026 (femoral-neck fracture, 2,576 patients, 4 hospitals) | Private | Contrastive pre-training on each radiograph paired with an **artifact-augmented** copy (grid shadow, motion blur, overexposure), then a scale-adaptive detector. Sensitivity 97.5%, specificity 98.8%, AUC .99; helped radiologists | Strongest support that **self-supervised pre-training on in-domain radiographs** helps hip fracture AI, which is the idea of our self-pretrain arm. Artifact augmentation for the outside hospital (section 4) |
| Yang et al., *Scientific Reports* 2025 (Garden I–IV, 1,588 patients) | Private, AP + **lateral**, CT-confirmed | Detector then classifier; 89.6% for Garden I-II vs III-IV | Confirms what HUSJA-UA lacks: the lateral view and CT-confirmed labels (report 30, section 3) |
| Ahmed et al., *Eng Appl AI* 2026 | FracAtlas + upper-limb sets | MedSAM refines training masks; YOLO-seg | Mask refinement by a foundation model. Our Dice limit is annotation style, so refined masks would not match the test masks' style; not for now |
| Nie et al., TRFC-net, *QIMS* 2026 | 1,238 private | Crop, then Swin-T typing (AO A1/A2/A3); Grad-CAM; reader study | States that **no public trochanteric dataset exists**, which supports HUSJA-UA's value |
| Shen et al., *Front Med* 2026 | 976 private | YOLOv8 + average-pool downsampling; augmentation = flip + YOLO defaults (colour, translation, scale, mosaic) | Same augmentation family as ours; gain +1.2 mAP50 with no variance reported |
| Zhao et al., *J Imaging Inform Med* 2026 | 694 private | YOLOv8 + attention gating; repeated 5-fold | Attention module, which we have tried 7 ways |
| Mohaidat et al., *J Imaging Inform Med* 2026 | 768, KAUH Jordan | LoRA ViT features into XGBoost | Possible future public hip set (not released) |
| Reviews and meta-analyses (7), external validations of commercial tools (2), general fracture models on mixed public sets (7), one Vietnamese hip study, 2 unrelated | – | – | Cite as context; no data or method we lack |

**What the citers tell us:**
1. Nobody has built on HUSJA-UA yet. Our paper would be the first.
2. Every strong hip result comes from **larger private data with lateral views or CT labels**, not from a cleverer network. That matches our headroom analysis.
3. The one transferable method idea is **in-domain self-supervised pre-training** (OccuNet), and that is in this round.

---

## 7. Files

- Code: `src/femurseg/selfpretrain.py`, `src/femurseg/elr.py`, `scripts/train_net.py` (options `--selfpretrain-epochs`, `--elr`)
- Tests: `tests/test_last_round.py`, `tests/smoke_train_last_round.py`
- Launcher: `kaggle/runs.json` (four new entries, additions only)

## 8. Sources

- Liu S et al. Early-learning regularization prevents memorization of noisy labels. NeurIPS 2020. https://arxiv.org/abs/2007.00151
- Woo S et al. ConvNeXt V2. CVPR 2023. https://arxiv.org/abs/2301.00808 ; Tian K et al. SparK. ICLR 2023; He K et al. Masked autoencoders. CVPR 2022.
- OccuNet: Improving recognition performance and reader efficiency for femoral-neck fracture detection on pelvic or hip radiographs using AI. Radiology 2026;320(3). https://pubs.rsna.org/doi/10.1148/radiol.253931
- Hip-35: Hip joint image quality screening based on the Diffusion Mamba model. Scientific Data 2026;13:1293. https://pmc.ncbi.nlm.nih.gov/articles/PMC13558698/
- A dataset for quality evaluation of pelvic X-ray and diagnosis of developmental dysplasia of the hip. Scientific Data 2025. https://www.nature.com/articles/s41597-025-05146-x
- Murphy EA et al. Machine learning outperforms clinical experts in classification of hip fractures. Sci Rep 2022; data deposit https://researchdata.bath.ac.uk/1011/
- Roboflow hip-xray https://universe.roboflow.com/modzie-work/hip-xray/dataset/1 ; Mendeley fractured vs non-fractured https://data.mendeley.com/datasets/cd6jjsxz44/4
- Shen et al. Front Med 2026. https://www.frontiersin.org/journals/medicine/articles/10.3389/fmed.2026.1759383/full
- Yang et al. Sci Rep 2025. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12708817/
- Ouyang C et al. Causality-inspired single-source domain generalization. IEEE TMI 2023; Zhong Z et al. Random erasing. AAAI 2020; Ghiasi G et al. Copy-paste. CVPR 2021; Yun S et al. CutMix. ICCV 2019.
- Earlier citer check: `/mnt/project-files/research/01_prior_use_and_sota_review.md` (26 November 2026).
