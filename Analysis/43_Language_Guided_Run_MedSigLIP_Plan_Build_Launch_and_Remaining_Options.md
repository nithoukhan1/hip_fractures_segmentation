# Report 43: the language-guided run (MedSigLIP with written class definitions): plan, pass rule, build, launch, and the options that remain

**Date:** 19 December 2026 · **Step:** 71
**Your message (15:13):** "lets run it and test it. what other ideas or options we have?" You picked the language-guided model run on the decision card of report 42.
**Pass rule:** section 3. It is fixed now, before any run, and will be applied unchanged.

---

## 0. The short answer

1. **Built and tested.** Two runs are ready on the launcher:
   - `A3_text`: **MaskGeo-Net with a text-matching class head.** The class decision is made by comparing the image features with MedSigLIP's embeddings of written definitions of the six classes (for example "displaced femoral neck fracture, Garden type III or IV").
   - `S12_medsiglip`: **the plain MedSigLIP image classifier**, the fair image-only baseline for a MedSigLIP-based method.
2. **All checks pass** (section 5):
   - 9 new unit tests;
   - a CPU end-to-end run of both launcher entries;
   - the same with the older transformers version 4.57;
   - MaskGeo-Net and the ConvNeXt U-Net trained by the old and new code give byte-identical outputs (34 of 34 files).
3. **You need to do three one-time steps first**, because MedSigLIP is gated by Google (section 4.1). Accept the terms on Hugging Face, create a token, and add it to Kaggle as a secret named `HF_TOKEN`. Without it, the run stops in the first minute with "NO MODEL ACCESS" and trains nothing.
4. **The pass rule** is the same bar as for the new encoders (macro-F1 ≥ .850, significantly better than the backbone, at least +.010 over MaskGeo-Net, accuracy and Dice kept). It adds one criterion: the text head must also beat the plain MedSigLIP classifier.
5. **My honest odds: about 1 in 50**, unchanged from report 42. The written definitions add no new information about the femurs whose labels are disputed.
6. **Other options** (section 7): there are 9 in all, with odds. The best remain A (a benchmark and label-ceiling paper) and B (a clinician re-reads the 148 disputed femurs). The newest literature (December 2026) again points to label quality, not network design, as the limit.

---

## 1. What the two runs are, in plain words

### 1.1 MaskGeo-Net with a text-matching head (`A3_text`)

- **What stays the same:** everything in MaskGeo-Net. The ConvNeXt encoder, the segmentation decoder, the region and geometry features, the loss, the size (768 × 512), 60 epochs and seed 2026.
- **What changes: only the last layer that picks the class.**
  - Before: an ordinary linear layer gives six scores.
  - Now: the features are projected into MedSigLIP's text space. Each class score is the similarity (cosine) between the image and that class's **written definition**, times a learned scale, plus a small per-class bias.
- **The written definitions.** There are three radiology-style phrasings per class, averaged. They are listed in `src/femurseg/textguide.py`. They follow the Garden and Evans definitions used by the base article's labels:
  - no fracture;
  - non-displaced neck fracture (Garden I-II);
  - displaced neck fracture (Garden III-IV);
  - stable trochanteric fracture (Evans I-II);
  - unstable trochanteric fracture (Evans III-V);
  - subtrochanteric fracture.
- **The idea behind it.** Classes that are close in meaning, such as the two Garden groups, start with related "prototypes". The network is therefore pushed to treat a Garden II-versus-III mistake as a small error, not as an error as large as fracture-versus-no-fracture. This is the "language prior".
- **The text embeddings are computed once** at the start of the run, from MedSigLIP's text encoder, and are then fixed. Only the projection, the scale and the bias are learned. This adds about 2 million parameters to MaskGeo-Net's 32 million.

### 1.2 The plain MedSigLIP image classifier (`S12_medsiglip`)

- MedSigLIP's own image encoder, its attention-pooling head and one new linear layer for the six classes, at its native 448 × 448 size.
- **Why it is needed:** if the text-head model wins, a reviewer will ask whether the gain came from the language or simply from MedSigLIP. This baseline answers that.
- **Partly frozen, by necessity.** The MedSigLIP image encoder has 400 million parameters. A full fine-tune of a smaller model (RAD-DINO, 86 million) already took about 7 hours. So only the last 2 of its 27 blocks, its final normalisation, its pooling head and the new layer are trained, at a quarter of the learning rate for the encoder parts. That is 46 million trainable parameters. Training only the last blocks is a common way of adapting such a large model when time is limited.

---

## 2. MedSigLIP facts that matter here

| Fact | Value | Why it matters |
|---|---|---|
| What it is | Google's medical vision-language encoder (2025), SigLIP-400M design, image and text towers of about 400M parameters each | the strongest open medical image-text encoder |
| Input | 448 × 448 images, 64 text tokens | our x-rays are resized for the classifier; the text head uses MaskGeo-Net's own 768 × 512 input |
| Training data | chest x-ray, skin, eye, pathology, CT and MRI slices, and knee x-rays | **no hip and no fracture x-rays**, so the image encoder has never seen our task |
| Its own fracture result | chest x-ray "fracture" zero-shot AUC .708 (model card) | fracture is one of its weakest findings |
| Access | gated: accept the Health AI Developer Foundations terms on Hugging Face (approval is immediate) | needs your one-time steps (section 4.1) |
| Licence | Health AI Developer Foundations terms | weights are downloaded by the run and not copied into the repository |

**Why I still expect little (odds about 1 in 50):**
- Our earlier foundation-model encoders were all significantly lower than ConvNeXt: DINOv3 .760 and RAD-DINO .784.
- The text definitions describe the classes as textbooks do. They add nothing about the 62 hardest femurs, which are hard because experts would disagree on them.
- The one study that found an image-text model better (Wang et al. 2026, children's femoral neck fractures) had four classes defined by clear geometry and no strong convolutional baseline.

---

## 3. The pass rule (fixed now, before any run)

### Stage 1: MaskGeo-Net with the text head (`A3_text`)

Out of fold, seed 2026. **All five criteria must hold:**

| # | Criterion | Number needed |
|---|---|---|
| 1 | Macro-F1 | ≥ **.850** |
| 2 | Significantly better than the ConvNeXt backbone (`S10_m0_convnext_unet`, .825) | randomisation test per x-ray, p < **.05** |
| 3 | Gain over MaskGeo-Net as filed (`A3_geometry`, .838) | ≥ **+.010** |
| 4 | Accuracy and Dice | ≥ **88.4%** and ≥ **.767** |
| 5 | Better than the plain MedSigLIP classifier (`S12_medsiglip`) | higher macro-F1 |

- **No Holm adjustment** this time, because only one model is being tried. The plain MedSigLIP classifier is a baseline, not a second try.
- **If the plain MedSigLIP classifier alone reaches criteria 1 to 4,** I will report it plainly. It would be a strong foundation-model baseline, not our method, and we would discuss what it means for the paper.
- **If `A3_text` fails:** the language-guided idea stops. MaskGeo-Net as filed stays the proposed model, and we go back to the options in section 7.

### Stage 2: only if stage 1 passes

1. **The fairness control.** Build and run the ConvNeXt backbone with the same text head. MaskGeo-Net with the text head must be at least **+.010** above it. Otherwise the gain belongs to the text head, not to MaskGeo-Net.
2. **Two more seeds** (3026 and 4026). The final claim needs significance against the seed-matched backbone **in at least 2 of the 3 seeds**, as for every earlier claim.

### Reported beside the rule but not used to judge it

- The test set (210 femurs).
- Garden I-II recall.
- The mask-class disagreement count.
- The oracle test and the deletion test.
- The learned scale of the text head.
- Training time.

---

## 4. How to launch

### 4.1 Your one-time steps (MedSigLIP is gated)

Please do these yourself. Accepting the terms is a legal agreement in your name, so I cannot do it for you.

1. **Accept the terms.** Sign in at huggingface.co and open `google/medsiglip-448`. Click to accept the **Health AI Developer Foundations** terms. Access is granted immediately.
2. **Create a token.** On Hugging Face, go to Settings → Access Tokens → **Create new token**. Choose the type **Read**, give it any name (for example `kaggle-medsiglip`), and copy the token.
3. **Add it to Kaggle.** In your launcher notebook, open **Add-ons → Secrets → Add secret**:
   - label: `HF_TOKEN` (exactly this);
   - value: the token.
   Then make sure its switch is **on (attached)** for this notebook. Each new copy of the notebook needs the switch turned on again.

### 4.2 Launch the two runs

1. Merge [PR 51](https://github.com/nithoukhan1/hip_fractures_segmentation/pull/51) into `main`. It holds report 42 and this build.
2. Open a copy of your launcher notebook (`hipfx-launcher`). In the first cell, set `BRANCH = "main"` and `RUN = "A3_text"`.
3. Attach only `utopianstar/dataset`.
4. Settings: **GPU T4 × 2**, **Internet on**, and the `HF_TOKEN` secret switched on.
5. Click **Save Version → Save & Run All (Commit)**. It runs in the background for **about 2.5 hours**.
6. Open a second copy and do the same with `RUN = "S12_medsiglip"`, **about 5.5 hours**. The two can run at the same time.

**Check the first 10 minutes of each log:**

- **Good sign:** the line `Hugging Face access ok: google/medsiglip-448` and then the usual pre-flight line with a micro-batch and minutes per fold.
- **Problem:** a banner **"NO MODEL ACCESS: nothing was trained."** It means the token is missing, not switched on, or the terms were not accepted. The banner repeats the three steps above. Fix it and save a new version. No GPU time is lost.
- `S12_medsiglip`: if the log says more than about 150 minutes per fold, tell me. The time guard would then skip fold 4 (it only starts a fold that can finish inside 11 hours).

**When they finish:** put `results_A3_text.zip`, `results_S12_medsiglip.zip` and the two notebooks in `results\_inbox\` and tell me. I will file them, apply the rule above and report.

---

## 5. Checks done before launch

| Check | Result |
|---|---|
| Text head formula, gradients and parameter names | pass |
| MaskGeo-Net with the text head: identical to MaskGeo-Net apart from the class layer (same seed) | pass |
| Text embeddings: averaged per class, unit length, cached once per run and reused by the folds | pass |
| MedSigLIP classifier: only the last 2 blocks, final norm and heads are trainable; the slow learning-rate group is used | pass |
| Full MedSigLIP image configuration builds without download: 27 blocks, about 429M parameters | pass |
| Normalisation: ImageNet input is mapped to MedSigLIP's (mid-grey becomes 0) | pass |
| Launcher: the access check stops the run with a clear message when the token or the terms are missing | pass (4 cases) |
| CPU end-to-end run of both launcher entries (2 epochs, 2 folds, no downloads) | both train, predict and write every output file, including the oracle and deletion tests |
| The same with transformers 4.57 (the Kaggle version is not known; the newer 5.x changed one class) | pass (unit tests and end-to-end) |
| MaskGeo-Net and the ConvNeXt U-Net trained by the old and new code | 34 of 34 output files identical (training curves apart from the timing column) |
| Related older unit tests | pass |

**Speed check** (one CPU training step, 2 images):

| Network | Size | Seconds |
|---|---|---|
| MaskGeo-Net | 768 × 512 | 2.6 |
| MaskGeo-Net with the text head | 768 × 512 | 2.7 |
| ConvNeXt classifier | 768 × 512 | 1.6 |
| MedSigLIP classifier (last 2 blocks trained) | 448 × 448 | 5.1 |

**Not checkable here:** the real MedSigLIP weights. This session cannot reach Hugging Face. The run checks access itself before anything else.

---

## 6. Files

- `src/femurseg/textguide.py` (new):
  - the written class definitions;
  - the text-embedding step, with its cache;
  - the text head;
  - the MedSigLIP classifier.
- `src/femurseg/slg.py`: a new MaskGeo-Net variant with the text head (`A3T`). The other variants are unchanged.
- `src/femurseg/nets.py`: `cls:medsiglip_448` builds the MedSigLIP classifier.
- `kaggle/run.py`: the model-access check (`hf_token` field), with the "NO MODEL ACCESS" stop and the three-step help text.
- `kaggle/runs.json`: `A3_text`, `S12_medsiglip`.
- `tests/test_textguide.py` (9 tests) and `tests/smoke_train_textguide.py` (CPU end-to-end of both entries).

---

## 7. Every option that remains, with odds

This is the full list after 60 five-fold runs and this build, updated with the literature to 19 December 2026. "Odds" means my estimate of a **significant win of our proposed model over the ConvNeXt backbone on HUSJA-UA**, which is your paper requirement. Where an option changes the claim, this is said.

| # | Option | What it is | New runs | Odds | My view |
|---|---|---|---|---|---|
| 1 | **A. Benchmark and label-ceiling paper** | 60-model benchmark, label-ceiling analysis, MaskGeo-Net as best model, FracAtlas, explainability | none (figure run only) | not claimed; acceptance in Q3 or Q4 about 3 in 4 | **recommended** |
| 2 | **B. Clinician re-reads the 148 disputed femurs, then A** | blinded re-read; measure label agreement; re-score all models | none or 2 | **about 1 in 5** | **recommended if a clinician can give about 2 hours** |
| 3 | Language-guided run (this report) | text-matching class head | 2 (ready) | about 1 in 50 | your choice; running |
| 4 | Ensemble as the method | MaskGeo-Net seeds plus backbone plus SegFormer, averaged or stacked | none (saved predictions) | about 1 in 15 for significance; weak novelty | possible add-on to A, not a main claim |
| 5 | Lightweight model | as good as the backbone with far fewer parameters | 2 | non-inferiority about 1 in 10; changes the claim | not recommended |
| 6 | Synthetic images (diffusion) | generate extra rare-class x-rays | 2 to 3, long | about 1 in 30 | not recommended |
| 7 | Automatic label cleaning | let the network flag and down-weight suspect labels, no clinician | 1 to 2 | about 1 in 40 | not recommended (early-learning regularisation already failed, report 32) |
| 8 | Test-time augmentation | average predictions over flipped and shifted copies | 1 | about 1 in 40 | not recommended (no gain in a December 2026 hip study) |
| 9 | Selective prediction | refer uncertain femurs to a radiologist | 1 | about 1 in 30 | not recommended (no room, measured in report 42) |
| 10 | Vision-language chat model as reader (MedGemma) | ask a large model to grade the x-ray | 1 | about 1 in 100 | not recommended |
| 11 | Coarser, treatment-level task | neck versus trochanteric, displaced versus not | none | no headroom (location errors 33 against 34); changes the claim | not recommended |

**What the newest literature adds** (PubMed, December 2026):

- **Kurt and Katılmış 2026** (*Journal of Imaging Informatics in Medicine*, 14 December) tested a stacking ensemble of three networks with test-time augmentation on 745 hip radiographs, with Holm-corrected tests.
  - The ensemble's advantage was **not consistent**.
  - Test-time augmentation gave **no significant gain**.
  - Neck fracture sensitivity stayed at 43-48%.
  - This is the same pattern as our results, and it is why options 4 and 8 are rated low.
- **Colorado Villegas 2026** (*Injury* review, 8 December): classification accuracy is "bounded by the instability of the reference standards"; experts agree only at kappa .49-.65.
- **Audisio et al. 2026** (*Injury*): even for a coarse 3-class task, two expert groups agreed at kappa .81. They call validating the labels "searching for the ground truth" before any AI work. This supports option B.
- **Poroh et al. 2026** (*Medical Sciences*): a blinded second reader agreed at kappa .72 on subtypes; balanced accuracy of all networks was only .395.

**Bottom line.** Options 3 to 11 change how the network fits the labels. Only option 2 changes what the labels say. If this run fails, my recommendation stays **A**, with **B** if a clinician can help.

---

## 8. References

- Sellergren A, Kazemzadeh S, Jaroensri T, et al. MedGemma technical report (MedSigLIP section). arXiv:2507.05201, 2025. Model card: developers.google.com/health-ai-developer-foundations/medsiglip/model-card; huggingface.co/google/medsiglip-448.
- Zhai X, Mustafa B, Kolesnikov A, Beyer L. Sigmoid loss for language image pre-training (SigLIP). *ICCV* 2023.
- Kurt M, Katılmış Z. A stacking-based ensemble deep learning framework for hip fracture detection and anatomical classification in pelvic radiographs: a three-task evaluation. *Journal of Imaging Informatics in Medicine* 2026. doi:10.1007/s10278-026-02638-z
- Colorado Villegas M. Artificial intelligence in fracture detection and classification in trauma and orthopaedics: bridging the gap between experimental performance and clinical applicability. *Injury* 2026;58(2):113976. doi:10.1016/j.injury.2026.113976
- Audisio A, Zhu T, Joeris A, et al. Pilot validation study for a large image database of proximal femur fracture anteroposterior radiographs: searching for the ground truth. *Injury* 2026;57(3):113056. doi:10.1016/j.injury.2026.113056
- Poroh M, Buzea CG, Forna N, et al. Deep learning for proximal femoral fracture radiographs under archive-label uncertainty: a duplicate-controlled single-center study. *Medical Sciences* 2026;14(7). doi:10.3390/medsci14070741
- Wang W, Canavese F, Tang S, et al. Development and validation of a multimodal deep learning model for the radiographic classification of pediatric femoral neck fractures. *Orthopaedics & Traumatology: Surgery & Research* 2026:104789. doi:10.1016/j.otsr.2026.104789
- Xu S, Guo C, Xu Q, et al. Multicenter deep learning for multi-abnormality screening on hip radiographs. *Journal of Advanced Research* 2026;90:931-943. doi:10.1016/j.jare.2026.04.013
