# Report 42: results of the new encoders (Swin-Base, MambaVision), and what a completely new idea could be

**Date:** 13 December 2026 · **Step:** 70
**Your message (13:42):** the two runs `A3_swinb` and `A3_mambavision` are finished and in `results\_inbox\filed\`. Earlier (16:38, 12 December): "if it doesnt work then we might use a complete new idea".
**Pass rule:** report 41, section 3. It was fixed before the runs and is applied here unchanged.

---

## 0. The short answer

1. **Both new encoders fail the pass rule.**
   - **Swin-Base** (the larger transformer): macro-F1 **.808**, which is lower than the ConvNeXt backbone (.825) and lower than MaskGeo-Net on ConvNeXt (.838).
   - **MambaVision-Tiny** (Mamba): macro-F1 **.786**. It is **significantly worse** than both the backbone (p = .015) and MaskGeo-Net (p < .001).
2. **The architecture direction is now closed**, as agreed in report 41. MaskGeo-Net on ConvNeXt is still the best of all **60 five-fold runs** we have made (rank 1 on out-of-fold macro-F1).
3. **Why it failed is the same reason as before.**
   - The bigger encoders still learn the training labels by heart: the class loss is close to zero in the last epoch.
   - They still get the same hard femurs wrong. Of the 62 hardest femurs, Swin-Base gets 5 right and MambaVision gets 4.
   - Meanwhile they make more new mistakes: 132 and 152 errors, against 116 for MaskGeo-Net.
4. **Completely new ideas** (section 4). I checked the latest literature (2025-2026) and measured one new idea on our saved predictions before suggesting it.
   - **Selective prediction** means a model that refers its least certain femurs to a radiologist. It has **no room here**. The networks are **confidently** wrong on the hard femurs: 40 of the 62 hardest femurs are among the 80% of femurs the model is most sure about.
   - **No new public hip x-ray fracture dataset exists.** An index of 59 open musculoskeletal datasets lists none besides FracAtlas.
   - The 2026 literature says the same thing we measured: fine-grained fracture classification is **limited by how much experts disagree on the labels**, not by the network.
5. **Recommendation: Option A.** This is a data-centric paper: "How far can fine-grained hip fracture classification go on HUSJA-UA? A 60-model benchmark with a label-ceiling analysis, external validation and explainability", with MaskGeo-Net as the best model.
   - **If a clinician can give about 2 hours** to re-read the 148 disputed femurs, add **Option B**. It is the only option that attacks the cause, and it makes Option A much stronger.
   - A decision card is posted.

---

## 1. The two runs against the pass rule

Out of fold, 1,043 femurs, seed 2026. The ConvNeXt backbone is `S10_m0_convnext_unet` (.825). MaskGeo-Net on ConvNeXt is `A3_geometry` (.838). p-values come from the paired randomisation test per x-ray. Holm is across the 2 encoders, as fixed in report 41.

| # | Criterion | Needed | MaskGeo-Net on Swin-Base | MaskGeo-Net on MambaVision-Tiny |
|---|---|---|---|---|
| 1 | Macro-F1 | ≥ .850 | .808 · **fails** | .786 · **fails** |
| 2 | Better than the backbone, p < .05 after Holm | better, significant | −.017 (p = .21) · **fails** | −.039 (p = .015, **significantly worse**) · **fails** |
| 3 | Gain over MaskGeo-Net on ConvNeXt | ≥ +.010 | −.029 (p = .038 unadjusted) · **fails** | −.051 (p < .001, **significantly worse**) · **fails** |
| 4 | Accuracy and Dice | ≥ 88.4% and ≥ .767 | 87.3% · **fails**; Dice .778 · met | 85.4% · **fails**; Dice .756 · **fails** |

**Verdict:** neither encoder passes stage 1. So the stage-2 runs (`S10_swinb`, `S10_mambavision`) are not needed and will not be launched. MaskGeo-Net stays on ConvNeXt.

**Reported beside the rule** (not used to judge it):

| Measure | Swin-Base | MambaVision-Tiny | MaskGeo-Net on ConvNeXt | Backbone |
|---|---|---|---|---|
| Test set, ensemble of 5 fold models, macro-F1 | **.815** | .790 | .786 | .779 |
| Test set, ensemble, accuracy | **87.1%** | 84.8% | 85.7% | 86.7% |
| Out-of-fold Dice (all fractured femurs) | **.778** | .756 | .777 | .777 |
| Training minutes per fold (T4) | 132 | 59 | 47 | 45 |

- Swin-Base's test-set macro-F1 (.815) is the 5th highest of the 60 runs. It is **not** significantly above the backbone (p = .31) or MaskGeo-Net (p = .38), with 210 femurs.
- The out-of-fold set is 5 times larger and points the other way (.808 against .825). So this is chance on a small test set, not a real gain.
- The test set was fixed in advance as "reported beside, not judged" for exactly this reason.

Files: `results/analysis/P_new_encoders/stats.md` (all intervals and paired tests), `results/analysis/P_new_encoders/anatomy.md`, and register lines 83 and 84 in `results/EXPERIMENTS.md`.

---

## 2. What the bigger encoders changed, and what they did not

Out of fold, seed 2026, decision at each run's own threshold (`results/analysis/P_new_encoders/anatomy.md`):

| Model | Macro-F1 | Errors | Missed / false alarms | Wrong location | Wrong grade, right family | Class loss, last epoch | Hardest femurs right (of 62) |
|---|---|---|---|---|---|---|---|
| **MaskGeo-Net on ConvNeXt-Tiny** | **.838** | **116** | 13 / 10 | **33** | **60** | .0007 | 0 |
| Backbone ConvNeXt U-Net | .825 | 121 | 19 / 3 | 34 | 65 | .0016 | 0 |
| MaskGeo-Net on Swin-Base | .808 | 132 | 13 / 10 | 40 | 69 | .0060 | 5 |
| MaskGeo-Net on MambaVision-Tiny | .786 | 152 | 27 / 10 | 43 | 72 | .0184 | 4 |

In plain words:

1. **A bigger or different encoder did not fix the grade errors.** Wrong grades within the right family (for example Evans stable against unstable) went **up**, from 60 to 69 and 72. These are the distinctions on which experts disagree most.
2. **The hard femurs stay hard.** The 62 "hardest femurs" are those wrong in at least 90% of our 38 strong earlier runs (report 30).
   - The new encoders get only 4 to 5 of them right.
   - Against MaskGeo-Net on ConvNeXt, Swin-Base fixes 31 femurs but gets 47 others wrong. MambaVision fixes 29 but gets 65 others wrong.
   - A different encoder only reshuffles which borderline femurs are wrong.
3. **The labels are still memorised.** The class loss in the last epoch is close to zero for every model. So the networks fit the given labels, including the disputed ones, whatever their architecture.
4. **Mamba was the weakest.** It missed twice as many fractures (27 against 13). This agrees with the 2025 benchmarks, where convolutional networks equal or beat Mamba models on medical images (report 40, section 4.2).

**What this closes.** MaskGeo-Net has now been tried on 4 encoder families:

| Encoder | Family | Macro-F1 |
|---|---|---|
| ConvNeXt-Tiny | convolutional | .838 |
| SegFormer-B2 | efficient transformer | .791 (report 34) |
| Swin-Base | large transformer | .808 |
| MambaVision-Tiny | Mamba | .786 |

ConvNeXt is the best, and all the others are lower. Together with the earlier foundation-model encoders (DINOv3 .760, RAD-DINO .784, report 17), the architecture question is answered.

---

## 3. Where we stand after 60 five-fold runs

- **Every strong run lands between about .80 and .84**, whatever was changed: architecture, loss, pre-training, extra data, resolution, epochs or ensembling.
- **MaskGeo-Net is first of 60** on out-of-fold macro-F1 (.838). It is also better than the backbone on every mean (three seeds: .829 against .822), but **not significantly**.
- **The ceiling is in the labels, and the newest literature agrees:**
  - A 2026 review in *Injury* (35 studies) concludes that "classification accuracy is bounded by the instability of the reference standards", with expert kappa only .49 to .65 for orthopaedic classification systems (Colorado Villegas 2026).
  - A 2026 single-centre study re-read its own proximal femur labels. Two specialists agreed on fracture presence almost perfectly (kappa .99), but only moderately on the subtype (kappa .72). Its best network reached a balanced accuracy of only .395 on the three subtypes (Poroh et al. 2026).
  - Studies that report high fine-grained accuracy use coarser classes or much more data. For example, Xu et al. 2026 used 25,908 hips in 8 broad categories and reached macro-F1 .907 internally and .873 externally.
  - Garden grading falls from 93% to 79% at an external hospital even with 10,010 images (Han et al. 2026, report 40).

---

## 4. Completely new ideas, checked

For each idea: what it is, whether it attacks the real cause (the disputed labels), what the evidence says, and the odds of a **significant win over the backbone on HUSJA-UA**, which is your requirement.

### 4.1 Selective prediction: a model that knows when to refer the case

- **Idea.** The model keeps its most certain femurs and refers the rest to a radiologist. It is then judged on the femurs it keeps, for example macro-F1 with 80% kept. This is an active 2025-2026 topic (for example trust-aware rejection in medical image diagnosis, AAAI 2026).
- **Pre-check on our saved predictions** (`scripts/selective_check.py`, `results/analysis/P_selective_check/selective.md`). Lower AURC means a better ranking of errors.

  | Confidence score | MaskGeo-Net AURC | Backbone AURC | Best possible |
  |---|---|---|---|
  | Highest class probability | .0346 | .0349 | .0065 / .0071 |
  | Three-seed mean probability (deep ensemble) | .0313 | **.0285** | |
  | Learned error predictor | .0365 | .0355 | |

- **Result: no room.**
  - Every confidence score is about 5 times worse than the best possible ranking.
  - **40 of the 62 hardest femurs are among the 80% the model is most sure about.** The model cannot flag them, because it has learned the opposite label with confidence.
  - The backbone's deep ensemble is already as good as anything MaskGeo-Net offers.
- **Odds of a significant win: about 1 in 30.** I do not recommend it.

### 4.2 More data from public hip x-ray datasets

- **Idea.** Pre-train or co-train on other hip fracture x-rays.
- **Check.** I looked at an index of 59 open musculoskeletal datasets (Salnus, 2026). It has **no open plain-x-ray hip fracture dataset except FracAtlas**, which has 148 hips and which we already use as the external test. The 2026 hip papers use private data (for example Shen et al. 2026: 976 images, "not public"). PENGWIN is open but it is CT, not x-ray. Our earlier wrist-fracture pre-training already failed (report 19).
- **Not feasible** without new data access.

### 4.3 Language-guided classification (class descriptions as extra supervision)

- **Idea.** Pair each class with its written definition (for example "Garden III: complete fracture, partially displaced") and align image and text features with a medical vision-language encoder (MedSigLIP or BiomedCLIP). A 2026 paediatric study found an image-text model better than an image-only one (Wang et al. 2026).
- **Against it:**
  - That study had 4 classes defined by clear geometry and no comparison with a strong convolutional baseline.
  - Our foundation-model encoders were all **significantly lower** than ConvNeXt (DINOv3 .760, RAD-DINO .784).
  - The text adds no new information about the disputed femurs.
- **Odds: about 1 in 50.**

### 4.4 A lightweight model (efficiency claim)

- **Idea.** A small, fast network that is "as good as" the backbone with far fewer parameters, judged by a non-inferiority test.
- **Against it:**
  - It changes the claim from "better" to "as good and cheaper", so it does not meet your "outperform" requirement.
  - Our smaller filed models are clearly lower (DenseNet-121 .802, EfficientNet-B4 .755).
- **Odds of a non-inferiority result: about 1 in 10.**

### 4.5 Option B: a clinician re-reads the disputed femurs (attacks the cause)

- **Idea.** An orthopaedic surgeon or radiologist, blinded to the label and to the models, re-reads the **148 disputed femurs**: every femur that MaskGeo-Net or the backbone gets wrong (seed 2026). These include all 62 hardest femurs. We then:
  1. measure the label agreement on HUSJA-UA (a new, publishable number, like Poroh 2026);
  2. re-score every one of the 60 models on the adjudicated labels;
  3. optionally retrain with the corrected labels.
- **Why it is the strongest new idea:**
  - It is the only one that changes *what the labels say*, not *how the network fits them*.
  - If MaskGeo-Net's "errors" are often label errors, its real margin over the backbone grows.
- **Cost:** about 2 hours of one clinician (about 45 seconds per femur), with a simple form that I can prepare.
- **Odds of a significant win after re-reading: about 1 in 5.** It also makes Option A stronger whatever the outcome.
- **Limit:** you said there is no clinician access. A single reader is acceptable for this purpose if stated honestly. Two readers would be better.

### 4.6 Option A: a data-centric benchmark paper (recommended)

- **Idea.** Change the research question from "a new network beats the backbone" to **"how far can fine-grained hip fracture classification go on this public dataset, and why does it stop there?"** This paper type is published, for example Poroh et al. 2026 and the *Injury* 2026 review. The contributions, all already measured:
  1. **The first full benchmark on HUSJA-UA:** 60 five-fold runs on one protocol, three seeds of the main models, the base article's method reproduced, and the base article's own metrics.
  2. **A label-ceiling analysis:**
     - 62 femurs wrong in at least 90% of 38 strong runs;
     - the 38-network vote stops at .844;
     - the perfect-outline test caps segmentation-driven gains;
     - memorisation by epoch 40;
     - the confidently wrong femurs (section 4.1).
  3. **MaskGeo-Net as the best model:**
     - first of 60;
     - better than the backbone on every mean, but not significantly;
     - significantly better than the base article's reproduced method (report 23);
     - its explainability (the deletion and oracle tests);
     - its external result on FracAtlas, where its head beats its own backbone (report 34).
  4. **External validation on FracAtlas** and **explainability**, as your paper requirements ask.
- **What it does not claim:** a significant win of MaskGeo-Net over the backbone. That claim is not supported by the data, and reviewers would find it.
- **Odds of acceptance in a Q3 or Q4 journal: good (my estimate about 3 in 4).** For example *Journal of Imaging Informatics in Medicine*, *BMC Medical Imaging* or *Diagnostics*. This needs no new runs; only the figure run already planned (Grad-CAM).

---

## 5. Recommendation

| Option | Attacks the cause? | New runs | Odds of a significant win over the backbone | My view |
|---|---|---|---|---|
| **A. Data-centric benchmark paper, MaskGeo-Net as best model** | describes it | none | not claimed | **recommended** |
| **B. Clinician re-reads 148 femurs, then A** | **yes** | none or 2 | about 1 in 5 | **recommended if a clinician can give about 2 hours** |
| Selective prediction | no | 1 | about 1 in 30 | not recommended (no room, measured) |
| Language-guided classification | no | 2 | about 1 in 50 | not recommended |
| Lightweight model | no | 2 | changes the claim | not recommended |

**Next step:** your choice on the decision card. With A, I start the manuscript outline and the figure run. With B, I first prepare a blinded re-reading form for the 148 femurs: images, an empty grade box, no label shown.

---

## 6. Files

- `results/A3_swinb/`, `results/A3_mambavision/` (filed, with notes); register lines 83 and 84.
- `results/analysis/P_new_encoders/`:
  - `stats.md`, `stats.json`: intervals, the 4 paired comparisons, and Holm across the 4 pairs;
  - `anatomy.md`: error types, hardest femurs, time and memory.
- `results/analysis/P_selective_check/selective.md`: the selective-prediction pre-check.
- `scripts/new_encoder_check.py`, `scripts/selective_check.py` (new); `scripts/all_runs_table.py` (two rows; 60 five-fold runs).
- `PROGRESS_LOG.md` (Step 70), `PROJECT_TRACKER.md`, `GLOSSARY.md`.

---

## 7. References

- Colorado Villegas M. Artificial intelligence in fracture detection and classification in trauma and orthopaedics: bridging the gap between experimental performance and clinical applicability. *Injury* 2026;58(2):113976. doi:10.1016/j.injury.2026.113976
- Poroh M, Buzea CG, Forna N, et al. Deep learning for proximal femoral fracture radiographs under archive-label uncertainty: a duplicate-controlled single-center study. *Medical Sciences* 2026;14(7). doi:10.3390/medsci14070741
- Xu S, Guo C, Xu Q, et al. Multicenter deep learning for multi-abnormality screening on hip radiographs: development, external validation, and assisted reader study. *Journal of Advanced Research* 2026;90:931-943. doi:10.1016/j.jare.2026.04.013
- Mohaidat ZM, Amin M, Khasawneh R, et al. AI-based hip fracture classification from pelvic X-ray images using a hybrid PEFT-ViT and XGBoost model. *Journal of Imaging Informatics in Medicine* 2026. doi:10.1007/s10278-026-02395-z
- Wang W, Canavese F, Tang S, et al. Development and validation of a multimodal deep learning model for the radiographic classification of pediatric femoral neck fractures. *Orthopaedics & Traumatology: Surgery & Research* 2026:104789. doi:10.1016/j.otsr.2026.104789
- Shen Z, Wang Y, Chen Y, et al. Improved YOLOv8 with average pooling downsampling for detection and classification of intertrochanteric femoral fractures in X-ray images. *Frontiers in Medicine* 2026;13:1759383. doi:10.3389/fmed.2026.1759383
- Liu Y, Yibulayimu S, Zhu G, et al. Automatic pelvic fracture segmentation: a deep learning approach and benchmark dataset (PENGWIN). *Frontiers in Medicine* 2025. doi:10.3389/fmed.2025.1511487
- DEGRE: dynamic gating ensembles for trust-aware rejection in medical image diagnostics. *AAAI* 2026.
- Salnus. Open MSK imaging datasets, a verified index (59 datasets). salnus.com/datasets, accessed 13 December 2026.
- Hatamizadeh A, Kautz J. MambaVision: a hybrid Mamba-transformer vision backbone. *CVPR* 2025.
- Liu Z, et al. Swin Transformer: hierarchical vision transformer using shifted windows. *ICCV* 2021.
