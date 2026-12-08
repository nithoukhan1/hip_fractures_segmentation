# Report 24: the complete briefing and defence guide for the paper

**Date:** 2026-12-08 · **Step:** 52 · **Asked by you:** the article names and full titles; a checklist of what is done and what remains until the manuscript is complete; and a full, plain-language explanation of the idea, its novelty, the contributions, the model and every change to it, the framework, the implementation and experiments, the task, the dataset and the 5-fold cross-validation, the baselines, the metrics, seeds and evaluation, the visualisations, and the comparison with the other models and the base article. You need it to understand every term, to present the work to your supervisor, and to defend it at submission.

**How to use it.**
- To present the work to your supervisor, use sections 1, 3, 8, 9, 10 and 16. They cover the summary, the checklist, the idea, the contributions, the model and the results.
- To defend it against a reviewer, use sections 18 and 19 (limitations, and 20 likely questions with answers).
- Every term is defined the first time it is used, and again in the glossary (section 20).
- Every number comes from a filed run or analysis folder, named in `backticks` so it can be traced. `GLOSSARY.md` maps folder names to full names.

**Sources:**
- `Analysis/01` (base article and dataset), `Analysis/20` (full review), `Analysis/21` (article blueprint), `Analysis/22` (evaluation rule) and `Analysis/23` (results of the paper runs);
- the code (`src/femurseg/slg.py`, `scripts/train_net.py`, `src/femurseg/torchdata.py`) and `splits/README.md`;
- a literature re-check made today (section 8.3).

**One correction made while writing this report.** Three earlier reports (`Analysis/20`, `21` and `23`) described the folds as "by patient". This is wrong. The dataset does not release patient identifiers, so our folds are grouped **by x-ray**: both femurs of one radiograph always stay in the same fold. The three reports are corrected in this step. Section 6 explains what this means and how the paper states it.

---

## 1. The work in one page (for your supervisor)

1. **Problem.** A hip fracture must be found, located and graded on an x-ray. The location and grade decide between fixing the bone with screws or a nail and replacing the hip joint. The base article (González et al. 2025, *Insights into Imaging*) released the HUSJA-UA dataset: hip x-rays with a polygon around each fracture and one of six classes per femur. It used YOLOv8-seg, which predicts the outline and the class side by side. In their method the class is **not** decided from the outlined region.
2. **Our idea.** One network first outlines the fracture. It then decides the class from two things it reads off its **own** outline:
   - the image features inside that outline ("look where the fracture is");
   - eight measurements of the outline: its size, position, height, width, orientation and confidence ("measure the fracture").

   We showed on the dataset that these measurements carry the grade. The outline's height separates the Garden grades of neck fractures, its area separates the Evans grades of pertrochanteric fractures, and its vertical position gives the location.
3. **The proposed model.** Working name "SLG-Net with region geometry"; recommended article name **MaskGeo-Net** (section 2). It is a ConvNeXt U-Net, a standard segmentation network, plus two small new parts: region pooling and region geometry. The new parts add about 0.02 million parameters, under 0.1% of the network.
4. **How it was tested.**
   - **Data protocol.** Five-fold cross-validation on 1,043 femurs, so every femur is predicted once by a model that never saw it. The released test set of 210 femurs is used for confirmation only.
   - **Comparisons.** Ten baselines, all retrained by us the same way, including the article's own YOLOv8-seg. Three seeds of our model.
   - **Rule fixed in advance.** A written evaluation rule, committed before the final runs, decides which sentences the paper may write.
   - **Further tests.** An explainability test that removes the predicted region, and a test on FracAtlas, a dataset from another hospital.
5. **Main results.**
   - Out of fold over three seeds: macro-F1 **.829 ± .009**, 6-class accuracy **88.4% ± 0.6**, fracture AUC **.996**.
   - Significantly better than the article's method (+.08 to +.09 macro-F1, +4.5 to +5.7 accuracy points) and than **5 of 10** baselines on macro-F1 and **7 of 10** on accuracy.
   - Level with the two strongest networks, SegFormer-B2 and its own backbone, the ConvNeXt U-Net.
   - When the predicted region is blurred away, **71–76%** of correct fracture decisions are lost. Blurring an equal region elsewhere loses about 1%. That is 22–27 points more than the backbone (p < .001).
   - On FracAtlas the model keeps a specificity of **.82** at the threshold it learned on HUSJA-UA, against .57 for the backbone.
   - On the released test set: 86.7% accuracy per single model and 87.6% as a three-seed ensemble, against the article's 86.19%.
6. **What kind of paper this is.** A standard novel-method paper with honest results. It has a clear method, significant gains over the published method and several standard networks, and parity with the strongest networks. It also has a strong, testable explainability result and an external test. This fits a Q3/Q4 journal. It is not a "beats everything" paper, and it should not be written as one.

---

## 2. The article name and the complete title

### 2.1 Why the name must change
"SLG-Net" is already used: Fan, Hu and Hu, *SLG-Net: Small-Large-Global feature-based multilevel feature extraction network for ultrasound image segmentation*, IEEE Access 2025. "SMG-Net" is also used (crack segmentation, 2025). A name already in the literature confuses readers and reviewers and should be avoided.

### 2.2 How the candidates were checked
Each name was searched on the web and on PubMed on 2026-12-08, as written and in its common spellings (with and without the hyphen). A name was rejected if a published network or paper already uses it, or if it is easily confused with one.

| Name | Meaning | Check result | Verdict |
|---|---|---|---|
| **MaskGeo-Net** | Mask-Geometry Network | No paper, network or software found | **Recommended** |
| GeoGrade-Net | Geometry Grading Network | No paper; "GeoGrade" is a tool in the Nuke video-effects software | Usable, second choice |
| FracGeo-Net | Fracture Geometry Network | No network; "FracGeo" appears in petroleum fracture-geology work | Usable, noisier in searches |
| OGG-Net | Outline-Guided Grading Network | Very close to OGGN (a 2021 neural network paper) | Weak |
| RegGeo-Net | Region-Geometry Network | Taken: RegGeoNet, point clouds, *International Journal of Computer Vision* 2022 | Rejected |
| MGG-Net | Mask-Geometry Grading Network | Taken: MGGN, few-shot learning | Rejected |
| FRAG-Net | Fracture Region And Geometry | Taken: FragNet, writer identification | Rejected |
| FRG-Net | Fracture Region-Geometry | Too close to FGR-Net (fundus image quality, 2024) | Rejected |

### 2.3 Why MaskGeo-Net is the recommendation
1. **It says what the method does.** It decides from the **mask** (the predicted outline) and its **geometry** (the measurements).
2. **It names both parts the ablation showed are needed.** Geometry without region pooling is ignored by the network (section 15.4).
3. **It points at the explainability result.** The decision comes from the mask, which the deletion test proves.
4. **It does not say "grading".** Our six classes mix location (neck, pertrochanteric, subtrochanteric) with displacement grade, so "classification" is the accurate word, and the name avoids promising "grading" only.

### 2.4 Complete titles

**Recommended name, three title styles** (journals in this field usually prefer the first or second):

1. **"MaskGeo-Net: mask-guided region and geometry features for explainable femoral fracture classification and segmentation on radiographs"** *(recommended: it says the method, the task, the image type and the explainability)*
2. "MaskGeo-Net: classifying hip fractures from the region and geometry of the predicted fracture mask on radiographs"
3. "Deciding fracture type from the predicted fracture region: MaskGeo-Net for explainable hip fracture segmentation and classification"

**If you choose another name:**
- GeoGrade-Net: "GeoGrade-Net: geometry-aware, segmentation-guided classification of proximal femoral fractures on radiographs"
- FracGeo-Net: "FracGeo-Net: fracture-region geometry for explainable hip fracture classification and segmentation on radiographs"
- Outline-Guided Grading Network: "An outline-guided grading network for explainable classification and segmentation of hip fractures on radiographs"

**Before submission** the chosen name is searched again on IEEE Xplore, Scopus and Google Scholar, because new papers appear every week (our tools reach the web and PubMed, not Scopus).

---

## 3. Checklist: what is done, and what remains until the manuscript is complete

### 3.1 Done (26 Nov – 8 Dec 2026)

| # | Stage | What was done | Where it is written |
|---|---|---|---|
| 1 | Base article | Read page by page; every method detail, number and limitation extracted | `Analysis/01` |
| 2 | Dataset analysis | Format decoded; class counts; missing validation split found; test outlines 35–40% smaller than training outlines (annotation shift); outline shape carries the grade | `Analysis/01`, `EDA/` |
| 3 | Literature | No other paper uses HUSJA-UA (checked 2026-11-26); competing hip-fracture work listed | `Analysis/02`, `research/` |
| 4 | Idea and plan | Segment, then locate and grade from the segmented region | `Analysis/03`, `Analysis/04` |
| 5 | Data splits | 5 folds grouped by x-ray, stratified by class, with a fingerprint check on Kaggle | `splits/` |
| 6 | Baselines | Ten baselines retrained the same way, including the article's YOLOv8-seg; its accuracy reproduced | `results/S01…S10`, `Analysis/05` |
| 7 | Method built | Code, unit tests, fold-0 development with rules fixed in advance, code frozen (tag `A-v1-frozen`) | `src/femurseg/slg.py`, `Analysis/06` |
| 8 | Ablation chain | Seven models, each adding one part, 5 folds each | `Analysis/09`, `results/A2…A6` |
| 9 | Explainability tests | Oracle outline, region deletion with control, risk–coverage, geometry consistency, calibration | `Analysis/09`, `results/analysis/` |
| 10 | Alternative methods | Eleven further methods tried; none beat the backbone; kept as a record and as evidence of thoroughness | `Analysis/11`–`19` |
| 11 | Full review | Our models already beat the article on AUC and accuracy; the plan for a standard method paper | `Analysis/20` |
| 12 | Article blueprint | Story, method, contributions, novelty check, article outline, journals, limitations | `Analysis/21` |
| 13 | Evaluation rule | Fixed and committed before the final runs | `Analysis/22` |
| 14 | Paper runs | Two more seeds, the ablation without region pooling, a second SegFormer-B2 seed, FracAtlas; all filed | `results/A3_geometry_s3026` etc. |
| 15 | Statistics and verdicts | Every comparison by the fixed rule; seed ensemble; deletion; FracAtlas table | `Analysis/23`, `results/analysis/P_*` |
| 16 | Name check | Eight names checked; MaskGeo-Net recommended | this report, section 2 |
| 17 | This briefing | Full explanation and defence guide | this report |

**No more training runs are needed for the paper.**

### 3.2 Remaining until the manuscript is complete

| # | Work | Who | Time | Needs |
|---|---|---|---|---|
| 1 | **Choose the name** (section 2) | you | – | – |
| 2 | Two small analyses from the saved files, no training: the geometry-consistency test on the proposed model, and per-class results with confusion matrices for every model | Claude | half a day | – |
| 3 | **Tables 1–7** and supplementary tables 1–5 (listed in `Analysis/21` section 13) | Claude | 1 day | name |
| 4 | **Figures 1–8** (section 17): architecture, the eight measurements, comparison bars, outline-size shift, per-class recall, overlays, deletion test, geometry by grade | Claude | 1–2 days | name |
| 5 | Optional Grad-CAM picture for the supplement | Claude | half a day | – |
| 6 | **Manuscript draft**, in this order: Methods, Results, Materials, Introduction, Related work, Discussion, Limitations, Conclusion, Abstract | Claude drafts, you edit | 3–4 days | figures, tables |
| 7 | **Reporting checklist** CLAIM 2024 (the standard checklist for AI in medical imaging) | Claude fills, you check | half a day | draft |
| 8 | Literature search repeated on Scopus and IEEE Xplore, and the name re-checked | you (library access) | 1–2 h | – |
| 9 | Journal choice, quartile checked in Clarivate JCR, author guidelines applied (word limit, figure count, reference style) | you choose, Claude formats | half a day | your library access |
| 10 | References entered into Zotero in the journal's style | you or Claude | half a day | – |
| 11 | **Supervisor review** and revisions | you and your supervisor | – | full draft |
| 12 | Code release: a tagged version of the public repository, and the data and code availability statements | you create the tag (tags need your account) | 15 min | – |
| 13 | Cover letter, highlights, graphical abstract if the journal asks for them | Claude | half a day | journal chosen |
| 14 | Submission | you | – | everything above |

**Realistic total:** about 8–10 working days from the name choice to a complete draft ready for your supervisor, then the supervisor's review time.

---

## 4. The task: what exactly the model does

### 4.1 Three tasks in medical image analysis
- **Classification:** one label for a whole image, for example "fracture" or "no fracture", or one of six classes.
- **Detection:** finding where an object is, usually as a box.
- **Segmentation:** marking, pixel by pixel, which pixels belong to the object. The result is a **mask** (an image of 0s and 1s), and its border is the **outline**.

### 4.2 Our task is segmentation and classification together, in one network
For every femur crop (one hip, one image), the network gives three outputs:
1. a **fracture probability map**: for every pixel, the probability that it belongs to the fracture. Pixels with probability of at least 0.5 form the predicted fracture **mask**;
2. a **6-class decision**: no fracture; femoral neck Garden I-II; femoral neck Garden III-IV; pertrochanteric Evans I-II; pertrochanteric Evans III-V; subtrochanteric;
3. a **fracture probability**: 1 minus the probability of "no fracture". It is used for the fracture / no fracture decision and the AUC.

A network trained for two tasks at once is called **multi-task**. The base article's YOLOv8-seg is also multi-task (it predicts outlines and classes), and so are several of our baselines. **What is new is how the two tasks are linked** (section 8): in our model the class is decided from the predicted outline itself.

### 4.3 What the six classes mean (needed to defend the geometry)
- **Location** comes from where the fracture line is on the upper femur:
  - **neck** (between the femoral head and the trochanters);
  - **pertrochanteric** (through the trochanter region);
  - **subtrochanteric** (just below the trochanters).
- **Garden classification** (neck fractures):
  - I and II are non-displaced: the bone pieces are still aligned;
  - III and IV are displaced.

  The dataset joins them into I-II and III-IV. On the x-ray, a displaced neck fracture usually spreads over a **taller** region.
- **Evans classification** (pertrochanteric fractures):
  - I-II are stable;
  - III-V are unstable, with more fragments or a broken medial wall.

  An unstable fracture usually covers a **larger** region.
- **Subtrochanteric** fractures are not graded in this dataset.

**Why this matters clinically:**
- A non-displaced neck fracture is usually fixed with screws; a displaced one in an older patient usually gets a hip replacement.
- A stable pertrochanteric fracture can take a sliding hip screw; an unstable one usually needs an intramedullary nail.

So the class changes the operation. This is the motivation for grading from the fracture region itself.

---

## 5. The datasets

### 5.1 HUSJA-UA (training and main evaluation)
- **Source:** Hospital Universitario de San Juan de Alicante (Spain), 2010–2021. Released on IEEE DataPort by the base article's authors under CC BY 4.0. The images come from five x-ray devices of three vendors.
- **Annotation:** two radiologists, with 3 and 20 years' experience, drew a polygon around each fracture and gave its location and grade. **Only the test images** were also reviewed by a committee that added a third, musculoskeletal radiologist.
- **Pre-processing done by the authors:** each femur was found by a detector, cropped with a 100% margin, resized to 1024 × 1536 pixels, and stored as an 8-bit grey image. Areas outside the original x-ray are black.
- **What we received:**

| Class | Training set (femurs) | Released test set (femurs) |
|---|---|---|
| No fracture | 363 | 65 |
| Neck, Garden I-II | 57 | 16 |
| Neck, Garden III-IV | 254 | 41 |
| Pertrochanteric, Evans I-II | 134 | 34 |
| Pertrochanteric, Evans III-V | 199 | 42 |
| Subtrochanteric | 36 | 12 |
| **Total** | **1,043 femurs from 701 x-rays** | **210 femurs from 146 x-rays** |

- **Important facts we found (and the paper will state):**
  1. The authors' **validation split (201 femurs) was not released**: the `val/` folder is empty. Others reported the same on IEEE DataPort.
  2. **No patient identifiers** are released, only femur and x-ray numbers.
  3. The **test outlines of neck fractures are 35–40% smaller** than the training ones (median 29.8 k vs 46.0 k pixels for Garden I-II), very likely because only the test set was committee-reviewed. Every model trained on the training outlines therefore draws "too large" outlines on the test set, which caps the test Dice of every model, the article's own method included.
  4. The classes are **imbalanced**: Garden I-II (57) and subtrochanteric (36) are rare, so one test femur moves their per-class recall by 6–8 points.
  5. 398 x-rays show a fractured femur and the healthy other side, so most "no fracture" femurs are the healthy side of a fractured patient.

### 5.2 FracAtlas (external test only)
- A public fracture dataset from other hospitals (Abedeen et al., figshare). We cut out **148 hips** (23 fractured, 125 healthy) with a crop rule that matches the HUSJA-UA crops (`Analysis/11` section 8.4).
- **No FracAtlas image is used for training or for choosing anything.** Each model is used exactly as trained on HUSJA-UA, with its HUSJA-UA threshold. This is called a **zero-shot external test**.
- FracAtlas has no Garden or Evans grades, so only fracture / no fracture and the outline are tested.

---

## 6. Why 5-fold cross-validation, and what replaces the missing validation set

### 6.1 What a validation set is for
Data is usually split three ways:
- the **training set**, which the network learns from;
- the **validation set**, which is used to choose settings: when to stop, which threshold, which design;
- the **test set**, which is used once at the end.

If settings are chosen on the test set, the test result is too optimistic. That is called **leakage**.

### 6.2 Our problem
The authors' validation set was not released. We could carve a new validation set of about 200 femurs out of the 1,043 training femurs. But a single set of 200 femurs is noisy: Garden I-II would have about 11 femurs, so one femur would change its recall by 9 points.

### 6.3 Our solution: 5-fold cross-validation
1. The 1,043 training femurs are divided into **5 folds** of 208–209 femurs each (`splits/folds_v1.csv`, made once with seed 2026).
2. Five models are trained. Model k learns from the other four folds and predicts fold k, which it never saw.
3. Together the five models give **one prediction for each of the 1,043 femurs** from a model that never saw that femur. These are the **out-of-fold predictions**. They act as a validation set five times larger than one held-out set, and every femur is used.
4. The **fracture threshold** is chosen on these 1,043 out-of-fold predictions, never on the test set. It is the cut-off on the fracture probability that maximises **Youden's index** (sensitivity + specificity − 1); ties go to the higher sensitivity.
5. Each of the five fold models also predicts the **released test set**. The test results are reported in two ways:
   - "one model": the mean of the five fold models' results, comparable with the article's single model;
   - the "ensemble": the five models' probabilities averaged.
6. No early stopping on any held-out data. Every model trains for a fixed 60 epochs and the final weights are kept. So no choice depends on the fold it predicts.

### 6.4 How the folds were built
- **Grouped by x-ray:** both femurs of one radiograph are always in the same fold. Otherwise the healthy side of a patient could be in training while the fractured side is being tested.
- **Stratified by class:** every fold has about the same share of each class. For example, Garden I-II has 11–12 femurs per fold and subtrochanteric 7–8.
- **Duplicate merged:** the one pixel-identical image pair we found is kept in one fold.
- **Fingerprint:** a checksum of the file names, classes and pixel hashes is recomputed on Kaggle at every run, so the Kaggle copy of the data is proven identical to ours.

### 6.5 The limitation and the honest wording
Because patient identifiers are not released, two **different** x-rays of the **same patient** (for example, before and after surgery, or a follow-up) could fall into different folds. That can make the out-of-fold numbers slightly optimistic. Three facts limit it:
1. it affects all eleven models equally, so the **comparisons** between models are fair;
2. the **released test set** was split by patient by the authors, so test results are free of it;
3. our out-of-fold accuracy (88–89%) is close to our test accuracy (86–88%), so there is no sign of a large leak.

**Wording for the paper:** "Folds were grouped by radiograph and stratified by class; patient identifiers are not released, so folds could not be grouped by patient. The released test set, split by patient by the dataset authors, was used only for confirmation."

### 6.6 What we will NOT do (and why it is right)
- We will not report the test set as our main result, because it is small (210 femurs; one femur is 0.5 accuracy points) and because its outlines differ in style (section 5.1, point 3).
- We will not choose anything on the test set.

---

## 7. The base article, and what we keep from it

**González G, Galant J, Salinas JM, et al. Classification and segmentation of hip fractures in x-rays: highlighting fracture regions for interpretable diagnosis. *Insights into Imaging* 2025;16:86. doi 10.1186/s13244-025-01958-y.**

| Item | What they did |
|---|---|
| Model | YOLOv8-seg (Ultralytics), a real-time instance-segmentation network: for each object it predicts a box, an outline and a class side by side |
| How the class is decided | The class of the most confident predicted instance; "fracture" if any instance is found |
| Search | 3 model sizes × 4 image sizes × 6 seeds = 72 runs; final model small at 1024 px, the seed with the best validation accuracy |
| Classifier baselines | VGG16, DenseNet121, InceptionV3, ResNet50V2, EfficientNet-B4 (TensorFlow) |
| Test results (final model) | Fracture AUC .981; 6-class accuracy **86.19%** (181 of 210); Dice .77 |
| Test results (mean of 6 seeds, small, 1024 px) | AUC .986; accuracy 84.4% ± 2.5 |
| Not reported | YOLO hyper-parameters, augmentations, confidence threshold; how missed fractures enter the Dice |

**Gaps we address:**
1. The class is not decided from the fracture region.
2. A single selected run is reported, with no cross-validation and no paired statistics.
3. The rare classes (Garden I-II, subtrochanteric) are the weakest, as the authors themselves note.
4. Their "interpretable diagnosis" shows the outline next to the class but does not test whether the class depends on the outline.

**What we keep:** the same six classes, the same released test set, the article's three metrics (AUC, 6-class accuracy, Dice), and their method retrained exactly as described, as one of our baselines.

---

## 8. The idea and its novelty

### 8.1 The intuition (how a radiologist reads it)
A radiologist does not grade a hip fracture from the whole picture. They look **at the fracture**: how far the pieces moved, how tall the gap is, how many fragments there are, and where on the femur it lies. Our idea is to make the network do the same, and to make that step visible and testable.

### 8.2 The evidence that made us choose it (from our dataset analysis, before any model)
With the released outlines alone, without any image content:
- the outline's **height** separates Garden I-II from III-IV with an AUC of .81 (training) and .84 (test);
- the outline's **area** separates Evans I-II from III-V with an AUC of .80 and .75;
- the outline's **vertical position** (centroid height) alone gives the right location for 80% of test femurs.

We also found that 15 of the article's 29 test errors are a wrong grade at the right location. So the grade is the weak spot, and the outline's shape carries grade information. **If the network measures its own outline, it gets this information directly.**

### 8.3 What is new, and what is not (literature checked 2026-12-07, re-checked 2026-12-08)

| Work | Uses the predicted mask's region for the class? | Uses the mask's geometry in the network? |
|---|---|---|
| González et al. 2025, *Insights into Imaging* (base article, HUSJA-UA) | No: the class comes from YOLO's class branch beside the mask | No |
| Yang et al. 2025, *Scientific Reports* (Garden grading, CT-confirmed labels) | No: box crop, then classifiers | No |
| Xing et al. 2024, *Injury* (neck fracture detection and Garden) | No: detector crop + DenseNet-121; segmentation only to visualise | No |
| Akbarian et al. 2024, *Acta Orthopaedica* (AO-OTA hip classes) | No: whole image | No |
| Jiménez-Sánchez et al. 2022, *Medical Image Analysis* (AO classes) | No: curriculum learning on whole images | No |
| Han et al. 2026, *Frontiers in Medicine* (neck fracture Garden I–IV, four hospitals; found in today's re-check) | No: YOLOv10 boxes with an EfficientNetV2 feature module; no masks | No |
| BiLoG-Net, arXiv 2026 (breast masses, benign or malignant) | **Yes**, soft pooling under the predicted map | No |
| Multi-task chest CT, arXiv 2023 | No: shared encoder only | No |

**Not new, and the paper says so:**
- networks that segment and classify at once;
- pooling features under a predicted mask (BiLoG-Net does a soft version for breast masses);
- shape features in radiomics pipelines. There they are hand-computed after segmentation and fed to a separate classifier, not computed inside the network.

**New, as far as our search shows:**
1. **A hip-fracture network that decides the class from its own predicted fracture region and from differentiable measurements of that region, trained end to end.** "Differentiable" means the measurements are computed with smooth formulas from the probability map, so training can adjust the outline to make the measurements more useful. The grading error therefore also teaches the segmentation.
2. **Measurements chosen from the dataset's evidence, not tuned.** Height for Garden, area for Evans, centroid for location: a radiological intuition turned into network inputs, chosen before any model was trained.
3. **A counterfactual explainability test** (region deletion against a matched control region), run on our model and on the backbone and compared with paired statistics. Most fracture papers show only heat maps, which show where a network looks but not whether the decision depends on it.
4. **The first independent study of HUSJA-UA.** It includes 5-fold cross-validation, the article's method retrained, ten baselines, three seeds, a rule fixed before the final runs, and an external test.

### 8.4 How strong the novelty is (say this honestly to your supervisor)
It is an **incremental architectural novelty with a strong evaluation**, which is the normal level for Q3/Q4 journals. It is not a new learning paradigm. Its strength comes from three things together: a simple, motivated design; a careful and honest comparison; and proof that the decision really uses the predicted region.

---

## 9. The contributions (as the paper will list them)

1. **Method.** MaskGeo-Net: a segmentation-guided classification network for hip fractures. It classifies from the image features inside its own predicted fracture region and from eight differentiable geometric measurements of that region, trained end to end with the segmentation, for about 0.02 million extra parameters.
2. **Benchmark.** The first cross-validated benchmark on HUSJA-UA:
   - the article's YOLOv8-seg retrained, plus nine more baselines (three YOLO segmenters, three image classifiers, four segmentation networks);
   - the article's metrics plus macro-F1, kappa, sensitivity, specificity and per-class results;
   - paired statistics with Holm correction, and three seeds under a rule fixed in advance.
3. **Evidence of what the decision uses.** Region deletion against a matched control, the oracle outline and risk–coverage tests show that the class comes from the segmented fracture. The model depends on the region 22–27 points more than a standard multi-task network.
4. **Generalisation and dataset insight.**
   - A zero-shot test on FracAtlas, where the model keeps its decision threshold better than its backbone.
   - The finding that the test outlines are 35–40% smaller than the training outlines, which caps the test Dice of every model and explains why no model reaches the article's Dice of .77.

---

## 10. The model and the full framework

### 10.1 The backbone we start from: the ConvNeXt U-Net
- **ConvNeXt-Tiny** is a modern convolutional network (2022). It is the **encoder**: it turns the x-ray into **features**, which are maps of numbers that respond to edges, bone borders, fracture lines and so on, at four scales (1/4, 1/8, 1/16 and 1/32 of the image size). It starts from weights pretrained on ImageNet-22k, a large set of natural photographs; this is called **transfer learning**.
- **U-Net decoder:** the standard way to turn encoder features back into a full-size probability map, with skip connections that bring back fine detail.
- **Classification head:** the average of the deepest (1/32) features over the whole image, followed by one linear layer to the six classes.
- This network, **segmentation and classification sharing one encoder**, is our strongest baseline, and the proposed model is built on it. We first showed that adding the segmentation task alone already helps: +.042 macro-F1 over the same encoder used as a plain classifier (Holm p .022).

### 10.2 The changes we made (what makes it MaskGeo-Net)

```
x-ray of one hip (input 512 wide x 768 tall)
        |
  ConvNeXt-Tiny encoder (pretrained)  --------------------------------------------.
        |  features at 1/4, 1/8, 1/16, 1/32                                         |
        v                                                                           |
  U-Net decoder --> fracture probability map m  (mask = pixels with m >= 0.5)      |
        |                                                                           |
        |---> (NEW 1) region pooling: average of the 1/32 features INSIDE m, x q ---+--> r   (768 numbers)
        |---> (NEW 2) region geometry: 8 measurements of m --> small layer ---------+--> e_g (64 numbers)
                                                                                    |
  global context: average of ALL 1/32 features -----------------------------------> c   (768 numbers)
                                                                                    |
                                 (CHANGED 3) one linear layer on [c, r, e_g] --> 6 class probabilities
  Training only: (NEW 4) teacher forcing for 30 epochs; (NEW 5) end-to-end gradients through r and e_g
```

**Change 1: region pooling ("look where the fracture is").**
- *Plain words:* the deepest features are averaged only over the pixels the network itself marked as fracture, so the decision is made from the fracture, not from the whole image.
- *Exactly:*
  1. The probability map m is averaged down to the 1/32 feature grid.
  2. The 1/32 features are averaged with m as the weights and then normalised, giving 768 numbers.
  3. The result is multiplied by the **mask confidence q**, the mean of the 500 highest pixel probabilities of m.
- *Why q:* if no fracture is outlined, q is close to 0 and the region summary is close to 0, so the head knows there is nothing to look at.
- *Design choice:* pooling at the 1/32 scale only. It was chosen on fold 0 by a rule fixed in advance: +.052 macro-F1 over pooling at 1/16 and 1/32, confirmed with a second seed (+.056).

**Change 2: region geometry ("measure the fracture").**
- *Plain words:* eight numbers describe the predicted outline: how sure the network is, how big the region is, where it lies, how tall and wide it is, and which way it leans.
- *Exactly:* all eight are computed from the soft map m (not the thresholded mask), so they are smooth and training can pass through them. Coordinates are scaled to 0–1.

| # | Measurement | Formula (in words) | What it tells |
|---|---|---|---|
| 1 | Confidence q | mean of the 500 highest pixel probabilities | is there a fracture at all |
| 2 | Mean probability | probability-weighted mean of the probabilities | how clear-cut the outline is |
| 3 | Area | log₁₀ of the summed probability as a share of the image (scaled) | **Evans grade** (larger = unstable) |
| 4 | Centroid height | probability-weighted mean of the row positions | **location** (neck high, subtrochanteric low) |
| 5 | Centroid side | probability-weighted mean of the column positions | position across the femur |
| 6 | Height | 4 × the weighted standard deviation along the rows (full axis of the equivalent ellipse) | **Garden grade** (taller = displaced) |
| 7 | Width | 4 × the weighted standard deviation along the columns | spread across the bone |
| 8 | Orientation | weighted correlation of row and column positions | which way the fracture runs |

These 8 numbers go through one small layer with a GELU activation, which turns them into 64 numbers (e_g) that the head can combine with the image features.

**Change 3: the classification head reads three things together.**
- One linear layer (1,600 → 6) reads the whole-image summary c, the inside-the-outline summary r and the measurements e_g, with dropout 0.2 during training.
- *Why linear:* a single layer keeps the decision simple and easy to inspect, and adds almost no parameters.

**Change 4: teacher forcing (training only).**
- *Plain words:* at the start of training the predicted outline is still poor, so the head would learn from bad measurements. For each femur, the head is sometimes given the **true** outline instead, with a probability that falls from 1 to 0 over the first 30 of the 60 epochs. It is like training wheels that are slowly removed.
- Prediction always uses the network's own outline. Development on fold 0 showed only a small effect (+.008), below the rule's threshold for removing it, so it stayed.

**Change 5: end-to-end training (training only).**
- *Plain words:* the classification error also flows back into the outline, so the outline learns to cover what matters for the class.
- Development on fold 0: blocking this flow changed macro-F1 by +.019, below the .02 the rule required to change the default, so end-to-end training stayed.

**Losses.**
- For the outline: **binary cross-entropy + Dice loss**, with weight 1, on every femur; healthy femurs are taught an empty map.
- For the class: **cross-entropy**.
- The two are added and trained together.

**Size.** 31.95 million parameters against 31.93 million for the ConvNeXt U-Net (+0.02 million). Training and prediction take the same time (about 45 minutes per fold on one T4 GPU).

### 10.3 What we tried and dropped (reported as "extensions examined")
The first design (the full SLG-Net) had three more parts. Each **lowered** out-of-fold macro-F1 slightly, so the paper reports them as negative results:
1. a location-then-grade **hierarchy** (decide fracture, then location, then grade, combined by the chain rule): .823;
2. a **shared grade trunk** for both locations: .820;
3. **logit adjustment** to push the rare classes: .806.

The proposed model scored .838 on the same seed. Reporting what did not work is a strength in review: it shows the final design was not cherry-picked from untested ideas.

### 10.4 The framework end to end (the pipeline as the paper will show it)
1. **Input:** one femur crop from the dataset, resized to 512 × 768 pixels.
2. **Augmentation (training only):**
   - horizontal flip;
   - small affine transform (scale 0.9–1.1, rotation ±10°, shift ±5%);
   - brightness and contrast, gamma;
   - mild noise or blur.

   There is no vertical flip, because anatomy has an up and a down.
3. **Network:** encoder → decoder → outline → region pooling + geometry + global context → class.
4. **Outputs:** fracture map and mask, six class probabilities, fracture probability.
5. **Decision:** fracture if the fracture probability is at or above the out-of-fold Youden threshold. If so, the class is the most probable of the five fracture classes.
6. **Evaluation:** out-of-fold metrics on 1,043 femurs (primary), released test set (confirmation), FracAtlas (external).
7. **Explainability:** the outline itself, plus the deletion, oracle and risk–coverage tests (section 17).

---

## 11. Implementation (how it was built and run)

| Item | Setting |
|---|---|
| Language and libraries | Python, PyTorch, `timm` (ConvNeXt weights), `segmentation_models_pytorch` 0.6.0 (decoders and segmentation baselines), Albumentations (augmentation), Ultralytics 8.4.219 (YOLO baselines), scikit-learn and SciPy (statistics) |
| Code | Public repository `github.com/nithoukhan1/hip_fractures_segmentation`; the model in `src/femurseg/slg.py`, training in `scripts/train_net.py`, statistics in `scripts/run_stats.py` |
| Input size | 512 × 768 pixels (half of the released 1024 × 1536) |
| Optimiser | AdamW, learning rate 2 × 10⁻⁴, weight decay 0.05, 2 warm-up epochs then cosine decay |
| Training length | 60 epochs, final weights, batch 16, mixed precision (fp16) |
| Seeds | base seeds 2026, 3026 and 4026 (the fold number is added), chosen so that no seed-and-fold pair repeats |
| Hardware | Kaggle, two NVIDIA T4 GPUs (16 GB each), two folds trained at a time; Save Version runs in the background |
| Time | about 2.5 hours per 5-fold run of the proposed model |
| Same recipe | every non-YOLO baseline uses exactly the same input size, augmentations, optimiser, epochs and threshold rule; the YOLO baselines use the article's protocol (100 epochs, Ultralytics defaults) |
| Reproducibility | code frozen at the tag `A-v1-frozen` before the final runs; today's code was shown to give byte-identical per-femur outputs on a synthetic dataset; 164 unit tests; every run filed with its configuration, commit and run time (`results/EXPERIMENTS.md`, 64 runs) |

---

## 12. The experiments, in the order they were done

| Stage | Question | Runs | Outcome |
|---|---|---|---|
| 1. Baselines | How do the article's method and nine standard networks do under one protocol? | 10 five-fold runs | Article's accuracy reproduced (84.6% vs 84.4%); its Dice not (.741 vs .761); the ConvNeXt U-Net strongest |
| 2. Does segmentation help? | Is the multi-task network better than the same encoder as a classifier? | comparison of two baselines | Yes: +.042 macro-F1 (Holm p .022) |
| 3. Development on fold 0 | Teacher forcing? End-to-end? Pooling scale? | 3 questions, rules fixed in advance, two seeds where it mattered | Keep teacher forcing and end-to-end; pool at 1/32 only |
| 4. Freeze | – | tag `A-v1-frozen` | No further changes |
| 5. Ablation chain | What does each part add? | 5 five-fold runs + the 2 baselines | The geometry model is best (.838); pooling alone does not help; the hierarchy parts do not help |
| 6. Explainability | Does the decision depend on the region? | oracle and deletion tests inside the runs | Yes, strongly |
| 7. Eleven alternative methods | Can anything beat the backbone by a large margin? | 11 methods, about 20 runs | No; all tie or fall below (`Analysis/11`–`19`) |
| 8. Evaluation rule | Which sentences may the paper write? | written and committed first | `Analysis/22` |
| 9. Paper runs | Is the result stable across seeds? Is the geometry needed without pooling? Is SegFormer-B2 stable? Does it transfer? | 2 seeds, 1 ablation, 1 SegFormer seed, 1 FracAtlas test | Section 15 |

---

## 13. The baselines (what each one is and why it is there)

| # | Baseline | Kind | Why it is included | Out-of-fold macro-F1 | Accuracy |
|---|---|---|---|---|---|
| 1 | **YOLOv8s-seg, 1024 px** | instance segmentation (real-time) | **the base article's final method**, retrained exactly as described | .744 | 83.2% |
| 2 | YOLOv8s-seg, 640 px | instance segmentation | the article's best-Dice setting | .751 | 82.6% |
| 3 | YOLO11s-seg, 1024 px | instance segmentation | the newer YOLO version: does a newer YOLO close the gap? | .719 | 82.2% |
| 4 | DenseNet-121 | image classifier | the article's best classifier | .802 | 86.8% |
| 5 | EfficientNet-B4 | image classifier | an article baseline | .755 | 84.8% |
| 6 | ConvNeXt-Tiny classifier | image classifier | our encoder alone: shows what the segmentation task adds | .784 | 86.4% |
| 7 | ResNet-34 U-Net | semantic segmentation (class = class of the predicted region) | the standard medical segmentation network | .800 | 86.3% |
| 8 | ResNet-34 DeepLabV3+ | semantic segmentation | the standard multi-scale segmentation network | .800 | 86.2% |
| 9 | SegFormer-B2 (two seeds) | transformer segmentation | a modern transformer; the strongest outside baseline | .817 / .802 | 87.9% / 86.8% |
| 10 | ConvNeXt U-Net (two trainings) | segmentation + classification | **our backbone**; in the ablation it is "the model without the new parts" | .825 / .825 | 88.4% / 88.3% |
| – | **Proposed (MaskGeo-Net), three seeds** | segmentation + classification from the region | – | **.829 ± .009** | **88.4% ± 0.6** |

Source: `results/analysis/all_runs_table/table.csv` (out of fold, seed 2026 for single-seed baselines); intervals are in each run's statistics folder and go into Table 3.

**Why these ten:**
- they cover the three families a reviewer expects (YOLO, image classifiers, segmentation networks);
- they include the article's method and the article's own baselines;
- they include our backbone, so the gain from our new parts can be isolated.

All are retrained by us on the same folds, so every comparison is paired, femur by femur.

---

## 14. Evaluation: metrics, seeds, statistics and the rule

### 14.1 The metrics (each one explained)

**Fracture or not (binary):**
- **AUC** (area under the ROC curve): the chance that a random fractured femur gets a higher fracture probability than a random healthy one. It is independent of the threshold: 1.0 is perfect, 0.5 is guessing.
- **Sensitivity** (recall for fracture): the share of fractured femurs called fractured. A missed fracture is the costly error.
- **Specificity:** the share of healthy femurs called healthy.
- **Sensitivity at specificity 0.90:** the sensitivity at the cut-off that calls at most 10% of the healthy femurs fractured. We use it on FracAtlas because it compares models without depending on each model's own threshold.

**The six classes:**
- **6-class accuracy:** the share of femurs with exactly the right class. It is the article's main number, but it is dominated by the common classes.
- **Macro-F1:** for each class, F1 = 2 × precision × recall / (precision + recall); macro-F1 is the plain average over the six classes. It gives Garden I-II (57 femurs) the same weight as "no fracture" (363), so it is the fair metric for imbalanced classes. **It is our primary endpoint, together with accuracy.**
- **Cohen's kappa:** agreement beyond chance (1 = perfect, 0 = chance level).
- **Per-class recall:** for example, Garden I-II recall, our weakest class.

**The outline (segmentation):**
- **Dice** = 2 × overlap / (predicted area + true area): 1 means identical outlines, 0 means no overlap. We report two versions:
  - "**Dice over detected fractures**", the article's definition: only fractured femurs where a fracture was found;
  - "**Dice over all fractures**": a missed fracture counts as 0. This is stricter and does not reward missing hard cases.
- **IoU** (intersection over union) is closely related to Dice and is reported in the supplement.

**Probabilities:**
- **Expected calibration error (ECE):** how far the stated probabilities are from the observed frequencies. **Temperature scaling** (one number fitted out of fold) is used to show how well the model can be calibrated.

### 14.2 Seeds
A **seed** fixes the random choices of training: weight initialisation, augmentation order, batch order. Two trainings with different seeds give slightly different models. One seed can be lucky, so we trained the proposed model with three seeds (2026, 3026, 4026) and report the **mean ± standard deviation**. The first seed was indeed the luckiest (.838 against .821 and .827).

### 14.3 The statistical tests
All comparisons are **paired**: both models predict the same 1,043 femurs, and the tests use that pairing.

| Test | Used for | Plain words |
|---|---|---|
| Cluster bootstrap over x-rays (2,000 resamples) | 95% confidence intervals | resample whole x-rays with replacement many times and see how much the metric moves |
| DeLong test | AUC difference | the standard test for comparing two AUCs on the same cases |
| McNemar test | accuracy difference | counts the femurs one model gets right and the other wrong |
| Randomisation test (5,000 swaps of whole x-rays) | macro-F1 difference | randomly swap the two models' answers per x-ray and see how often the difference is as large by chance |
| Wilcoxon signed-rank test | Dice difference | compares the per-femur Dice values in pairs |
| **Holm correction** | across the ten baselines | many comparisons inflate false "significant" results; Holm adjusts the p-values, strictest first |

### 14.4 The evaluation rule (fixed and committed before the final runs, `Analysis/22`)
1. The proposed model is fixed and does not change after the results.
2. "**Significantly better** than a baseline" only if the Holm-adjusted p < .05 in **at least 2 of the 3 seeds** and the mean difference is positive. For SegFormer-B2, the win must hold against both of its seeds.
3. Otherwise the paper says "numerically higher" (mean difference above .01), "comparable" or "numerically lower".
4. **Deletion claim** only if the loss of correct decisions is significantly larger than the backbone's in both new seeds, with control losses below 5%.
5. FracAtlas and the test set are reported **without claims**.

**Why this matters in a defence:** the rule was written before the results, so nobody can say we chose the wording after seeing the numbers. The commit date in the public repository proves the order.

---

## 15. The results

### 15.1 The proposed model over three seeds (out of fold, 1,043 femurs)

| Metric | Seed 2026 | Seed 3026 | Seed 4026 | Mean ± SD |
|---|---|---|---|---|
| Macro-F1 | .838 | .821 | .827 | **.829 ± .009** |
| 6-class accuracy | 88.9% | 87.7% | 88.5% | **88.4% ± 0.6** |
| Fracture AUC | .996 | .996 | .996 | **.996** |
| Dice, all fractures | .777 | .774 | .768 | **.773 ± .005** |
| Garden I-II recall | .684 | .649 | .579 | .637 ± .054 |

### 15.2 Against the ten baselines (by the fixed rule)

| Baseline | Macro-F1 verdict | Accuracy verdict |
|---|---|---|
| YOLOv8s-seg 1024 (article's method) | **significantly better** (+.093, +.077, +.082; 3 of 3 seeds) | **significantly better** (+5.7, +4.5, +5.3 points; 3 of 3) |
| YOLOv8s-seg 640 | **significantly better** (3 of 3) | **significantly better** (3 of 3) |
| YOLO11s-seg 1024 | **significantly better** (3 of 3) | **significantly better** (3 of 3) |
| EfficientNet-B4 | **significantly better** (3 of 3) | **significantly better** (3 of 3) |
| ConvNeXt-Tiny classifier | **significantly better** (2 of 3) | **significantly better** (2 of 3) |
| ResNet-34 U-Net | numerically higher (+.029 mean) | **significantly better** (2 of 3) |
| ResNet-34 DeepLabV3+ | numerically higher (+.029 mean) | **significantly better** (2 of 3) |
| DenseNet-121 | numerically higher (+.026 mean) | numerically higher |
| SegFormer-B2 | numerically higher (+.011 mean) | comparable |
| ConvNeXt U-Net (backbone) | comparable (+.003 mean) | comparable |

**Count:** significantly better than 5 of 10 baselines on macro-F1 and 7 of 10 on accuracy. Dice is significantly higher than the three YOLO models and the two ResNet-34 segmenters in every seed, and than SegFormer-B2 in 2 of 3 seeds; it is comparable with the backbone.

### 15.3 Seed ensemble (secondary)
The three seeds averaged per femur: out of fold 89.0% accuracy and .834 macro-F1; test 87.6% (184 of 210) and .806. Reported as a secondary line, because an ensemble of three models is not a fair comparison with single baselines.

### 15.4 Ablation (what each part adds)

| Model | Macro-F1 | Accuracy | What it shows |
|---|---|---|---|
| ConvNeXt-Tiny classifier (no segmentation) | .784 | 86.4% | the starting point |
| + decoder and mask loss (ConvNeXt U-Net, the backbone) | .825 | 88.4% | segmentation helps (+.042, significant) |
| + region pooling only | .820 | 88.3% | looking inside the outline alone does not help |
| + geometry only, without region pooling (**new run**) | .811 | 87.4% | the head **ignores** the measurements: the oracle outline changes no decision |
| **+ region pooling + geometry (proposed)** | **.838** (seed 2026); .829 mean | **88.9%**; 88.4% mean | the two parts work only together; 8 more Garden I-II fractures found (39 vs 31 of 57) |
| + hierarchy / shared trunk / logit adjustment | .823 / .820 / .806 | 87.8% / 88.0% / 87.0% | extensions that did not help |

### 15.5 Explainability results (section 17 explains the tests)
- **Deletion:** 70.9% and 76.2% of correct fracture decisions are lost when the predicted region is blurred away. An equal region blurred elsewhere loses 0.9% and 1.1%. Paired against the backbone: +21.5 points (95% interval 17.2–25.8) and +27.0 points (22.7–31.5), both p < .001; test set +14.2 and +21.9 points.
- **Oracle:** given the true outline, every seed gains out of fold (927 → 937, 915 → 933, 923 → 929); one gain is significant (p < .001).
- **Risk–coverage:** the 10% least confident decisions hold 39–43% of all errors (backbone 35.5%).

### 15.6 FracAtlas (zero-shot, 148 hips, no claim)

| Model | Accuracy | Sensitivity | Specificity | AUC | Sensitivity at specificity .90 |
|---|---|---|---|---|---|
| **Proposed, mean of 3 seeds** | **.849** | .986 | **.824** | .972 | 22 of 23 |
| ConvNeXt U-Net (backbone) | .635 | 1.000 | .568 | .972 | 22 of 23 |
| YOLOv8s-seg 1024 (article's method) | .595 | 1.000 | .520 | .922 | 16 of 23 |
| SegFormer-B2 (two seeds) | .905 / .939 | .957 / .870 | .896 / .952 | .967 / .981 | 22 / 23 of 23 |
| ResNet-34 U-Net | .932 | .826 | .952 | .964 | 21 of 23 |

What it says:
- the model ranks hips from another hospital as well as the best networks;
- it keeps its threshold far better than its backbone and the article's method;
- SegFormer-B2 transfers as well or slightly better.

Dice on FracAtlas is about .5 for every model, because FracAtlas outlines are drawn in a different style.

---

## 16. Comparison with the base article (how to present it fairly)

### 16.1 On the same released test set (210 femurs)

| Version | Fracture AUC | 6-class accuracy | Dice (detected) |
|---|---|---|---|
| Article, final model (one selected run of 6) | .981 | 86.19% (181) | .77 |
| Article, mean of its 6 seeds | .986 | 84.4% ± 2.5 | .761 |
| Article's method **retrained by us** (mean of 5 fold models) | .985 | 84.6% ± 2.1 | .741 |
| **Proposed, one model** (mean of 5 fold models, mean of 3 seeds) | **.998** | **86.7%** | .745 |
| **Proposed, three-seed ensemble** | – | **87.6%** (184) | – |

### 16.2 How to say it
1. **AUC:** clearly higher than the article (.998 vs .981).
2. **Accuracy:** higher than the article's selected model (86.7% and 87.6% vs 86.19%) and clearly higher than the mean of its seeds (84.4%). But 210 femurs cannot separate differences of a few femurs (one femur is 0.5 points), so on the test set the paper says "higher" without claiming significance. **The significant comparison is out of fold**, where the article's method, retrained by us, is beaten by +.08 to +.09 macro-F1 and 4.5–5.7 accuracy points in every seed.
3. **Dice:** below .77 for every model we trained, **including the article's own method retrained by us** (.741). The reason is the 35–40% smaller test outlines. The article's .77 came from a single selected run, and how it counts missed fractures is not stated. The paper shows the outline-size shift as a figure rather than hiding the lower Dice.
4. **Fairness:** we retrained the article's method under its own protocol, reproduced its mean accuracy (84.6% vs 84.4%), and compared it with ours femur by femur. This is stronger than comparing with numbers copied from a paper.

### 16.3 Against our other models
- The proposed model is **numerically first** on macro-F1 against all ten baselines, but significantly better only against five.
- Against SegFormer-B2 and its own backbone it is **level**. This is the honest centre of the paper. **The value of the method is not a large accuracy gain over the strongest networks. It is an equal accuracy with a decision that demonstrably comes from the fracture region,** better Garden I-II recall on the first seed, and a decision threshold that transfers better to another hospital than its backbone's.

---

## 17. Visualisation and explainability

### 17.1 The explainability tests (what each one proves)
1. **Region deletion against a matched control.**
   - *How it works:* the predicted fracture region, slightly enlarged (8 pixels), is replaced by a strongly blurred copy (Gaussian, σ = 16 pixels). This removes the fracture line but keeps the local brightness, so no artificial edge appears. As a control, the same shape is blurred somewhere else on the bone, of similar brightness and without overlapping the region.
   - *What it proves:* if the decision collapses for the region but not for the control, the decision truly depends on the region. This is a **counterfactual** test ("what if the fracture were not there"), stronger than a heat map.
   - *Result:* 71–76% of correct decisions lost vs about 1%.
2. **Oracle outline.**
   - *How it works:* the true outline is given to the head instead of the predicted one.
   - *What it proves:* whether better outlines would give better decisions, which shows that the head really reads the outline.
   - *Result:* gains in every seed; the ablation without pooling gains nothing.
3. **Risk–coverage.**
   - *What it proves:* whether the model's confidence is useful, meaning its least confident cases hold most of its errors.
   - *Result:* the 10% least confident hold about 41% of the errors. Clinically, those cases could be sent for a second read.
4. **Geometry consistency** (to be computed for the proposed model from saved files, no training).
   - *What it proves:* whether the class the model chooses follows its own outline's height and area, as the radiologists' grades follow theirs.
5. **Calibration.**
   - *What it proves:* whether "90% sure" means right 90% of the time. Every model is over-confident, and temperature scaling fixes most of it (ECE .097 → .045).

**Why not only Grad-CAM?** Grad-CAM and similar heat maps show which pixels influence the output, but they often look plausible even when the model relies on something else. The deletion test measures dependence directly. A Grad-CAM picture can be added to the supplement as a familiar image, with the deletion test as the real evidence.

### 17.2 The figures of the paper (to make in the next step)

| Figure | Shows | Data |
|---|---|---|
| 1 | Architecture diagram (section 10.2, drawn properly) | – |
| 2 | The eight measurements drawn on one predicted outline | one example from the saved maps |
| 3 | Macro-F1 and accuracy with 95% intervals for all eleven models | `all_runs_table`, seeds |
| 4 | Outline-size shift between training and test outlines (why Dice is capped) | dataset analysis |
| 5 | Per-class recall: backbone, + region pooling, proposed | ablation runs |
| 6 | Overlays: x-ray, true outline, predicted outline, decided class (correct cases of each class and typical errors) | saved predicted maps |
| 7 | Deletion test: an example (original, deleted, control) and the bars "correct decisions lost" for the proposed model and the backbone | seed runs |
| 8 | Outline height by Garden grade and area by Evans grade, true vs predicted outlines; confusion matrices beside it | geometry files |

---

## 18. Limitations (the paper states them before a reviewer does)

1. **Gain over the strongest networks is not significant.** The model is level with SegFormer-B2 and its backbone. The answer: its contribution is the region-based, testable decision at equal accuracy.
2. **The proposed variant was chosen from the ablation chain after its first results.** Mitigation: two new seeds under a rule written first. The mean (.829) is reported, not the best seed. A check on folds 1–4 showed the fold-0 development did not inflate results (changes ≤ .009).
3. **Folds grouped by x-ray, not by patient**, because patient identifiers are not released (section 6.5).
4. **Test Dice below the article's .77**, explained by the outline-size shift; the article's own method retrained reaches the same level.
5. **Single training dataset, single hospital;** FracAtlas has only 23 fractured hips and no grades.
6. **Labels from two readers** (test committee-reviewed); Garden I-II vs III-IV is known to vary between radiologists.
7. **No clinician reader study.**
8. **Small test set** (210 femurs): test differences of a few femurs are not interpretable.

---

## 19. Defence: 20 likely questions and short answers

1. **"What is new? Multi-task networks exist."** The link between the tasks is new: the class is decided from the features inside the network's own predicted fracture region **and** from differentiable measurements of that region, trained end to end. No hip-fracture paper we found does this (section 8.3), and we prove that the decision uses the region.
2. **"Why not just crop the box and classify, as Yang et al. or Xing et al. do?"** A crop gives the classifier the region but throws away its measured shape and needs a second network. Our measurements (height, area, position) carry grade information directly (AUC .81–.84 from height alone), and the whole thing is one network trained together.
3. **"Your model is not significantly better than SegFormer-B2 or your backbone."** Correct, and we say so. It matches them on accuracy while adding a decision that demonstrably depends on the fracture region (deletion +22 to +27 points over the backbone, p < .001). It also keeps its threshold better on another hospital's x-rays than its backbone. Against the published method it is significantly better in every seed.
4. **"Is the .838 a lucky result?"** We checked: three seeds give .829 ± .009, and we report the mean. The rule for claims was fixed before the new seeds.
5. **"Why is there no validation set?"** The authors' validation split was not released. We used 5-fold cross-validation, which gives a 1,043-femur out-of-fold set instead of one noisy 200-femur set, and chose everything on it, never on the test set.
6. **"Could the same patient be in training and validation?"** Possibly, because patient identifiers are not released, so folds are grouped by x-ray. This affects all models equally, and the test set (split by patient by the authors) confirms the results.
7. **"Why is your test Dice lower than the article's?"** The test outlines are 35–40% smaller than the training outlines (committee review of the test set only). Every model trained on the training outlines is affected, including the article's method retrained by us (.741). The article reports a single selected run and does not say how missed fractures are counted.
8. **"Why should we believe the geometry matters, if geometry alone was ignored?"** The ablation shows the geometry works only together with region pooling: pooling alone .820, geometry alone .811, both .838 on the same seed (.829 mean). The oracle test shows that with pooling, the measurements change decisions; without pooling, they change none.
9. **"Why these eight measurements?"** They were chosen from the dataset analysis before any model was trained: height for Garden, area for Evans, centroid for location, plus orientation, width and confidence to describe the shape fully. None was tuned on results.
10. **"Is the deletion test fair? Blurring could just confuse the network."** That is why there is a control: the same shape blurred elsewhere on bone of similar brightness loses only about 1% of decisions. And the backbone, given the same deletion, loses 22–27 points less.
11. **"Why macro-F1 and not only accuracy?"** The classes are imbalanced (57 Garden I-II vs 363 healthy). Accuracy can stay high while a rare class is ignored; macro-F1 gives each class equal weight. We report both, plus the article's metrics.
12. **"Why Holm correction?"** We compare against ten baselines. Without correction, about one in twenty comparisons would look significant by chance. Holm controls this.
13. **"Why are all your baselines retrained? Why not copy published numbers?"** Copied numbers come from different splits and protocols. Retraining on the same folds allows paired, femur-by-femur tests, the strongest kind of comparison.
14. **"Your FracAtlas test has only 23 fractures."** True, so we make no claim from it. We report AUC and specificity (125 healthy hips), which carry most of the information, and sensitivity at a fixed specificity.
15. **"Why did the three extensions (hierarchy etc.) not help?"** With only 57 Garden I-II and 36 subtrochanteric femurs, extra heads add parameters faster than the data can support. We report them as negative results so readers do not repeat them.
16. **"Is it fast enough for clinical use?"** It is the same size and speed as the ConvNeXt U-Net (31.95 M parameters, +0.02 M); prediction is a fraction of a second per image on a GPU.
17. **"Did you tune on the test set?"** No. The threshold, the design choices and the stopping point are all fixed on out-of-fold data or in advance. The test set is used once per model.
18. **"Can others reproduce it?"** Yes. The code is public, the splits file and its fingerprint are public, the data is public on IEEE DataPort, every run's configuration and commit are recorded, and the frozen code reproduces byte-identical outputs.
19. **"What about other x-ray views or CT?"** Out of scope: the dataset has one anteroposterior view per hip. We state it as future work.
20. **"What is the clinical value?"** The model gives the outline, the class and a confidence. The class is tied to the visible outline, which a radiologist can check, and the least confident 10% of cases hold about 40% of the errors, so they can be flagged for a second look.

---

## 20. Glossary (every term used, in plain words)

| Term | Meaning |
|---|---|
| Ablation | Removing or adding one part of a model to see what that part contributes |
| AdamW | A standard optimiser (the rule that updates the network's weights) with weight decay |
| AUC | Area under the ROC curve: the chance that a fractured case scores higher than a healthy one; 1 perfect, 0.5 chance |
| Augmentation | Random changes to training images (flips, small rotations, brightness) so the network does not memorise them |
| Backbone | The base network a method is built on; here the ConvNeXt U-Net |
| Baseline | An existing method trained the same way, for comparison |
| Bootstrap | Resampling the data many times to estimate how uncertain a number is |
| Calibration | Whether predicted probabilities match observed frequencies |
| Centroid | The centre of mass of the predicted region |
| Cohen's kappa | Agreement corrected for chance |
| Confidence interval (95%) | The range that would contain the true value in 95 of 100 repeated studies |
| ConvNeXt | A modern convolutional network design (2022) |
| Counterfactual test | Changing the input on purpose ("what if the fracture were not there") and seeing how the decision changes |
| Cross-validation (5-fold) | Split the data into 5 parts; train on 4, test on the 5th; repeat 5 times so each part is tested once |
| Decoder | The part of a segmentation network that turns features back into a full-size map |
| Deletion test | Blurring away the predicted region and measuring how many correct decisions are lost |
| DeLong test | The standard test for comparing two AUCs on the same cases |
| Dice | Overlap between predicted and true outline: 2 × overlap / (sum of the two areas) |
| Differentiable | Computed with smooth formulas, so training can adjust everything that feeds it |
| Dropout | Randomly switching off some numbers during training to avoid memorising |
| ECE | Expected calibration error: the average gap between confidence and accuracy |
| Encoder | The part of a network that turns an image into features |
| End-to-end training | All parts trained together, so each part's errors also teach the others |
| Ensemble | Averaging several models' predictions |
| Epoch | One pass of the network over all training images |
| Evans classification | Stable (I-II) vs unstable (III-V) pertrochanteric fractures |
| External test (zero-shot) | Testing on data from another source without any adjustment |
| F1 / macro-F1 | F1 balances precision and recall for one class; macro-F1 averages F1 over all classes equally |
| Feature | A number (or map of numbers) the network computes to describe the image |
| Fold | One of the five parts of the cross-validation |
| Garden classification | Non-displaced (I-II) vs displaced (III-IV) femoral neck fractures |
| GELU | A smooth activation function (the non-linearity after a layer) |
| Grad-CAM | A heat map showing which image areas influenced a network's output |
| Holm correction | A method to adjust p-values when many comparisons are made |
| ImageNet pretraining | Starting a network from weights learned on millions of photographs |
| Instance segmentation | Outlining each separate object and giving each its own class (YOLO-seg does this) |
| IoU | Intersection over union, an overlap measure similar to Dice |
| Leakage | Information from the test data influencing training or choices, making results too optimistic |
| Linear layer | The simplest network layer: a weighted sum of its inputs |
| Logit adjustment | A training trick that boosts rare classes |
| Mask | The image of pixels marked as fracture (the outline is its border) |
| McNemar test | Tests whether two models differ in which cases they get right |
| Multi-task network | One network trained for several tasks at once |
| Oracle test | Giving the model the true outline to see whether better outlines help |
| Out-of-fold prediction | The prediction for a case by the model that did not train on it |
| p-value | The chance of seeing a difference this large if there were truly none; below .05 is called significant |
| Paired comparison | Both models evaluated on exactly the same cases, compared case by case |
| Parameters | The numbers a network learns; more parameters means a bigger model |
| Precision | Of the cases called a class, the share that truly are that class |
| Randomisation test | Swapping two models' answers at random to see how often a difference arises by chance |
| Recall (sensitivity) | Of the true cases of a class, the share the model found |
| Region pooling | Averaging the features only inside the predicted region |
| Risk–coverage | How the error rate falls when the least confident cases are set aside |
| Seed | The number that fixes training's random choices |
| Segmentation | Marking which pixels belong to an object |
| SegFormer | A transformer-based segmentation network |
| Specificity | Of the healthy cases, the share called healthy |
| Stratified | Each fold has about the same share of each class |
| Teacher forcing | During early training, sometimes giving the head the true outline instead of the predicted one |
| Temperature scaling | Dividing the network's raw scores by one number to fix over-confidence |
| Threshold (Youden) | The cut-off on the fracture probability that maximises sensitivity + specificity − 1 |
| Transfer learning | Starting from a network trained on other data |
| U-Net | The standard encoder–decoder segmentation network with skip connections |
| Wilcoxon signed-rank test | A paired test on per-case values (here Dice) |
| YOLO | "You Only Look Once", a family of fast detection and segmentation networks |

---

## 21. Sources

**Base article and dataset**
- González G et al. Classification and segmentation of hip fractures in x-rays: highlighting fracture regions for interpretable diagnosis. *Insights into Imaging* 2025;16:86. https://doi.org/10.1186/s13244-025-01958-y
- HUSJA-UA femoral fracture dataset, IEEE DataPort. https://ieee-dataport.org/documents/husja-ua-femoral-fracture

**Related hip-fracture work**
- Yang et al. Garden classification of femoral neck fracture using a deep-learning algorithm. *Scientific Reports* 2025. https://doi.org/10.1038/s41598-025-27766-4
- Xing et al. *Injury* 2024. https://doi.org/10.1016/j.injury.2024.111997
- Akbarian et al. *Acta Orthopaedica* 2024. https://doi.org/10.2340/17453674.2024.40949
- Jiménez-Sánchez et al. *Medical Image Analysis* 2022. https://doi.org/10.1016/j.media.2021.102273
- Han X et al. Development and validation of a deep learning-based automatic detection and classification model for femoral neck fractures using hip imaging. *Frontiers in Medicine* 2026;13:1803858. https://www.frontiersin.org/journals/medicine/articles/10.3389/fmed.2026.1803858/full

**Multi-task and mask-pooling work**
- BiLoG-Net, arXiv 2607.10188 (2026). https://arxiv.org/abs/2607.10188
- Multi-task learning on chest CT, arXiv 2308.01137. https://arxiv.org/abs/2308.01137

**Name clashes**
- Fan, Hu, Hu. SLG-Net. *IEEE Access* 2025. https://doi.org/10.1109/ACCESS.2025.3528380
- RegGeoNet: learning regular representations for large-scale 3D point clouds. *International Journal of Computer Vision* 2022. https://link.springer.com/10.1007/s11263-022-01682-w
- MGGN: edge-labeling based minimal gated graph network for few-shot learning. https://github.com/zpx16900/MGGN
- FragNet: writer identification using deep fragment networks. https://arxiv.org/pdf/2003.07212
- FGR-Net: interpretable fundus image gradeability classification. https://arxiv.org/pdf/2409.10246
- OGGN: oracle guided generative architecture. https://arxiv.org/pdf/2104.03935
- Nuke GeoGrade node. https://learn.foundry.com/NUKE/CONTENT/reference_guide/3dnew_nodes/geograde.html

**Reporting standard**
- Tejani et al. CLAIM 2024 update. *Radiology: Artificial Intelligence* 2024. https://pmc.ncbi.nlm.nih.gov/articles/PMC11304031

**Internal sources:** `Analysis/01`, `20`, `21`, `22`, `23`; `splits/README.md`; `src/femurseg/slg.py`; `scripts/train_net.py`; `results/analysis/P_rule_verdict/`, `P_fracatlas_table/`, `all_runs_table/`.
