# Analysis 49: PENGWIN X-ray, novelty check of three designs and the headroom run

Date: 2027-01-01 (Step 78). Branch `claude/project-thread-wdqu3k`.
Follows `Analysis/47` (dataset choice) and `Analysis/48` (literature on PENGWIN). The PENGWIN X-ray dataset is not chosen yet. This step only does the cheap checks that are free to undo: it reads the literature, writes code and fixes a rule. No GPU time is used until the person confirms the dataset.

---

## 1. What this step answers

1. Are the three candidate designs from `Analysis/48` section 5 new? What already exists near each one?
2. What has to be measured before we choose one?
3. What rule, fixed now, turns those measurements into a go or a stop?

---

## 2. How the best current methods decode fragments (the thing we would change)

The two best challenge entries (`Analysis/48` table 2) both describe each bone as **one main fragment plus the rest**:

1. **SMILE** (rank 1, fragment IoU .7736) uses two-stage nnU-Net models. The first stage finds the bone. The second stage predicts a "primary" channel (the largest fragment) and a "secondary" channel (the union of all other fragments). Separate fragments come out of the secondary channel through **connected components**: each island of pixels becomes one fragment.
2. **MedIG** (rank 2, .7640) predicts 10 overlapping channels per bone (UNet++ with RegNetY-160). That means output channel k stands for "fragment k", yet fragment numbers in PENGWIN are arbitrary labels, not ranks. Fragment 3 of one case has nothing in common with fragment 3 of another case.

What follows from the encoding:

- Two secondary fragments that **touch or overlap** in the projection become one island, and therefore one predicted fragment. It fuses them, and no amount of training fixes this. The copy check (`results/analysis/pengwin_copy_check/summary.md`) found that 20.2% of bone pixels lie in overlap (two or more fragments), so touching is common.
- A fixed channel per fragment number asks the network to learn an ordering that the labels do not have.

**This gives the headroom run its central question:** how much of the .77 ceiling is caused by the encoding, and how much by the network?

---

## 3. Novelty check of the three designs

Searched: Consensus, PubMed, arXiv (through web search), MICCAI, AAAI and IEEE pages, GitHub. Papers marked "(abstract only)" were not opened in full.

### 3.1 Design 1: a query-based fragment decoder per bone (set prediction)

**What it is, in plain words.** A Mask2Former-style decoder. Each bone gets a small set of learned "queries" (for example 10). Each query either claims one fragment and draws its full mask, or says "no fragment". During training the queries are matched to the true fragments by the Hungarian algorithm, so no fragment needs a fixed number. Masks come from separate queries, so two fragments may overlap and may touch without fusing.

**What exists.**
- Query-based instance segmentation is well known in natural images (Mask2Former) and in other X-ray settings, for example baggage screening. PIXray (arXiv 2611.20476, abstract only) uses PointRend-style refinement there, not queries.
- FluoroSAM (Killeen et al., MICCAI 2025, abstract only) trains a promptable model on 1.6 million synthetic X-rays with overlapping masks. It needs a prompt for each structure, so it does not find the fragments by itself.
- None of the PENGWIN X-ray entries (`Analysis/48`) uses queries. LME and luckyjing use Mask R-CNN, which is box-based and gave 2.1 to 3.1 false fragments per image.

**Verdict.** We found no query-based set decoder for fracture fragments in X-ray. It would be **new in application, with a clear reason**: it removes the fusion and the fixed ordering. It is not a new building block, which fits the person's definition of novelty (known techniques combined or modified).

### 3.2 Design 2: occlusion and depth-aware decoding (which fragment is in front)

**What it is.** Each fragment mask carries a depth order, learned from the CT that the X-ray was simulated from, so the decoder knows which fragment is in front where two overlap.

**What exists (abstract only).** Bone layer separation in radiographs (BLS-GAN, AAAI 2025). Front and back bone depth maps from one radiograph (3DDX, MICCAI 2024). Bone density from radiographs (BMD-GAN, 2022). Bone suppression in chest X-rays. None of them segments fracture fragments.

**Feasibility problem.** The PENGWIN X-ray release has **no projection geometry**. To get a true depth order we would have to re-simulate views with DeepDRR from the PENGWIN CT. The CT licence is CC BY-NC-SA, and we have not checked DeepDRR's licence. That is high cost and high risk.

**Verdict.** Keep it only as an ablation or a later add-on, and only if the headroom run shows that overlap is the main loss (rule 5.2).

### 3.3 Design 3: anatomy-conditioned queries (one network for bone and fragments)

**What it is.** The bone mask (sacrum, left hip, right hip) and the fragment queries come from the same network. Each bone's queries look only at that bone's features.

**What exists.** SMILE and LME do bone first and fragments second, as **separate models** (two stages). One network that does both is a smaller step.

**Verdict.** Not strong enough alone. It fits naturally **inside** Design 1 (queries per bone), so it becomes a component of Design 1, not a separate paper.

### 3.4 Extra idea found during the check: a fracture-line head

An auxiliary output that predicts the boundary between fragments of the same bone. It can be computed from the 2D labels: pixels where one fragment's mask meets another's. It targets the fusion problem directly. It is cheap and stays an ablation.

### 3.5 Summary of the check

| Design | Nearest existing work | New for PENGWIN X-ray? | Cost | Keep as |
|---|---|---|---|---|
| Query-based fragment decoder per bone | Mask2Former (natural images); Mask R-CNN entries in PENGWIN | Yes (application + reason) | Medium | **Main candidate** |
| Depth-aware decoding | BLS-GAN, 3DDX (no fragments) | Yes, but needs re-simulation | High | Later add-on, only if overlap dominates |
| Anatomy-conditioned queries | SMILE and LME two-stage pipelines | Small step | Low | Component of the main candidate |
| Fracture-line head | None found for PENGWIN | Small step | Low | Ablation |

---

## 4. The headroom run (built in this step)

**Script:** `scripts/pengwin_headroom.py`. **Helpers:** `src/pengwin/data.py`, `src/pengwin/metrics.py`. **Split:** `splits/pengwin_folds_v1.csv` (100 training CTs in 5 folds of 20, grouped by CT, random seed 2027). **Kaggle run:** `P1_pengwin_headroom` in `kaggle/runs.json`. **Tests:** `tests/test_pengwin.py` (4 tests pass), plus a smoke run on fake data (all six output files written).

What the run does, step by step:

1. **Finds the image and label pairs** in the Kaggle copy (`/kaggle/input/datasets/anaklusm0s/xray-pengwin`). It skips the "Single example" folder and keeps 50,000 training pairs.
2. **Splits by CT.** Fold 0 holds out 20 CTs (10,000 views). No view of a held-out CT is used for training.
3. **Label statistics** of the held-out CTs: fragments per image, the share of images that have secondary fragments, how often the largest fragment carries number 1, and the share of bone pixels in overlap.
4. **Representation ceiling (CPU, no training).** The true labels are turned into the primary + secondary encoding, decoded back with connected components, and scored against the true fragments. Whatever is lost here is lost by **every** network that uses this encoding, the current state of the art included. This is checked on 2,000 held-out views (100 per CT).
5. **One trained model of that family.** A ConvNeXt-Tiny U-Net (the backbone we know best from the hip work). The modules are:
   - an **encoder** (ConvNeXt-Tiny, ImageNet weights) that turns the X-ray into features at several scales;
   - a **U-Net decoder** that brings the features back to full resolution;
   - **six output channels**: primary and secondary for the sacrum, the left hip and the right hip.
   Training: binary cross-entropy + Dice loss, AdamW (learning rate 3e-4), a cosine schedule with warm-up, mixed precision, both T4 GPUs, 40 epochs of 4,000 random views at 448 x 448. Augmentation on the GPU: flips (with left and right hip channels swapped), rotation of up to 10 degrees, scale 0.9 to 1.1, and small shifts. Augmentation of intensity in the data loader: a random intensity window, inversion, gamma and noise, following the organisers' preprocessing (negative log, then min-max scaling, then a quantile window).
6. **Scoring** on 500 held-out views (25 per CT), in the challenge style. Each true fragment is matched to one predicted fragment by the Hungarian algorithm on IoU. The outputs are:
   - fragment IoU (image mean and pooled) and anatomy IoU;
   - **false fragments per image** (predictions that match no true fragment);
   - **fused fragments per image** (a prediction that also holds at least half of another fragment's own pixels);
   - **recall inside and outside overlapping pixels**;
   - **IoU by fragment size** (small under 1,500 pixels, medium 1,500 to 10,000, large over 10,000).
7. **Outputs:** `summary.md`, `metrics.json`, `ceiling.json`, `label_stats.json`, `per_image.csv`, `train_log.csv`. The weights go to the work folder and are not in the results zip.

Expected time: about 2 hours on 2 x T4 (estimate; the log prints images per second and minutes left after each epoch).

---

## 5. Decision rule (fixed now, before any result)

Let "model" be the ConvNeXt U-Net of step 4.5 and "ceiling" the representation ceiling of step 4.4.

**5.1 Is the baseline credible?** The model must reach a fragment IoU (image mean) of **at least .70** on fold 0. For reference: SMILE .7736 on the hidden test, LME .775 on their own split. If it is lower, we fix the baseline first (at most two attempts: longer training, then nnU-Net defaults) before drawing any conclusion.

**5.2 Is there structural headroom for Design 1?** Go if **any one** of these holds:
1. ceiling fragment IoU **at most .95**, or ceiling fused fragments **at least .10 per image** (the encoding itself loses);
2. model recall outside overlap minus recall inside overlap **at least .10** (the rule of `Analysis/47` section 5);
3. model fragment IoU on small fragments **at least .20 below** large fragments;
4. model fused fragments **at least .15 per image**.

**5.3 Stop.** If none of 5.2 holds (the ceiling is high, little fusion, no overlap gap, no size gap), PENGWIN X-ray has no structural room for our design. We then go back to the hip + FracAtlas plan (`Analysis/46`) and do not spend more GPU time here.

**5.4 Which parts to build, if go:**
- criterion 1 or 4 holds: the query-based decoder (Design 1) with anatomy-conditioned queries (Design 3) is the main method;
- criterion 2 holds: add the fracture-line head and overlap-aware mask loss; depth-aware decoding (Design 2) only if the overlap gap is at least .20;
- criterion 3 holds: add a high-resolution mask branch (queries read features at full resolution);
- false fragments at least .5 per image: keep the "no fragment" score and tune its threshold on the training folds only.

**5.5 What a Q1 claim then needs** (from `Analysis/46` section 2, unchanged): beat our own encoding baseline and SMILE's public nnU-Net code on the same 5 folds (paired test over CTs), report the standard challenge metrics (fragment IoU, anatomy IoU, HD95, ASSD), test on an external set (the official hidden test through the challenge page if it still accepts submissions, otherwise real C-arm images, which are still to be found), and explain the decisions (per-query attention maps and failure cases).

---

## 6. How to launch (only after the person confirms PENGWIN X-ray)

1. Open the launcher notebook "hipfx-launcher" on Kaggle (or a new copy of `kaggle/launcher.ipynb`).
2. **Add data**: search for `anaklusm0s/xray-pengwin` and attach it. The HUSJA-UA dataset is not needed for this run.
3. Settings: accelerator **GPU T4 x2**, Internet **on** (for the ImageNet weights).
4. In the first cell set `BRANCH = "claude/project-thread-wdqu3k"` and `RUN = "P1_pengwin_headroom"`.
5. Click **Save Version**, choose **Save & Run All (Commit)**, then **Save**. It runs in the background for about 2 hours.
6. When it finishes, download `results_P1_pengwin_headroom.zip` from the version's Output and put it in `results\_inbox\` on the PC.

---

## 7. Not checked yet

- DeepDRR's licence and the CT licence terms for re-simulation (only matters for Design 2).
- Whether the challenge page still scores new submissions on the hidden test.
- A public set of real intra-operative pelvic X-rays with fragment masks (none found in `Analysis/47`).
- Citation lists of the TMI summary (citation indexes are blocked from the session; the person could check Google Scholar's "cited by").
