# 47. Open bone fracture segmentation datasets for a Q1 segmentation paper

Step 75 · 2027-01-01 · answers two messages from the person on 1 January:

> "my aim is to publish an article with a segmentation task done for my phd work … if you think this dataset is not good for it then we can search another open source bone fracture segmentation dataset"

> "so in current scenario what do you suggest? give me pro and cons, why and how? do a deep research and check how many bone fracture segmentations are open source available? which we can utilize for our research?"

Rules for this report:

- Every dataset page or paper named here was opened in this session or an earlier one, unless it is marked "(abstract only)" or "(page not opened)".
- Counts come from the dataset's own page or paper.
- I searched X-ray, CT and MRI, all body parts, with about 20 searches. The searches covered:
  - dataset papers in *Scientific Data*;
  - Zenodo, figshare, OSF and grand-challenge;
  - Kaggle and Roboflow;
  - two recent reviews.

---

## 1. The short answer

- **Only a handful of open datasets draw the fracture itself.** Many "fracture datasets" give only labels or boxes, or outline the bone rather than the fracture.
- **Fracture masks drawn by experts:** five public sets. Two are real X-ray (HUSJA-UA, FracAtlas), one is synthetic X-ray (PENGWIN X-ray), and two are CT (PENGWIN CT, RibFrac).
- **Under release:** one large new CT set (PENGWIN 2026); I did not open its licence.
- **Community sets:** one on Zenodo and many on Roboflow, with unknown annotators. These are fine as extra data, but not as the main dataset of a Q1 paper.
- **My suggestion stays:** the PENGWIN X-ray pelvic fragment task for the Q1 segmentation paper, with our hip work as a second paper. Sections 4 and 5 give the pros, cons, why and how.

## 2. Full inventory

### 2.1 Fracture masks drawn by experts (usable as a main dataset)

| # | Dataset | Modality, body part | Size | What is outlined | Licence, access | Best published result |
|---|---|---|---|---|---|---|
| 1 | **HUSJA-UA** (ours; González 2025) | Real X-ray, hip | 1,253 femurs | Fracture region, 6 classes | IEEE DataPort | Test Dice .77 |
| 2 | **FracAtlas** ([Abedeen 2023](https://doi.org/10.1038/s41597-023-02432-4)) | Real X-ray, hand, leg, hip, shoulder | 4,083 images, 717 fractured | Fracture region (binary) | CC BY 4.0, figshare | Mask mAP50 .63 ([Ahmed 2026](https://doi.org/10.1016/j.engappai.2026.115849), abstract only) |
| 3 | **PENGWIN X-ray** ([Sang 2026](https://doi.org/10.1109/tmi.2025.3650126)) | Synthetic X-ray from CT, pelvis | 50,000 training images (100 CTs × 500 views), 448×448 | Every bone fragment of the sacrum and both hip bones; **overlapping**, multi-label | CC BY 4.0, [Zenodo](https://doi.org/10.5281/zenodo.10913195), 35 GB; test set hidden | Fragment IoU .774 |
| 4 | **PENGWIN CT** (same paper; [Liu 2025](https://doi.org/10.3389/fmed.2025.1511487)) | CT, pelvis | 150 scans, six centres | Every bone fragment | CC BY-NC-SA 4.0, Zenodo; test set hidden | Fragment IoU .930 (nnU-Net); observers .985 |
| 5 | **RibFrac** ([Yang 2024 preprint](https://doi.org/10.48550/arXiv.2402.09372)) | CT, ribs | 660 scans, about 5,000 fractures | Each fracture (voxels), 4 types | grand-challenge; test set hidden | FROC sensitivity 82.98%; Dice .55-.85 across 62 studies ([William 2026](https://doi.org/10.3389/frai.2026.1975579)) |

### 2.2 Newly released, not yet checked

| Dataset | What the page says | Status |
|---|---|---|
| **PENGWIN 2026** ([challenge page](https://pengwin2026.grand-challenge.org/)) | CT of peripelvic fractures: 500 clinical cases from seven centres, plus 16,000 simulated fracture cases; training sets released 24 April 2026 | CT only. Licence and download terms not stated on that page |
| **GRAZPEDWRI-DX with automatic masks** ([Kulkarni 2026](https://doi.org/10.1109/ICMLA69890.2026.00076), abstract only) | 13,550 wrist images, polygons made automatically with SAM3 | "Will be publicly released": not available yet |

### 2.3 Community fracture polygons (usable only as extra data)

| Dataset | Size | Notes |
|---|---|---|
| **Bone Frac Dataset** ([Zenodo](https://doi.org/10.5281/zenodo.18492013)) | 3,715 X-rays (elbow, fingers, shoulder, wrist, humerus, forearm); polygons in YOLO format | CC BY 4.0; no paper, annotators not described |
| **Roboflow "bone fracture segmentation" projects** (many; pages not opened) | Usually a few hundred to a few thousand images | Annotators and image sources unknown; often copies of each other. A Q1 reviewer will not accept them as a main dataset |

### 2.4 Fracture datasets without fracture masks (not usable for a segmentation paper)

| Dataset | What it has instead |
|---|---|
| GRAZPEDWRI-DX (20,327 wrist X-rays) | Boxes |
| MURA (40,561), Bone Fracture Multi-Region (10,580), BoneFractureYOLO8, Bone Break Classification, HBFMID | Image labels or boxes ([Sheikh 2026](https://doi.org/10.4103/jmp.jmp_67_26)) |
| PlaTiF ([Kazemi 2026](https://doi.org/10.1038/s41597-026-06560-5)), knee X-ray and CT | Masks of the **tibia**, not the fracture; Schatzker type |
| VerSe fracture grading ([Löffler 2020](https://doi.org/10.1148/ryai.2020190138)), 160 spine CTs | Masks of the **vertebrae**, with fracture grades |
| RSNA cervical spine ([RSNA atlas card](https://atlas.rsna.org/cards/93ec4f1f-c248-4eff-b8de-d5885c18db61)), 3,112 CTs | Fracture labels per level, boxes for about 16% of positives, vertebra masks for a subset |
| PediURF ([Tang 2026](https://doi.org/10.1038/s41597-026-06666-w)), 5,265 children | Location class (proximal, midshaft, distal) only, per a preprint that used it |
| Monteggia fractures ([Li 2026](https://doi.org/10.1038/s41597-026-07547-y), page not opened) | Could not open; label type unknown |
| CQ500 (head CT), VinDr-SpineXR | Labels or boxes |

## 3. What this means for us

1. Among open datasets, **only four have fracture masks drawn by experts on real images**: HUSJA-UA, FracAtlas, PENGWIN CT and RibFrac. Only the two X-ray sets fit our GPUs.
2. **Only PENGWIN X-ray combines** a large size, a published Q1 benchmark and a documented, unsolved segmentation problem. It also fits our GPUs.
3. **CT sets** (PENGWIN CT, RibFrac, PENGWIN 2026) are strong datasets, but weak for us:
   - nnU-Net already leads them;
   - the PENGWIN CT result is near observer agreement;
   - 3D five-fold training with several seeds does not fit 12-hour T4 sessions.

## 4. The options with pros and cons

### Option 1: PENGWIN X-ray pelvic fragment segmentation (recommended)

**Pros**
- A published benchmark in IEEE TMI, a Q1 journal. Reviewers know the task, and the organisers call the best fragment IoU of .774 "insufficient for reliable clinical use".
- The cause of the errors is named: fragments overlap in a projection. [Liu 2025](https://doi.org/10.1007/978-3-658-47422-5_72) showed that fragment IoU falls as overlap grows, and left "pre-segmenting overlapping regions" as future work. An overlap-aware network is therefore an **architectural** answer to a **documented** gap, which is what the person asked for.
- 50,000 images, free licence (CC BY 4.0).
- 2D at 448×448 fits our T4s. Our ConvNeXt U-Net code carries over with a multi-label head.
- It keeps the PhD on hip and pelvic fractures.

**Cons**
- The images are synthetic, made from CT. A reviewer will ask about real X-rays. The organisers plan real C-arm images for later editions.
- The official test set is hidden. We split the 100 CTs ourselves (grouped by CT) and re-train the top published methods. We cannot claim a leaderboard rank.
- 35 GB to move into Kaggle. A fixed subset, such as 100 views per CT, is a fallback.
- Novelty of an overlap-aware X-ray decoder is not yet checked. A published method may already do it.
- Our 62 hip runs do not carry over as results, only as code and experience.

### Option 2: hips + FracAtlas (Protocol-Aware Evidence Network, `Analysis/46`)

**Pros**
- Real clinical X-rays. It uses our own dataset and our 62 runs as baselines.
- A measured gap: committee test outlines are 1.6-1.9 times over-drawn.
- External testing on FracAtlas hips.

**Cons**
- The win rests on an outline-protocol story, not on "better segmentation" in the plain sense. It is harder to sell as beating the state of the art.
- The pre-check may show too little room.
- It needs three datasets, and FracAtlas has only 717 fractured images.

### Option 3: CT datasets (PENGWIN CT, RibFrac, PENGWIN 2026)

- **Pros:** real clinical data, large, well known.
- **Cons:**
  - nnU-Net already dominates;
  - PENGWIN CT is already close to observer agreement;
  - 3D training does not fit our compute;
  - RibFrac is crowded (62 studies).

### Odds of a Q1 acceptance (my estimates)

| Option | Odds |
|---|---|
| 1. PENGWIN X-ray | about 1 in 4 to 1 in 3, once the novelty check passes |
| 2. Hips + FracAtlas | about 1 in 4 |
| 3. CT datasets | about 1 in 10 |
| FracAtlas alone | about 1 in 10 |

## 5. How we would do option 1

1. **Novelty check (1 day).** A search on layered, amodal and overlap-aware segmentation in X-ray, and on all PENGWIN X-ray papers.
   - Stop rule: if a published method already models overlapping fragments in layers, pick another angle or option 2.
2. **Data move (1 day).** Create a Kaggle dataset from the Zenodo file, or use a fixed subset.
   - Split the 100 CTs into five folds by CT.
   - Decode the 30-bit multi-label masks with the organisers' utility.
3. **Headroom check (about 3 GPU-hours).** Train our ConvNeXt U-Net with a multi-label head on fold 0. Report fragment IoU, bone-category IoU and IoU split by overlap.
   - Stop rule: go on only if fragment IoU on overlapping pixels is clearly below non-overlapping pixels, for example by at least .10.
4. **Architecture (about 4 days).** This is a design sketch; it is fixed only after steps 1 and 3.
   - The backbone is shared.
   - A bone-category branch finds the sacrum and hip bones.
   - A layered fragment decoder predicts up to K fragment layers per bone, so one pixel can belong to two layers.
   - An overlap map says where layers may coexist.
   - Each new part gets its own ablation.
5. **Baselines.** nnU-Net 2D, the category-then-fragment method of [Liu 2025](https://doi.org/10.1007/978-3-658-47422-5_72) (Swin UNETR + Mask R-CNN), our ConvNeXt U-Net, SegFormer and Mask2Former. All are re-trained on the same folds.
6. **Main runs, then the manuscript.** Three seeds, with statistics as in our hip work. Target journals are the same list as `Analysis/46`. Timeline about 10 weeks.

If the person prefers to keep the hip dataset central, option 2 stays ready as `Analysis/46` describes.
