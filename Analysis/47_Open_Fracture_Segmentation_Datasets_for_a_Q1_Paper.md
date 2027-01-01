# 47. Open bone fracture segmentation datasets for a Q1 segmentation paper

Step 75 · 2027-01-01 · answers the person's message of 1 January:

> "my aim is to publish an article with a segmentation task done for my phd work … if you think this dataset is not good for it then we can search another open source bone fracture segmentation dataset … what do you suggest?"

Papers and dataset pages named here were opened in this session or earlier ones. Those seen only as an abstract or a listing are marked "(abstract only)".

---

## 1. Is our hip dataset good for a segmentation paper?

**Yes as a dataset, but not for a plain "higher Dice" paper.**

- HUSJA-UA is real clinical data: 1,253 femurs with fracture outlines and classes. Only the base article has published on it.
- But on the training folds, the femur explains 78.5% of the Dice variance and the network only 0.3% (`results/analysis/label_limit/report.txt`). No network can raise Dice much there. Our 62 runs agree.
- The one place with real segmentation headroom is the committee-reviewed test set. Neck outlines there are drawn 1.6 to 1.9 times too large by every model (`Analysis/46` section 4). That is what the Protocol-Aware Evidence Network targets.

## 2. Every open fracture dataset with real fracture masks

A recent review of 53 radiograph fracture studies lists FracAtlas as the only public radiograph fracture dataset with pixel masks ([Sheikh 2026](https://doi.org/10.4103/jmp.jmp_67_26)). I found three more outside radiographs, plus one announced but not released.

| Dataset | Modality, body part | Size | Fracture labels | Licence, access | Best published result | Fits 2×T4? |
|---|---|---|---|---|---|---|
| HUSJA-UA (ours) | X-ray, hip | 1,253 femurs | Fracture-region polygons and 6 classes | IEEE DataPort | Dice .77 (test), accuracy 86.19% | Yes (done) |
| FracAtlas ([Abedeen 2023](https://doi.org/10.1038/s41597-023-02432-4)) | X-ray, hand, leg, hip, shoulder | 4,083 images, 717 fractured | Binary fracture polygons | CC BY 4.0, figshare | Mask mAP50 .63 (Ahmed 2026, abstract only) | Yes |
| PENGWIN, X-ray task ([Sang 2026](https://doi.org/10.1109/tmi.2025.3650126)) | Synthetic X-ray (DeepDRR), pelvis | 50,000 training images from 100 CTs, 448×448 | Fragment masks for sacrum, left and right hip bone; **overlapping**, multi-label | Training set CC BY 4.0, [Zenodo](https://doi.org/10.5281/zenodo.10913195), 35 GB; test set hidden | Fragment IoU .774 (team SMILE) | Yes (2D) |
| PENGWIN, CT task (same paper; [Liu 2025](https://doi.org/10.3389/fmed.2025.1511487)) | CT, pelvis | 150 scans | Fragment masks | CC BY-NC-SA 4.0, Zenodo; test hidden | Fragment IoU .930 (MIC-DKFZ nnU-Net); observers agree .985 | Hard (3D, 12-hour sessions) |
| RibFrac ([Yang 2024 preprint](https://doi.org/10.48550/arXiv.2402.09372)) | CT, ribs | 660 scans, about 5,000 fractures | Voxel fracture masks, 4 types | grand-challenge; test hidden | FROC sensitivity 82.98%; Dice .55 to .85 across 62 studies ([William 2026](https://doi.org/10.3389/frai.2026.1975579)) | Hard (3D) |
| GRAZPEDWRI-DX with SAM3 masks ([Kulkarni 2026](https://doi.org/10.1109/ICMLA69890.2026.00076), abstract only) | X-ray, paediatric wrist | 13,550 images | Automatically generated polygons | "will be publicly released": not available yet | Mask mAP50 .726 | — |

Datasets that look relevant but have **no fracture masks**: GRAZPEDWRI-DX (boxes), MURA, HBFMID (boxes), VinDr-SpineXR (boxes), PlaTiF (tibia masks, not fracture masks), RSNA cervical spine (labels).

## 3. What each option means for a Q1 segmentation paper

1. **Stay with the hips and add FracAtlas (the Protocol-Aware Evidence Network, `Analysis/46`).**
   - Real clinical data, and our 62 runs become the baselines.
   - The win is on test Dice under the committee protocol, FracAtlas and transfer.
   - Risk: it rests on the outline-protocol story, and the pre-check may show too little room.
   - About 1 in 4.
2. **Switch to PENGWIN X-ray pelvic fragment segmentation (new).**
   - A clean, published benchmark (IEEE TMI, a Q1 journal) where segmentation itself still has clear headroom. The organisers call the best fragment IoU of .774 "insufficient for reliable clinical use".
   - The cause is named: fragments overlap in the projection. [Liu 2025](https://doi.org/10.1007/978-3-658-47422-5_72) showed IoU falls as overlap grows and left overlap handling as future work.
   - That invites a true architecture change: a decoder that predicts overlapping fragment layers, guided by bone-category masks.
   - It stays in the hip and pelvis area, so the thesis keeps one story.
   - 2D at 448×448 fits our T4s well.
   - Risks:
     - the images are synthetic;
     - the official test set is hidden, so we compare on our own split (grouped by CT) against re-trained top methods, not against the leaderboard;
     - 35 GB to move into Kaggle;
     - novelty check on overlap-aware X-ray segmentation not yet done.
   - About 1 in 4 to 1 in 3, once the novelty check passes.
3. **CT datasets (PENGWIN CT, RibFrac).**
   - nnU-Net already dominates, and the CT task is close to observer agreement.
   - 3D training does not fit Kaggle's 12-hour T4 sessions for five folds and several seeds.
   - About 1 in 10 for us.
4. **FracAtlas alone.** Small (717 fractured images), already used by many papers. About 1 in 10.

## 4. Suggestion

- **Recommended: option 2, the PENGWIN X-ray task, as the Q1 segmentation paper.** Keep the hip work as a second paper (MaskGeo-Net for a Q2/Q3 journal).
- Reasons:
  - It is the only open dataset where segmentation accuracy itself has documented headroom and a named cause. That matches "outperform the state of the art on a segmentation task".
  - It fits our compute.
  - It keeps the thesis on hip and pelvic fractures.
- Before building, three cheap checks, each with a stop rule:
  1. **Novelty check:** a literature search on overlap-aware, layered or amodal segmentation in X-ray. Stop if a published method already does it.
  2. **Data check:** move the 35 GB into Kaggle, or a fixed subset such as 100 views per CT (10,000 images).
  3. **Headroom check:** one fold-0 run of our ConvNeXt U-Net as a multi-label fragment segmenter, with IoU split by overlap. Go on only if overlapping pixels are clearly worse than the rest.
- If the person prefers to keep the hip dataset central, option 1 stays ready, as `Analysis/46` describes.
