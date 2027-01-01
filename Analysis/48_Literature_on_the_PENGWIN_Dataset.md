# 48. Every paper that used the PENGWIN dataset: journals, gaps, methods, training and results

Step 77 · 2027-01-01 · answers the person's message:

> "search the literature and check in details which SCI journals utilized this dataset and whats the sota results. i need the list of all the articles used this dataset what research gap and what's their solution, did they also do the segmentation? what models they used and training and experimentation strategy. results."

**How I searched:**
- Consensus: two searches, 90 records, with and without a 2024+ filter.
- PubMed: "PENGWIN" gave 2 records.
- Web searches: arXiv, Springer, IEEE, grand-challenge and GitHub.
- The teams' code pages.

**What I could not search:**
- Citation indexes (OpenAlex, Semantic Scholar). They are blocked from this session, so a paper that uses PENGWIN without naming it in its title or abstract may be missing.
- Google Scholar's "cited by" list. Please run it once yourself on the challenge paper to confirm.

**Read depth:**
- The challenge summary was read through its full arXiv text.
- Papers marked "(abstract only)" were read as abstract or record only.

---

## 1. The short answer

1. **The X-ray task has been used by only three works.**
   - One SCI journal article: the organisers' own challenge summary in *IEEE Transactions on Medical Imaging* (Q1).
   - One conference paper by a participating team.
   - One master's thesis.

   No independent journal paper builds a new method on PENGWIN X-ray yet. That is an open field for us, and it also means we must re-implement the baselines ourselves.
2. **The current state of the art on X-ray** is fragment IoU **.774**, from team SMILE on the hidden official test set (600 images from 30 CTs). It used a two-stage nnU-Net with default settings.
3. **The CT task is used more**, by seven works besides the summary. Two are SCI journals (*Frontiers in Medicine*, *BMC Musculoskeletal Disorders*); the rest are AAAI, MICCAI workshops, conferences and preprints. The CT state of the art is IoU **.930** (MIC-DKFZ, nnU-Net).
4. **An important correction to my earlier suggestion:** letting one pixel belong to two fragments is **not new**. The second-placed X-ray team (MedIG) already predicts 10 overlapping channels per bone, and the winner uses primary and secondary fragment models. Our novelty must come from how the network *resolves* overlap, small fragments and false fragments (section 5), not from overlapping outputs alone.

## 2. Papers that used PENGWIN X-ray (synthetic X-ray, task 2)

| # | Paper | Venue, SCI? | Gap they address | Their solution | Segmentation? | Models, training | Results |
|---|---|---|---|---|---|---|---|
| 1 | [Sang 2026](https://doi.org/10.1109/tmi.2025.3650126), challenge summary | *IEEE TMI*, SCIE, Q1 | No benchmark for pelvic fragment segmentation in CT and X-ray | The challenge: 150 CTs from six centres (100 train, 20 val, 30 test); DeepDRR X-rays at 448×448, 400 per CT for training, 20 per CT for testing (600 test images); metrics are fragment and anatomy IoU, HD95 and ASSD; 16 teams | Yes | Five X-ray teams (below); runtime limit 10 min per case on a T4 | Best X-ray fragment IoU .7736; best CT .930 |
| 2 | [Liu 2025](https://doi.org/10.1007/978-3-658-47422-5_72) (team LME, FAU Erlangen; [arXiv](https://arxiv.org/abs/2504.11872)) | BVM 2025 proceedings (*Informatik aktuell*), conference, not SCI | Fragments overlap and vary in number | Category step (three Swin UNETR, one per bone), then fragment step (three Mask R-CNN on image plus bone mask, boxes above confidence .8), then masks multiplied and reordered | Yes | Swin UNETR and Mask R-CNN; Dice loss; COCO pre-training; tested zero padding and VM-UNet | Own 5,000-image test: fragment IoU .775 ± .10, category IoU .914. Official test: .715 (3rd). IoU falls as overlap rises; overlap handling left as future work |
| 3 | Persiani 2026, master's thesis, University of Bologna (abstract only; no DOI) | Thesis, not peer-reviewed | Multi-stage pipelines are slow | One light U-Net with several output channels for primary and secondary fragments of each bone | Yes | Single network, PyTorch | "Competitive" accuracy with faster inference; numbers not in the abstract |

### 2.1 The five X-ray challenge teams (from the TMI summary, Table V)

| Rank | Team | Method | Fragment IoU | Fragment HD95 (px) | Anatomy IoU | False fragments per image |
|---|---|---|---|---|---|---|
| 1 | SMILE ([code](https://github.com/yuepeiyan/PENGWIN_Challenge)) | Two-stage nnU-Net v2, default settings: three U-Nets for the bones, then models for primary and secondary fragments; connected components; Dice + cross-entropy; no extra data | **.7736** | 37.4 | .9238 | .50 |
| 2 | MedIG | Three UNet++ (one per bone), RegNetY-160 encoder, ImageNet weights; 10 overlapping channels per bone (1 primary + 9 secondary); Dice + cross-entropy + focal Tversky | .7640 | 40.9 | **.9268** | .42 |
| 3 | LME | Swin UNETR, then Mask R-CNN per bone (paper 2 above) | .7150 | 43.0 | .8760 | 3.12 |
| 4 | luckyjing | One Mask R-CNN (ResNet-50), instance segmentation with bone class | .7145 | 45.8 | .8125 | 2.11 |
| 5 | Puvvula-NIT | Not described | .5506 | 158.2 | .7599 | n/a |

**Failure modes the organisers report:**
- **Overlap:** occlusion and overlap cause both missed and false fragments. Anterior-ring fragments in inlet views become indistinguishable. Bowel gas and soft-tissue edges are mistaken for fracture lines.
- **Small fragments:** IoU falls as fragments get smaller and more numerous. The primary-and-secondary methods fuse small fragments. The instance methods over-split them or miss them, and produce more false fragments (2 to 3 per image against about 0.5).
- **What they suggest next:** multi-view or CT-informed methods, interactive segmentation, and real C-arm images.

## 3. Papers that used PENGWIN CT only (listed separately)

| # | Paper | Venue, SCI? | Gap | Solution | Fragment-level? | Models, training | Results |
|---|---|---|---|---|---|---|---|
| 1 | [Liu 2023](https://doi.org/10.1007/978-3-031-43996-4_30) (abstract only) | MICCAI 2023, *LNCS*, conference | First automatic pelvic fragment segmentation | Multi-scale distance-weighted network (FracSegNet); the origin of the dataset | Yes | Cascaded 3D U-Net | see row 2 |
| 2 | [Liu 2025](https://doi.org/10.3389/fmed.2025.1511487) | *Frontiers in Medicine*, SCIE | Fragments of many shapes and numbers; no public benchmark | Bone extraction, then distance-weighted fracture network (FDMSS-UNet); releases the 150 CTs | Yes (main fragment and minor fragments) | Cascaded 3D U-Net, then FDMSS-UNet; 120 train, 30 test; CTPelvic1K pre-training | Dice .986, local Dice .940, HD95 1.26 mm |
| 3 | [Nesheli 2025](https://doi.org/10.1186/s12891-025-09444-8) (abstract only) | *BMC Musculoskeletal Disorders*, SCIE | No comparison of CNN and transformer models on trauma CT | Compares U-Net, LinkNet (VGG19, ResNet-50) and UNETR in 2D and 3D | **No**: 30 fragment labels merged into 3 bones | 2D 192×192, 3D 128³; Dice + focal or cross-entropy; 5-fold | 2D U-Net Dice .991 (bones only) |
| 4 | [Liu 2026, FracSegmentator](https://doi.org/10.1609/aaai.v40i9.37675) (abstract only) | AAAI 2026, conference | Fragments in close contact, irregular fracture surfaces | Trauma-prior-guided contrastive learning with memory attention | Yes | CT bone regions; four datasets (whether PENGWIN is one is not in the abstract) | "State of the art on all four", numbers not in the abstract |
| 5 | [Jurgas 2025](https://doi.org/10.1007/978-3-032-05825-6_10) (title only) | *LNCS*, workshop | Variable fracture counts | Multi-step: anatomical and surface analysis | Yes | AGH group, a challenge participant | Not read |
| 6 | Huang 2026, PDANet ([arXiv 2601.14338](https://arxiv.org/abs/2601.14338)) | Preprint | Class imbalance among fragments | Partial decoder attention plus contour-weighted loss | Yes | 100 PENGWIN CTs plus other datasets | Dice .819 on PENGWIN CT (3D U-Net .686) |
| 7 | Han 2026 (abstract only; no DOI found) | ICBIP conference | Long-range context for comminuted fractures | 3D Swin-UNETR; fragments merged into 3 bones | **No** | One RTX 3090 | Dice .966 (bones only) |

## 4. What the literature tells us

1. **X-ray is nearly untouched in journals.**
   - Only the organisers' TMI summary is a journal article.
   - A new method on PENGWIN X-ray in a Q1 journal would be among the first. Reviewers will expect us to re-train the top challenge methods on our own split. SMILE's code is public, and MedIG's and LME's designs are fully described.
2. **The best X-ray results come from simple pipelines.**
   - The winner is two-stage nnU-Net at default settings.
   - The two instance methods (Mask R-CNN) lose, mostly by false fragments.
   - So the margin to beat is a well-tuned semantic pipeline, not an exotic model.
3. **Three gaps are documented but not solved:**
   - overlap in projection;
   - small and numerous fragments;
   - false fragments in instance methods.

   Fragment definition is also uncertain, especially in incomplete fractures.
4. **Several CT papers merge fragments into three bones.** Their Dice near .97-.99 is bone segmentation, not fragment segmentation, and must not be quoted as the fragment state of the art.
5. **Fair comparison needs care.** The official test set is hidden, so we must:
   - make our own split by CT from the 100 training CTs;
   - re-train SMILE, MedIG and LME-style pipelines on it;
   - quote the official .774 only as context.

## 5. What this changes in our plan

- **Drop:** "an overlap-capable output" as the contribution. MedIG already has it.
- **Keep:** overlap as the target, because it is the organisers' main failure mode.
- **Candidate architectural ideas**, to be checked for novelty before choosing. I have not found them on PENGWIN X-ray in what I could search.
  1. A per-bone, query-based mask decoder, where each query is one fragment with its own overlapping mask. Mask2Former-style models predict overlapping masks, and none was entered in the X-ray task. It joins the stability of semantic pipelines with instance separation, and aims at both fused small fragments and false fragments.
  2. Occlusion-aware decoding: predict where fragments overlap and which lies in front. The ground truth for this comes free from the CT behind each image, so it fits the organisers' "CT-informed" suggestion.
  3. Anatomy-conditioned fragment queries: bone masks (anatomy IoU is already .92) guide the fragment decoder. SMILE and LME do this by separate stages, not inside one network.
- **The headroom check** now needs four numbers before we design anything:
  - IoU on overlapping pixels;
  - IoU on small fragments;
  - false fragments per image;
  - the SMILE pipeline's own figures on our split.
- **Real X-ray test:** the reviewers' first question. The organisers plan real C-arm images; until then we should look for a small real pelvic X-ray set with fragment outlines. I found none public so far. The PXR150 set used by Bhuiyan 2026 has bone outlines, not fragment outlines (abstract only).

## 6. Not checked

- Google Scholar's list of papers citing the challenge summary, which this session cannot open.
- Results inside the Bologna thesis, FracSegmentator and Jurgas 2025, which were read as abstract or title only.
- The JCR quartiles for *Frontiers in Medicine* and *BMC Musculoskeletal Disorders*, which need the library's JCR access.
