# Analysis 51: Fragment Query Network (the "slot model"): design, build and pilot rule

Date: 2027-01-01 (Step 80). Branch `claude/project-thread-wdqu3k`.
The person chose "Yes, PENGWIN + query decoder" (2027-01-01) after `Analysis/50` showed that all four headroom criteria hold.
Working name: **Fragment Query Network**. A name-clash check is still to do before writing the paper.

---

## 1. The problem it solves, in one paragraph

The best challenge methods describe each bone as "largest fragment" plus "all the other fragments in one mask". They then cut that second mask into islands. Fragments that touch or overlap in the X-ray become one island, so they are merged. We measured that this encoding, even fed the true labels, reaches only fragment IoU .937 and merges .27 fragments per image (`Analysis/50`). Our trained baseline of that family merges .76 fragments per image and scores .131 IoU on small fragments. The Fragment Query Network gives **every possible fragment its own output** ("slot"). A slot draws one whole mask, which may overlap another, touch it or be in pieces. No island-cutting step exists, so nothing is merged by construction.

---

## 2. The modules, one by one (what each is and why it is there)

Picture of the data flow:

```
X-ray (448 x 448)
   |
   v
[1] ConvNeXt-Tiny encoder ---- features at 1/4, 1/8, 1/16, 1/32 ----+
   |                                                                 |
   v                                                                 v
[2] U-Net pixel decoder (full resolution)                 [3] 30 slots (3 bones x 10)
   |-- 64-number pixel embedding per pixel                          |
   |-- 3 bone maps ------------------------------> anatomy mask --> [4] slot decoder, 3 layers
   |-- 1 fracture-line map (training only)                          |   (cross-attention to 1/16 + 1/32
   |                                                                |    features, self-attention)
   +-----------------------------> [5] mask = slot vector x pixel embedding; "fragment present" score
                                                                    |
                                                  [6] Hungarian matching per bone (training)
                                                  [7] keep slots with score >= .5 (inference)
```

1. **Encoder (ConvNeXt-Tiny, ImageNet weights).** This is the same backbone as our baseline, so any gain comes from the decoder and not from a bigger encoder.
2. **Pixel decoder (the U-Net decoder of the baseline, at full resolution).** It ends in 68 channels:
   - 64 form a "pixel embedding", a short description of each pixel;
   - 3 are bone maps (sacrum, left hip, right hip), learned from the union of each bone's fragments;
   - 1 is a **fracture-line map**. It is trained only to find where two fragments of the same bone meet (target: the inner rim of a fragment within 2 pixels of another fragment of that bone). It pushes the pixel embedding to separate fragments exactly where merging happens. It adds no step at inference.
   This full-resolution embedding is the **high-resolution mask branch** asked for by criterion 3 (small fragments).
3. **Slots (queries), anatomy-conditioned.** There are 30 learned vectors: 10 slot vectors shared by the bones, each plus one of 3 bone vectors. A slot therefore "knows" which bone it belongs to. Ten per bone is enough: at most 10 fragments per bone exist in the labels.
4. **Slot decoder (3 transformer layers).** In each layer, a slot first looks at the encoder features at 1/16 and 1/32 resolution (cross-attention, 980 positions with a position code). It then looks at the other slots (self-attention), so two slots learn not to claim the same fragment. With **anatomy-masked attention**, the slots of a bone may look only at positions inside that bone's predicted map (made lenient by max-pooling, and opened everywhere while the bone is not yet found). This follows the masked attention idea of Mask2Former, but the mask comes from anatomy.
5. **Outputs.** Each slot gives a full-resolution mask (its mask vector multiplied with every pixel embedding) and a "fragment present" score. Because masks of different slots are computed independently, **overlap is allowed**. This matters because 21% of bone pixels lie in overlap.
6. **Training by set matching.** For each bone, the 10 slots are paired one-to-one with the true fragments by the **Hungarian algorithm**, using the cheapest total of mask cross-entropy, Dice and score (as in DETR and Mask2Former). Fragment numbers 2 and higher have no fixed meaning (`Analysis/50` section 3.2), so no slot is tied to a number. The loss is:
   - matched slots: mask cross-entropy x 5 + Dice x 5 + score x 2;
   - unmatched slots: learn "absent";
   - every decoder layer is supervised (deep supervision);
   - bone maps: cross-entropy + Dice;
   - fracture-line map: weighted cross-entropy + Dice, x 0.5.
7. **Inference.** Keep a slot if its score is at least .5 and its mask has at least 100 pixels (30 and 300 are also reported). If two kept slots of one bone overlap with IoU .7 or more, the lower-scoring one is dropped as a duplicate.

Everything else is **identical to the baseline**: data, fold 0 split, intensity and geometric augmentation (the flip swaps the left and right hip slots), optimiser (AdamW, learning rate 3e-4, cosine schedule), 12 full epochs, batch 16, seed 2027, scoring code and checkpoint and resume.

Three switches for the ablations later: `--anatomy-mask 0`, `--anatomy-queries 0` (30 independent slots with no notion of bone), `--line-head 0`.

---

## 3. What is new, and what is borrowed (for the paper's novelty section)

| Part | Borrowed from | What is changed here |
|---|---|---|
| Slots with set matching | DETR, Mask2Former (natural images) | First use for fracture-fragment segmentation in X-ray (none found, `Analysis/49`); matching done **per bone** |
| Anatomy-conditioned slots | | Each slot = shared slot vector + bone vector |
| Anatomy-masked attention | Mask2Former's masked attention (mask from its own previous prediction) | Mask comes from the **bone maps** |
| Fracture-line map | Boundary heads in segmentation | Target defined as the contact zone between fragments of one bone, derived from the 2D labels |
| Overlap-capable masks | MedIG's overlapping channels | With no fixed channel per fragment number |
| Measured reason for the design | | The **representation ceiling** of the current encoding (.937, .27 merges per image), measured on true labels |

---

## 4. Checks done before any GPU time

1. **Unit tests:** `tests/test_pengwin_querynet.py`, 6 of 6 pass. They check:
   - the per-fragment targets;
   - that the fracture-line target lies only at the contact;
   - that matching recovers slots placed in shuffled positions, and that the loss of a perfect prediction is close to zero;
   - a forward and backward pass for all three switch settings;
   - that inference keeps two overlapping fragments and drops a duplicate;
   - that the flip moves left-hip fragments to the right-hip slots.
   `tests/test_pengwin.py` 5 of 5 pass.
2. **Learning check (CPU, 64 x 64, 300 steps):** on an image with two touching fragments of one bone plus a sacrum fragment, the network learned all three as separate fragments: IoU 1.0, 1.0 and 1.0, with 0 false and 0 merged fragments. The primary + secondary encoding merges those two touching fragments by construction.
3. **End-to-end smoke run** of the Kaggle script on fake data. It trained, saved a checkpoint, predicted and scored, and wrote all outputs.

---

## 5. Pilot rule (fixed now, before the first run)

Run `Q1_pengwin_querynet` on fold 0. It is compared with `P2_pengwin_baseline_long`: same data, split, schedule, seed and scoring. **The pilot passes only if all five hold:**

1. fragment IoU (image mean) **at least baseline + .03**;
2. fused fragments per image **at most half** of the baseline's;
3. small-fragment IoU (under 1,500 px) **at least baseline + .10**;
4. anatomy IoU **at least baseline - .01**;
5. false fragments per image **at most baseline + .20**, so that merges are not traded for false fragments.

- **If all five pass:** the 5-fold study (100 CTs, paired tests over CTs), the three ablations, SMILE's public nnU-Net pipeline as the external comparison, and the official test set if the challenge still scores submissions.
- **If any fails:** one more attempt at most (for example 6 decoder layers, or a larger pixel embedding), judged by the same rule. If that also fails, this direction stops (the "two attempts per direction" rule of `Analysis/46`).
- **If `P2_pengwin_baseline_long` stays below fragment IoU .70:** the pilot is still judged against it, but the 5-fold study then waits for a credible baseline (attempt 2 = SMILE's pipeline).

At fold-0 pilot stage, the differences per CT (20 CTs) are reported as numbers with their spread. Significance tests wait for the 5 folds.

---

## 6. How to launch (after `P2_pengwin_baseline_long` is running or done)

1. Open **hipfx-launcher** on Kaggle. Check that `anaklusm0s/xray-pengwin` is attached.
2. Settings: **GPU T4 x2**, Internet **on**.
3. In the first cell set `BRANCH = "claude/project-thread-wdqu3k"` and `RUN = "Q1_pengwin_querynet"`.
4. Click **Save Version**, choose **Save & Run All (Commit)**, then **Save**. Estimated 4.5 to 5.5 hours: this is not measured on a GPU yet, and the log prints images per second after every epoch.
5. If the log ends with **PAUSED** (over 11 hours), open the notebook, **Add Input -> Notebook Output**, pick that version's output, and Save Version again with the same RUN. It continues from the last epoch.
6. When it finishes, put `results_Q1_pengwin_querynet.zip` in `results\_inbox\`.
