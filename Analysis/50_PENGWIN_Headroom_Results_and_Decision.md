# Analysis 50: PENGWIN X-ray headroom results, judged against the fixed rule

Date: 2027-01-01 (Step 79). Run `P1_pengwin_headroom` (register line 87), commit e79bc26, 2 x T4, 75 minutes, exit code 0.
Files: `results/P1_pengwin_headroom/` (summary, metrics, ceiling, label statistics, per-image table, training log).
Rule: `Analysis/49` section 5, fixed before the run.

---

## 1. What was measured (reminder)

1. **Representation ceiling.** This part has no network. The 2,000 true label images of the 20 held-out CTs (100 views each) go through the encoding used by the best challenge entries: the largest fragment goes to a "primary" mask and all others are merged into one "secondary" mask. The fragments are then decoded back with connected components. The score shows what any network using this encoding loses, even with perfect pixels.
2. **Trained baseline.** A ConvNeXt-Tiny U-Net with the same encoding: 6 outputs (primary and secondary for the sacrum, the left hip and the right hip), 40 epochs of 4,000 views, scored on 500 held-out views (25 per CT). No view of a held-out CT was used for training.

---

## 2. Results

### 2.1 Labels of the held-out CTs

| Measure | Value |
|---|---|
| Fragments per image | mean 5.17, median 5, maximum 8 |
| Fragments per bone (mean) | sacrum 1.52, left hip 2.12, right hip 1.52 |
| Images with at least one secondary fragment | 100% |
| Largest fragment of a bone carries number 1 | 95.4% |
| Bone pixels in overlap (two or more fragments) | 21.1% (the copy check sample gave 20.2%) |

### 2.2 Main table

| Measure | Representation ceiling (true labels) | ConvNeXt U-Net baseline |
|---|---|---|
| Fragment IoU (image mean) | .937 | .685 |
| Fragment IoU (all fragments pooled) | .922 | .666 |
| Anatomy IoU | .994 | .889 |
| False fragments per image | .23 | .40 |
| Fused fragments per image | .27 | .76 |
| Recall in overlapping pixels | .972 | .806 |
| Recall outside overlapping pixels | .990 | .934 |
| Fragment IoU, small fragments (under 1,500 px) | .711 | .131 |
| Fragment IoU, medium fragments (1,500 to 10,000 px) | .862 | .509 |
| Fragment IoU, large fragments (over 10,000 px) | .974 | .804 |

Training: loss 1.17 to 0.145; 36 images per second; 73 minutes.

### 2.3 Where the baseline loses (from `per_image.csv`)

| Fragments in the image | Images | Fragment IoU |
|---|---|---|
| 3 | 19 | .799 |
| 4 | 149 | .763 |
| 5 | 157 | .711 |
| 6 | 120 | .624 |
| 7 | 40 | .545 |
| 8 | 15 | .372 |

- The more fragments an image has, the worse the score: from .80 with 3 fragments to .37 with 8.
- 55% of the held-out images contain at least one fused fragment.
- Views with simulated K-wires and screws (view 250 and later) score the same as views without them (.687 against .683), so implants are not the problem.
- Per CT, the scores range from .405 (CT 087) to .822 (CT 072). Reporting by CT is therefore necessary, and the later paired tests must be done over CTs.

---

## 3. Judgement against the rule of `Analysis/49` section 5

**5.1 Is the baseline credible?** It needs fragment IoU of **at least .70**. It got **.685: not met** (by .015).
For orientation only: SMILE's two-stage nnU-Net scored .7736 on the hidden test and LME .775 on their own split. Those are other test sets, so they are not a direct comparison. Our short run (about 4 passes over the training views) is below that level. Following the rule, **the baseline is fixed first**, with at most two attempts.

**5.2 Is there structural headroom for the query-based decoder?** Any one of four criteria is enough. **All four hold**, and by wide margins:

| Criterion | Threshold | Result | Holds? |
|---|---|---|---|
| 1. Ceiling fragment IoU | at most .95 | .937 | yes |
| 1. or ceiling fused fragments | at least .10 per image | .27 | yes |
| 2. Recall outside minus inside overlap | at least .10 | .128 | yes |
| 3. Small-fragment IoU below large | at least .20 | .673 (.131 against .804) | yes |
| 4. Baseline fused fragments | at least .15 per image | .76 | yes |

**5.3 Stop?** No. The stop condition needs none of 5.2 to hold.

**5.4 Which parts to build** (as fixed):
- Criteria 1 and 4 hold, so the main method is the **query-based fragment decoder per bone**, with anatomy-conditioned queries.
- Criterion 2 holds (gap .128), so add the **fracture-line head** and an overlap-aware mask loss. **Depth-aware decoding is not needed**: it was reserved for a gap of at least .20.
- Criterion 3 holds, so add a **high-resolution mask branch** so that queries can draw small fragments.
- False fragments are .40 per image, below the .5 threshold, so the "no fragment" score stays at its default. It is not a separate component.

### 3.1 What the ceiling tells a reviewer (the core argument of the paper)

With perfect pixels, the encoding of the current best methods still:
1. caps the fragment IoU at **.937**;
2. fuses **.27 fragments per image**;
3. splits or drops enough small fragments that the ceiling on them is **.711**;
4. creates **.23 false fragments per image**, because one fragment seen in two parts (cut by overlap or occlusion in the projection) becomes two islands.

No training of that family can recover these losses. A decoder whose outputs are one full mask per fragment (which may overlap, touch or be in several parts) does not have this ceiling. This is a measured, structural reason for the new architecture, and it is not a tuning result.

### 3.2 One honest correction to `Analysis/49`

`Analysis/49` said fragment numbers are arbitrary. The labels show that the largest fragment of a bone carries number 1 in **95.4%** of cases. So number 1 works almost as "main fragment", and the claim holds only for the **secondary** fragments: numbers 2, 3 and higher have no fixed meaning. The argument for set prediction rests on those, and on the fusion measured above.

---

## 4. Next steps

1. **Baseline fix, attempt 1** (run `P2_pengwin_baseline_long`, about 4 to 4.5 hours on 2 x T4): the same network, now with **12 full epochs**. In each epoch every one of the 40,000 training views (80 CTs x 500) is used exactly once, in a new order each epoch. That is 480,000 images, 3 times the headroom run. Changed on the person's request (2027-01-01):
   - **Full epochs instead of 4,000 random views.** The headroom run drew views at random, with repeats. Now every view is seen once per epoch.
   - **Repeatable.** The headroom run's intensity augmentation was not seeded. Now the view order, the intensity augmentation (seeded by seed, epoch and view), the GPU augmentation and the starting weights are all fixed by `--seed 2027`, and cuDNN runs in deterministic mode. Two CPU runs gave byte-identical results. On GPU, a few operations (for example the backward pass of up-sampling) add numbers in a varying order, so a re-run can differ in the last decimals, not in the conclusion.
   - **Why 12 and not 100 or 200 epochs.** One full epoch takes about 18.5 minutes (36 images per second). 100 full epochs would take about 31 hours, beyond Kaggle's 12-hour limit. The 500 views of one CT are very alike, so the count that matters is how many images the network sees, not how many "epochs". The pre-trained encoder and the cosine schedule also limit over-fitting, and the held-out CTs show it if it happens.
   - It also reports the smallest kept fragment at 30 and 300 pixels next to the default 100.
   - Pass: fragment IoU at least .70. If it fails, attempt 2 is SMILE's public nnU-Net pipeline (github.com/yuepeiyan/PENGWIN_Challenge) on our fold 0, which we need later as the main comparison anyway.
2. **Build the query-based fragment decoder** (in parallel, in code only): ConvNeXt-Tiny encoder and pixel decoder, 3 bones x 10 queries, Hungarian matching on mask Dice + focal loss + "no fragment" score, anatomy-conditioned queries, fracture-line head, high-resolution mask branch. Smoke-tested on fake data before any GPU use.
3. **Pilot rule for the decoder, to be fixed before its first run:** on fold 0 against the best baseline of step 1, fragment IoU at least +.03, fused fragments at most half, small-fragment IoU at least +.10.
4. Then 5 folds with paired tests over CTs, SMILE's pipeline as the external comparison, and the official test if the challenge page still accepts submissions.
