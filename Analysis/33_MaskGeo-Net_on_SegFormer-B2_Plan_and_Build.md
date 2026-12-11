# Report 33: the backbone against SegFormer-B2, and MaskGeo-Net built on SegFormer-B2

**Date:** 11 December 2026 · **Step:** 61
**Your questions (11 December, 12:28):** How does the backbone compare with SegFormer-B2? What if MaskGeo-Net is built on top of SegFormer-B2, with SegFormer-B2 as its backbone? We must beat our backbone so the model is robust and defensible.
**Status:** the plan and the pass rule are fixed in this report **before** any run. The code is built and checked. The two runs wait for your decision and your launch.

---

## 0. The short answer

1. **The ConvNeXt U-Net backbone beats SegFormer-B2 on the 5-fold training data.**
   - Macro-F1: .822 against .812.
   - Three-seed ensemble: .841 against .813, significant.
   - Dice: .778 against .767, significant.

   **SegFormer-B2 is better on the test set and on FracAtlas.**
   - Test macro-F1: .784 against .765.
   - FracAtlas specificity: .93 against .67.
2. **MaskGeo-Net on SegFormer-B2 can prove one new thing.** The MaskGeo-Net heads would improve a second, different kind of backbone: a transformer as well as a CNN. SegFormer-B2 starts lower (.812), so a significant gain needs about .837, which is much more reachable than the .847 needed over the ConvNeXt U-Net.
3. **It cannot prove one thing.** It does not make MaskGeo-Net significantly better than the ConvNeXt U-Net. That still needs about .847, above the .844 ceiling measured in report 30. Both comparisons must be reported side by side, or a reviewer will see a moved goalpost.
4. **Two runs, seed 2026:**
   - `A3_segformer`: MaskGeo-Net on SegFormer-B2;
   - `S09_segformer_plainhead`: SegFormer-B2 with a plain class head, the fair backbone.

   With FracAtlas, each takes about 3.5 hours. They run in parallel.
5. **The code is built and checked.**
   - 40 unit tests pass, 5 of them new.
   - A CPU end-to-end run of both runs, exactly as named in the launcher, trains and predicts.
   - The ConvNeXt MaskGeo-Net is **bit-identical** to before: the same weights hash and the same outputs.

---

## 1. Step 1: the backbone against SegFormer-B2 (three seeds each)

Each number is a mean over seeds 2026, 3026 and 4026 (reports 23 and 29). The best value in each row is in bold.

| Measure | ConvNeXt U-Net (our backbone) | SegFormer-B2 |
|---|---|---|
| 5-fold macro-F1, one model, mean ± SD | **.822 ± .003** | .812 ± .008 |
| 5-fold macro-F1 by seed (2026, 3026, 4026) | **.825, .822, .820** | .817, .802, .816 |
| 5-fold macro-F1, three-seed ensemble | **.841** | .813 (difference significant, p = .036) |
| 5-fold accuracy | **88.2%** | 87.5% |
| 5-fold balanced accuracy | .804 | **.805** |
| Garden I-II recall | **.585** | .573 |
| 5-fold Dice of the fracture mask | **.778** | .767 (difference significant) |
| Test macro-F1, one model per fold | .765 ± .010 | **.784 ± .015** |
| Test macro-F1, ensemble | .779 | **.793** |
| Test accuracy | 85.3% | **85.7%** |
| FracAtlas AUC | .966 | **.973** |
| FracAtlas specificity | .67 | **.93** |
| FracAtlas Dice | .483 | **.491** |

**What the table means, in plain words.**
- On the 1,043 training femurs, the CNN backbone is slightly better at classification and clearly better at drawing the fracture.
- On the 210 test femurs, which were labelled by a committee with smaller masks, and on the unseen FracAtlas hospital, SegFormer-B2 holds up better. It is far better at saying "no fracture" on FracAtlas.
- SegFormer-B2 is therefore the more robust network outside the training data. That is the reason to try MaskGeo-Net on it.

**MaskGeo-Net, the ConvNeXt version, against both.**
- Against SegFormer-B2: +.020, +.019 and +.011 by seed. It is higher in every seed, but not significantly.
- Against the ConvNeXt U-Net: +.006 on average. The two are comparable.

---

## 2. Step 2: what MaskGeo-Net on SegFormer-B2 is, module by module

The heads are exactly those of MaskGeo-Net. Only the trunk under them changes.

1. **Trunk: the SegFormer-B2 encoder.** This is a transformer that reads the x-ray in four levels, at 1/4, 1/8, 1/16 and 1/32 of the input size, with 64, 128, 320 and 512 channels. It uses the same ImageNet weights as our SegFormer-B2 baseline.
2. **Mask decoder: SegFormer's own all-MLP decoder.** It mixes the four levels into one map and draws a **binary fracture mask**, which is the same target as MaskGeo-Net. Our SegFormer-B2 baseline instead draws a 6-colour mask and reads the class off the coloured pixels.
3. **Global context.** This is the average of the 1/32 features, followed by a new LayerNorm. SegFormer has no classifier head, so there is no pretrained one to reuse.
4. **Region pooling.** The 1/32 features are averaged **inside the predicted fracture mask** and weighted by how confident the mask is. This tells the head what the fracture region looks like.
5. **Geometry.** These are the same 8 numbers measured from the predicted mask:
   - confidence;
   - mean probability;
   - size;
   - centre (y, x);
   - height and width;
   - orientation.

   This tells the head where the fracture is and what shape it has.
6. **Class head.** One linear layer on the global context, the region features and the geometry gives the 6 classes.
7. **Training.** The recipe is the same as MaskGeo-Net's:
   - 60 epochs, 768 x 512, AdamW at 2e-4, a cosine schedule and batch 16;
   - teacher forcing for 30 epochs, so the heads first see the released mask and then their own.

**The fair backbone, `S09_segformer_plainhead`.** This is the same trunk, mask decoder and binary mask, with a plain class head on the global context only. It is to SegFormer-B2 what the ConvNeXt U-Net is to MaskGeo-Net. Without this run, any gain over the original SegFormer-B2 could simply come from adding a class head, and a reviewer would ask exactly that.

---

## 3. Step 3: what this can and cannot prove

| Claim | Possible with these runs? | What it needs |
|---|---|---|
| The MaskGeo-Net heads improve a transformer backbone | **Yes** | MaskGeo-Net on SegFormer-B2 at least about .837 at seed 2026 (+.025 over .812), and significant in at least 2 of 3 seeds |
| The MaskGeo-Net heads work on two backbones (plug-in claim) | **Yes**, if the claim above holds | ConvNeXt +.006 (comparable) plus a significant SegFormer gain |
| Best test-set and FracAtlas numbers of all our models | Possible | SegFormer is already strongest there |
| MaskGeo-Net significantly better than the ConvNeXt U-Net | **No** | about .847, above the .844 ceiling of report 30 |

**How to write it honestly in the paper.** Report both backbones in one table: "MaskGeo-Net heads on a CNN backbone, and on a transformer backbone". The ConvNeXt line stays "comparable". The SegFormer line is judged by the rule in section 4.

---

## 4. Step 4: the pass rule, fixed now, before any run

**Stage 1 (seed 2026, two runs).** `A3_segformer` passes only if all three hold:

1. Macro-F1 on the 5-fold data is at least **+.010 above `S09_segformer_plainhead`** (the same trunk with a plain head).
2. Macro-F1 is at least **+.010 above `S09_segformer_b2`** (the original SegFormer-B2, seed 2026, .817), so it must reach at least .827.
3. Dice is at least **.767**, the three-seed mean of SegFormer-B2.

If stage 1 fails, this direction stops and MaskGeo-Net on ConvNeXt stays final, as in report 32.

**Stage 2 (only if stage 1 passes).** Both runs are repeated with seeds 3026 and 4026, which is four more runs of about 3.5 hours each. The **final claim** uses the evaluation rule of report 22:
- MaskGeo-Net on SegFormer-B2 must be significantly better than its backbone, the plain-head SegFormer-B2, with p < .05;
- the test is the paired test on the same femurs, with Holm correction across the plain-head and original SegFormer-B2 comparisons;
- this must hold in **at least 2 of the 3 seeds**.

The comparison with the ConvNeXt U-Net is reported beside it in every case. It is not part of the pass rule.

**Odds, honestly.** MaskGeo-Net's heads added +.006 on ConvNeXt. On SegFormer-B2 the heads may help more, because the original SegFormer has no class head at all and its decision is read off a 6-colour mask. A +.010 gain over the plain head is about a 1 in 4 chance. Significance in 2 of 3 seeds is about 1 in 6. The dual encoder, which added SegFormer-B2 features to ConvNeXt, failed (.793, report 29). That was a different design: it fused two encoders, and its new parts started from zero.

---

## 5. Step 5: what was built and how it was checked

**Code (in `src/femurseg/slg.py`).**
- When the network name starts with `mit_` (the SegFormer encoders), the trunk is the smp SegFormer with a 1-channel mask instead of the smp U-Net. Every head and every training path is shared.
- A new plain-head variant gives the fair backbone. On ConvNeXt it is refused, because there the backbone is the existing ConvNeXt U-Net.
- DySample and the dual encoder are refused on SegFormer, because they are ConvNeXt-only parts.
- Run names: `slg:mit_b2:A3` (MaskGeo-Net on SegFormer-B2) and `slg:mit_b2:A1` (plain head).

**Checks (all pass).**

| Check | Result |
|---|---|
| ConvNeXt MaskGeo-Net unchanged (weights hash and outputs against the last commit) | bit-identical |
| Unit tests: MaskGeo-Net, networks, last round, new SegFormer trunk, launcher | 40 passed |
| New unit tests | parsing; trunk is SegFormer; head width (context + region + geometry against context only); forward, loss and backward; oracle mask changes MaskGeo-Net's decision but not the plain head's; ConvNeXt-only parts refused |
| CPU end-to-end of `A3_segformer` and `S09_segformer_plainhead` exactly as in the launcher (2 folds, 2 epochs, with their extra tests) | both train, predict and write every file |

---

## 6. Step 6: how to launch (after the pull request is merged)

1. Merge the pull request into `main`.
2. Open the launcher notebook in Kaggle and make **two copies**.
3. In each copy, set `BRANCH = "main"` and the run name:
   - copy 1: `RUN = "A3_segformer"`;
   - copy 2: `RUN = "S09_segformer_plainhead"`.
4. Attach two datasets to both copies:
   - the HUSJA-UA dataset `utopianstar/dataset`;
   - your private FracAtlas dataset, made from the PC folder `FracAtlas_kaggle_geometry`. It is the same one used by `A3_geometry_s3026` and `S09_segformer_b2_s4026`.

   Keep Internet on.
5. Accelerator: **GPU T4 x2**.
6. Click **Save Version → Save & Run All (Commit)**. Both run in the background, in parallel, for about 3.5 hours.
7. When both finish, put the two zips and the two notebooks in `results\_inbox\` on the PC and tell me. I will file them, apply the stage-1 rule above, and report.

---

## 7. Files

- `src/femurseg/slg.py`: SegFormer trunk and plain-head variant.
- `src/femurseg/nets.py`: plain head allowed for the SegFormer trunk only.
- `scripts/train_net.py`: help text.
- `kaggle/runs.json`: `A3_segformer` and `S09_segformer_plainhead` (step 61).
- `tests/test_segformer_trunk.py` (5 tests) and `tests/smoke_train_segformer.py`.
- `tests/test_slg.py`: the variant loops skip the SegFormer-only plain head.
