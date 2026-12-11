# Report 36: the SAM run, built and checked, and how to launch it

**Date:** 11 December 2026 · **Step:** 64
**Your decision (11 December):** "One SAM run first" (the card of report 35).
**Pass rule:** fixed in report 35, section 4, before this code was written. It is unchanged here.

---

## 0. The short answer

1. **One run, `A3_medsam`: MaskGeo-Net with self-prompted MedSAM refinement.**
   - It does not retrain MaskGeo-Net. It loads the 5 fold weights of the filed proposed model (seed 2026, the same weights used for every result of report 23 and on FracAtlas) and adds MedSAM on top.
   - Expected time is **about 75 minutes** on Kaggle T4 × 2.
2. **The code is built and checked.**
   - 45 unit tests pass, 5 of them new.
   - MaskGeo-Net's training is byte-identical to before: same predictions, checked against the last commit.
   - A CPU end-to-end run of `A3_medsam` exactly as in the launcher passes. In that run the "without refinement" predictions are **identical**, number for number, to those of the trained MaskGeo-Net, so the comparison isolates MedSAM's effect exactly.
3. **To launch:** merge the pull request, then start one launcher copy with `RUN = "A3_medsam"`. Attach HUSJA-UA and your FracAtlas-geometry dataset (it holds the weights), and keep Internet on. Steps are in section 3.

---

## 1. Step 1: what the run does, module by module, in plain words

| Step | What happens | Trained? |
|---|---|---|
| 1. MaskGeo-Net draws a first fracture mask | the filed proposed model, fold weights loaded unchanged | no (already trained) |
| 2. Self-prompt | a box around MaskGeo-Net's own predicted region (probability at least 0.5) with a 10% margin; no human box | rule, no training |
| 3. MedSAM refines the outline inside the box | MedSAM (`wanglab/medsam-vit-base`, Apache-2.0), input 1024 × 1024 | image encoder **frozen**; **mask decoder fine-tuned** (about 4 M numbers) on each fold's training femurs only |
| 4. MaskGeo-Net's heads read the refined outline | region pooling and geometry from the refined outline, then the class head decides | no (heads as trained) |
| 5. Output | the 6-class decision, and the refined outline as the segmentation (its Dice) | – |

**How MedSAM's decoder learns our annotators' style.**
- For each fold it sees the training femurs that have a fracture mask, about 500 per fold.
- Each epoch, a box is drawn around the released mask with a random margin (0–20%) and small random shifts (±5% per side), so it learns to cope with imprecise boxes like MaskGeo-Net's.
- It learns to draw the released outline inside the box, with cross-entropy plus Dice on the 256 × 256 mask, over 20 epochs.
- It never sees the held-out fold or the test set, so there is no leakage.

**A femur on which MaskGeo-Net draws no region keeps no region.** MedSAM is only asked where MaskGeo-Net already found something, which is the meaning of "self-prompted".

**Why MaskGeo-Net is not retrained.** The heads already read whatever outline they get. That is exactly how the oracle test gave them the perfect outline. Loading the filed weights:
- makes the run about 75 minutes instead of 4–5 hours;
- lets us compare the refined and unrefined versions of the **same** network femur by femur, so any change is MedSAM's alone.

---

## 2. Step 2: the pass rule (unchanged, report 35, section 4)

`A3_medsam` passes only if **all** hold, on the 5-fold training data:

1. macro-F1 at least **.850**;
2. p < .05 against the seed-matched backbone (ConvNeXt U-Net, seed 2026, .825), with a positive difference;
3. at least **+.010** over MaskGeo-Net seed 2026 (.838), so at least .848;
4. accuracy at least 88.4% and Dice at least .767.

**What the run also reports** (not part of the rule):
- refined against unrefined, the same network femur by femur;
- the oracle test;
- region deletion;
- the test set;
- the refined outline's Dice against MaskGeo-Net's own.

**Odds, as said before: about 1 in 20.** The perfect outline gave .845 for this seed, below .850. The run can pass only if MedSAM's outline helps the decision more than the annotators' outline does.

---

## 3. Step 3: how to launch

1. Merge the pull request into `main`.
2. Open a copy of your launcher notebook (`hipfx-launcher`).
3. In the first cell, set `BRANCH = "main"` and `RUN = "A3_medsam"`.
4. Attach two inputs:
   - `utopianstar/dataset`, the HUSJA-UA dataset;
   - **your private dataset made from the PC folder `FracAtlas_kaggle_geometry`**, the same one used by `A3_geometry_s3026`. It holds `weights/A3_geometry/fold0.pt … fold4.pt`, and the run finds it automatically.
5. Settings: **GPU T4 × 2, Internet on**, because MedSAM's weights download from Hugging Face.
6. Click **Save Version → Save & Run All (Commit)**. It runs in the background for about 75 minutes.

**What you should see in the log.**
- `loaded the trained weights …/A3_geometry/fold0.pt (md5 …); no training`
- `MedSAM decoder epoch 1/20 loss …`, with the loss falling.
- `MedSAM (wanglab/medsam-vit-base) decoder fine-tuned on … training femurs`
- the usual prediction lines and the summary.

**If it stops with "no A3_geometry/fold0.pt under /kaggle/input",** the FracAtlas-geometry dataset is not attached.

**When it finishes:** put `results_A3_medsam.zip` and the notebook in `results\_inbox\` and tell me. I will file it, apply the rule above and report.

---

## 4. Step 4: files

- `src/femurseg/medsam.py` (new): the self-prompt box, SAM input frame, decoder fine-tuning, refinement, and the wrapper around MaskGeo-Net.
- `scripts/train_net.py`: new options and a new extra test.
  - `--trained-weights` loads fold weights instead of training; `auto:<RUN>` finds them under `/kaggle/input`.
  - `--medsam`, `--medsam-id` and `--medsam-epochs` control the refinement.
  - The extra test `unrefined` gives the same network without refinement.
- `kaggle/runs.json`: `A3_medsam` (step 64).
- `tests/test_medsam.py` (5 tests) and `tests/smoke_train_medsam.py` (CPU end-to-end, about 3 minutes).

Sources:
- [MedSAM, Ma et al., Nature Communications 2024](https://www.nature.com/articles/s41467-024-44824-z.pdf)
- [MedSAM weights on Hugging Face (Apache-2.0)](https://huggingface.co/wanglab/medsam-vit-base/blob/refs%2Fpr%2F1/README.md)
- [SAM in transformers](https://github.com/huggingface/transformers/blob/main/docs/source/en/model_doc/sam.md)
