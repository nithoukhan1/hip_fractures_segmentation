# Report 41: MaskGeo-Net on two new encoders (a larger transformer and a Mamba model): plan, pass rule, build and launch

**Date:** 12 December 2026 · **Step:** 69
**Your choice (16:38):** "Lets just try it New architecture (Mamba or larger transformers), if it doesnt work then we might use a complete new idea."
**Pass rule:** section 3. It was fixed before any run was launched, and it will not be changed after the results arrive.

---

## 0. The short answer

1. **Two new encoders were chosen** (section 2), one from each family you named:

   | Encoder | Family | Pre-trained on | Size | Why this one |
   |---|---|---|---|---|
   | **Swin-Base** | larger transformer | ImageNet-22k | 88 million parameters (3 times ConvNeXt-Tiny) | The standard large hierarchical transformer for U-Nets (Swin-UNet, Swin UNETR). Same 4-stage shape as ConvNeXt, so the decoder and MaskGeo-Net's heads fit unchanged. |
   | **MambaVision-Tiny** | Mamba (hybrid Mamba-transformer) | ImageNet-1k | 32 million parameters | The best-known 2D Mamba backbone with public weights (NVIDIA, CVPR 2025). Also 4 stages at the same strides. |

2. **Built:** both encoders plug into the same U-Net decoder, mask head and MaskGeo-Net heads that we have used all along. Nothing else changes: same images, folds, size (768 × 512), epochs (60), batch (16), seed (2026), loss and decision rule.
3. **Checked** (section 5):
   - 7 new unit tests pass, together with the related older ones.
   - A CPU end-to-end run of all four launcher entries trains and predicts.
   - **Our ConvNeXt models are untouched:** trained by the old and the new code, every prediction file is byte-identical.
4. **To launch:** merge PR 50, then launch **only two runs**: `A3_swinb` (about 8 hours) and `A3_mambavision` (about 5.5 hours). They can run at the same time. Section 4 has the steps.
5. **Odds:** about **1 in 50 for each encoder**, so about **1 in 25 that either passes**. This is the estimate given in report 40; nothing in the build changed it.
6. **If neither passes,** the architecture direction is closed. We then move to the "completely new idea" you mentioned.

---

## 1. What changes, in plain words

MaskGeo-Net has three parts:

1. an **encoder**, which turns the x-ray into feature maps;
2. a **decoder and mask head**, which draws the femur outline;
3. **MaskGeo-Net's heads**, which read the features inside the drawn outline plus its shape and decide the fracture class.

So far the encoder has always been **ConvNeXt-Tiny**, a modern convolutional network. In this step **only part 1 is swapped**. Parts 2 and 3 are the same code as before.

### 1.1 Swin-Base (the larger transformer)

- A transformer looks at the image as a grid of small patches and lets every patch "attend" to the others.
- Swin does this inside windows of 12 × 12 patches, shifts the windows between layers so that information flows across them, and halves the resolution at each of its 4 stages. This gives feature maps at 1/4, 1/8, 1/16 and 1/32 of the image size, exactly like ConvNeXt.
- We use the **Base** size pre-trained on ImageNet-22k (14 million images). The Large size would take about twice as long (about 16 hours), beyond Kaggle's 12-hour limit.
- One detail: Swin was pre-trained on 384 × 384 images. We tell it to accept any size (`strict_img_size=False`), so it pads the image to whole windows and computes the window masks for our 768 × 512 images. This is the library's own built-in option, not a change to the model.

### 1.2 MambaVision-Tiny (the Mamba model)

- **Mamba** reads the patches one after another, like a sentence, and keeps a running "memory" that is updated at each patch. The update depends on the patch itself (a "selective state space"). It is the main 2024-2025 alternative to attention.
- **MambaVision** (NVIDIA) uses convolutions in its first two stages. In stages 3 and 4, the first half of the blocks are Mamba blocks and the second half are attention blocks. On ImageNet, its paper reports a better balance of accuracy and speed than pure Mamba, transformer and convolutional models of similar size.
- **Why not MambaOut?** The MambaOut paper (CVPR 2025) showed that Mamba is not needed for image classification, but MambaOut itself falls short of true Mamba models on detection and segmentation. Our task is both. A true Mamba model is therefore the fair test of the "Mamba" idea, so we use MambaVision.
- **Running it on Kaggle without compiling anything.** Mamba's official package needs a compiled GPU extension. It has no ready-made build for Kaggle's current versions (PyTorch 2.11, Python 3.13), and building it from source did not work here. We compute Mamba's update with its **reference formula written in plain PyTorch** (from the Mamba paper; section 5 checks it against the formula step by step). It gives the same numbers, only a little slower. It always runs in full 32-bit precision, also during mixed-precision training, as the original GPU kernel does.
- **Weights:** NVIDIA's pre-trained file is downloaded from NVIDIA's Hugging Face page at the start of the run. The code stops at once if a single weight does not match the network, so a wrong file cannot pass unnoticed.
- **Licence:** MambaVision's code and weights allow non-commercial research use. They are installed at run time and are not copied into our repository. The paper must cite them and state this.

---

## 2. Why these two and not others

| Candidate | Decision | Reason |
|---|---|---|
| Swin-Base | **chosen** | Larger transformer, ImageNet-22k weights, 4 stages that match the U-Net. |
| MambaVision-Tiny | **chosen** | True Mamba, best public 2D Mamba weights, 4 matching stages, no GPU extension needed with the reference formula. |
| Swin-Large, ConvNeXt-Large | not chosen | About twice Swin-Base's 8 hours on the T4, beyond the 12-hour Kaggle limit. |
| MaxViT | not chosen | Its windows need image sides divisible by 7 × 32; our 768 × 512 images are not. |
| MambaOut | not chosen | No Mamba inside it (see 1.2), so it would not test the Mamba idea. |
| VMamba, other Mamba U-Nets | not chosen | No installable package with pre-trained 2D weights; their code relies on their own compiled GPU extensions. |
| A SegFormer encoder | already tried | Report 34: MaskGeo-Net on SegFormer-B2 did not pass (.791). |

**What the newest benchmarks say** (report 40, section 4.2): on medical images, convolutional networks equal or beat Mamba and transformer networks (Ghimire et al. 2025; the nnUZoo benchmark 2025). This is why the odds are low. The run tests whether our dataset is an exception.

---

## 3. The pass rule (fixed now, before any run)

### Stage 1: MaskGeo-Net on each new encoder (`A3_swinb`, `A3_mambavision`)

Each encoder is judged on its own, out of fold, seed 2026. **All four criteria must hold:**

| # | Criterion | Number needed |
|---|---|---|
| 1 | Macro-F1 | ≥ **.850** |
| 2 | Significantly better than the ConvNeXt backbone (`S10_m0_convnext_unet`, .825) | randomisation test per x-ray, p < .05 **after Holm adjustment across the 2 encoders** (the smaller p-value must be below .025, the larger below .05) |
| 3 | Gain over MaskGeo-Net on ConvNeXt as filed (`A3_geometry`, .838) | ≥ **+.010** |
| 4 | Accuracy and Dice | ≥ **88.4%** and ≥ **.767** |

- **The Holm adjustment** is there because we try two encoders. Trying two gives two chances to be lucky, so each must clear a stricter bar.
- **If neither encoder passes:** the architecture direction stops. MaskGeo-Net on ConvNeXt stays the proposed model, and we move to your "completely new idea".

### Stage 2: only for an encoder that passes stage 1

1. **The fairness control.** Run the plain U-Net on the same encoder (`S10_swinb` or `S10_mambavision`). MaskGeo-Net must be at least **+.010** above it.
   - **Why this is needed:** if the new encoder helps the plain U-Net just as much, the gain belongs to the encoder, not to MaskGeo-Net. Reviewers would then say "use the new encoder alone".
2. **Two more seeds** (3026 and 4026) of the winning MaskGeo-Net. The final claim needs significance against the seed-matched ConvNeXt backbone **in at least 2 of the 3 seeds**, as for every earlier claim.

### Reported beside the rule but not used to judge it

- The test set (210 femurs).
- Garden I-II recall.
- The mask-class disagreement count.
- The oracle test and the deletion test.
- Training time and peak GPU memory.

---

## 4. How to launch

1. Merge [PR 50](https://github.com/nithoukhan1/hip_fractures_segmentation/pull/50) into `main`.
2. Open a copy of your launcher notebook (`hipfx-launcher`). In the first cell, set `BRANCH = "main"` and `RUN = "A3_swinb"`.
3. Attach only `utopianstar/dataset`. No other input is needed.
4. Settings: **GPU T4 × 2** and **Internet on**. Internet is needed for the weights downloads.
5. Click **Save Version → Save & Run All (Commit)**. It runs in the background for **about 8 hours**.
6. Open a second copy and do the same with `RUN = "A3_mambavision"`, **about 5.5 hours**. The two can run at the same time.
7. **Do not launch** `S10_swinb` or `S10_mambavision`. They are stage 2 only and are needed only if an encoder passes stage 1.

**Check the first 10 minutes of each log:**

- `A3_mambavision`:
  - the pip line installs `mambavision==1.2.0` without errors;
  - the pre-flight line downloads `mambavision_tiny_1k.pth.tar` and then prints a micro-batch and the minutes per fold.
  - If it stops with "weights missing", tell me; nothing else will have run.
- `A3_swinb`: the pre-flight downloads the Swin-Base weights and prints the micro-batch and the minutes per fold.
- **Time:** the folds run two at a time (folds 0 and 1, then 2 and 3, then 4), so the run takes about 3 times the minutes per fold. Expected: about 160 minutes per fold for Swin-Base and about 110 for MambaVision.
  - If a log says **more than about 200 minutes per fold**, tell me. The time guard would then skip fold 4, because it only starts a fold that can finish inside 11 hours. The finished folds are kept, but the rule needs all five, so fold 4 would need a short extra run.

**When they finish:** put `results_A3_swinb.zip`, `results_A3_mambavision.zip` and the two notebooks in `results\_inbox\` and tell me. I will file them, apply the rule above and report.

---

## 5. Checks done before launch

| Check | Result |
|---|---|
| Mamba's reference formula against the step-by-step recurrence (all options on) | equal to 1e-5; stays in 32-bit under mixed precision |
| Both encoders: feature maps at 1/2 (empty), 1/4, 1/8, 1/16 and 1/32, at two image sizes that are not whole windows | correct channels (Swin 128/256/512/1024, MambaVision 80/160/320/640) and sizes |
| Plain U-Net and MaskGeo-Net on both encoders: forward, the project's loss, backward | finite; gradients reach every encoder stage |
| Class head uses each encoder's own pre-trained final normalisation layer | yes |
| ConvNeXt-only options (DySample, dual encoder) on the new encoders | refused with a clear message |
| The four launcher entries | same settings as the earlier runs; only the network changes |
| CPU end-to-end run of all four launcher entries (2 epochs, 2 folds, random weights) | train, predict and write every output file, including the oracle and deletion tests |
| ConvNeXt MaskGeo-Net and ConvNeXt U-Net trained by the old and the new code | every prediction file byte-identical; training curves identical apart from the timing column |
| Related older unit tests | pass |

**Speed check** (one CPU training step of MaskGeo-Net, 768 × 512, 2 images): ConvNeXt-Tiny 2.9 s, MambaVision-Tiny 3.7 s (1.3 times), Swin-Base 9.5 s (3.3 times). The launcher allows 3.3 times the ConvNeXt run for Swin-Base (about 8 hours) and 2.2 times for MambaVision (about 5.5 hours), because Mamba's step-by-step scan costs relatively more on a GPU than on a CPU.

**One fix found by these checks:** the first version of the scan made its backward pass slow (it re-allocated a full-size gradient at every step, so the cost grew with the square of the sequence length). Splitting the sequence once (`unbind`) made the MambaVision training step about twice as fast, with identical results (the scan test above passes with both versions).

**Not checkable here:** the real pre-trained weights. This session cannot reach Hugging Face, so the MambaVision weights file is checked by the run itself at start-up (the "weights missing" stop above). The file name and the loading steps follow NVIDIA's own loader in the package.

---

## 6. Files

- `src/femurseg/encoders.py` (new):
  - the two encoders;
  - Mamba's reference formula;
  - the weights loader;
  - the class-head pooling.
- `src/femurseg/slg.py` and `src/femurseg/nets.py`: the new encoders are used when the network name is one of them. The ConvNeXt and SegFormer paths are unchanged.
- `kaggle/run.py`: a new launcher field `pip_nodeps`, for packages installed without their pinned requirements. MambaVision pins older versions of timm and transformers, which would otherwise replace Kaggle's own.
- `kaggle/runs.json`: `A3_swinb`, `A3_mambavision` (stage 1); `S10_swinb`, `S10_mambavision` (stage 2 only).
- `tests/test_encoders.py` (7 tests) and `tests/smoke_train_new_encoders.py` (CPU end-to-end of the four entries).

---

## 7. References

- Liu Z, Lin Y, Cao Y, et al. Swin Transformer: hierarchical vision transformer using shifted windows. *ICCV* 2021.
- Hatamizadeh A, Kautz J. MambaVision: a hybrid Mamba-transformer vision backbone. *CVPR* 2025.
- Gu A, Dao T. Mamba: linear-time sequence modeling with selective state spaces. arXiv 2312.00752, 2023.
- Yu W, Wang X. MambaOut: do we really need Mamba for vision? *CVPR* 2025.
- Ghimire A, et al. When CNNs outperform transformers and Mambas: revisiting deep architectures for dental caries segmentation. arXiv 2511.14860, 2025.
- From claims to evidence: a unified framework and critical analysis of CNN vs. Transformer vs. Mamba in medical image segmentation (nnUZoo). arXiv 2503.01306, 2025.
