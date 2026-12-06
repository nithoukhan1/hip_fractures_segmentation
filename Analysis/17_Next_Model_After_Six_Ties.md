# 17. Which model next? Why the earlier ideas tied, how the ConvNeXt U-Net works, and what we have not tried (2026-12-05)

**Ask (the person, 2026-12-05):** why did the new model fail again; what novel idea should we try now; explain every module of a design; explain the ConvNeXt U-Net, and whether attention or a feature extractor would help. The priority is a model that beats our baselines on HUSJA-UA; generalisation to FracAtlas can go to future work.

**No code is written before the person picks an option (section 8).**

---

## 0. Short answer

1. **Why it failed.** The modules worked as built: the zoom crop found the fracture in 99% of cases, and the geometry was measured. But the errors that remain are grade errors (Evans I-II against III-V, Garden I-II against III-IV) on femurs that most of our 28 runs get wrong in the same way, and that human readers also grade inconsistently. Adding modules on top of the same ImageNet features does not change what the network can see in those femurs.
2. **What we have NOT tried** is changing *what the network learns from*, rather than adding modules:
   - better starting features (new self-supervised encoders such as DINOv3, or radiograph foundation models), and
   - learning from other networks (distillation or mutual learning), which our own data say carries most of the room left. A ConvNeXt U-Net and a SegFormer averaged reach .840 out of fold.
3. **Recommendation:** the **Peer-Distilled Fracture Network**. A ConvNeXt U-Net with DINOv3 weights is trained together with a SegFormer peer, and each learns from the other's predictions as well as from the labels. Only the ConvNeXt U-Net is used at test time, so it is one network of the same size as the baseline. About 4.5 h on Kaggle.
4. **Honest odds against Rule A** (at least .845, significantly better than both ConvNeXt U-Net runs): about **1 in 6**. That is the best of the options, but still more likely to fail than to pass. Section 6 explains why: with 1,043 femurs, a gain must be about +.02 macro-F1 before it can reach p < .05, and our best ensembles reach +.015 to +.016.

---

## 1. Why the Weak-Spot-Targeted Fracture Network failed (from `Analysis/16` section 10)

| What we expected | What happened | Why |
|---|---|---|
| A close-up crop would separate the grades | Grade errors 64 against 65 | The crop found the fracture (pointing game .993), but the grade is still ambiguous at higher resolution. Higher resolution alone also did not help the grade in the screening (`Analysis/11`: 1152 × 768 had the best Dice but macro-F1 −.031) |
| Mask geometry would fix location | Neck against pertrochanteric 23 against 26; subtrochanteric 11 against 8 | A small gain and a small loss: no net change |
| Grade smoothing would soften ambiguous labels | No change in grade errors | It made the network less sure, not more right |
| The gate would remove false alarms | False alarms 3 against 3; missed fractures 26 against 19 | The baseline already had only 3 false alarms; the gate's cost fell on faint fractures with an empty mask |

**The common pattern across all six tied methods** (SLG-Net, RefFrac, segment-and-zoom, the Boundary-Guided Consensus Network, the Fracture-Aware Multi-Task YOLO, and this network): each added structure on top of the **same kind of features** (ImageNet-pretrained, learnt from 1,043 labelled femurs) and the **same hard labels**. The weak-spot check (`Analysis/16` section 3) shows that 36 femurs are wrong in all 28 runs, 31 of them with most runs agreeing on another class. Published reader agreement for these grades is moderate: Garden four-grade kappa about .49 (.18–.43 in elderly patients); AO pertrochanteric subgroups about .3. So a part of the remaining error is label ambiguity that no architecture can remove.

---

## 2. The ConvNeXt U-Net, our baseline, in plain words

It is a single network with one shared "eye" and two outputs. Input: one femur crop, 768 × 512 pixels.

```
x-ray crop (768 x 512)
   |
   v
ENCODER: ConvNeXt-Tiny (27.8 M parameters, ImageNet-22k pretrained)
   stem: 4x4 patches  ->  stage 1 (96 channels, 1/4 size)
                      ->  stage 2 (192 channels, 1/8)
                      ->  stage 3 (384 channels, 1/16)
                      ->  stage 4 (768 channels, 1/32 = 24 x 16)
   |                         |                         |
   | skip connections        |                         v
   v                         v              CLASS HEAD: global average pooling,
DECODER: U-Net (4.1 M parameters)           LayerNorm, dropout, linear -> 6 classes
   5 up-sampling blocks (256, 128, 64,      (no fracture, Garden I-II, Garden III-IV,
   32, 16 channels); each doubles the       Evans I-II, Evans III-V, subtrochanteric)
   size and joins the encoder map of
   the same size (the "skip")
   |
   v
MASK HEAD: one channel, fracture or not, per pixel (768 x 512)
```

- **Encoder.** It turns the image into feature maps, going from fine detail (stage 1: edges, cortex lines) to broad context (stage 4: which part of the femur, overall shape). Each ConvNeXt block uses a large 7 × 7 depth-wise convolution, LayerNorm and a small two-layer perceptron. This gives it a wide view, similar to a transformer, at the cost of a CNN.
- **Decoder.** It rebuilds a full-size picture from the deep features. The skip connections pass the fine detail of the early stages straight across, so the mask outline is sharp.
- **Two heads, one training.** The class head reads only the deepest features. The mask head reads the decoder. The loss is cross-entropy (class) plus BCE and Dice (mask), with equal weight. Because both heads share the encoder, the mask teaches the encoder where the fracture is, which helps the class.
- **Decision.** A femur is called fractured if its fracture score is at or above the threshold fitted out of fold (Youden). The class is then the top fracture class.

**Would attention or an extra feature extractor help?** We have tested this directly, and it did not help:

| What we added | Where it is | Result against the ConvNeXt U-Net (out of fold) |
|---|---|---|
| Region attention: pooling from the predicted mask, plus geometry | SLG-Net region and geometry runs (`Analysis/06`, `Analysis/09`) | Best single run .838 (not significant), more false alarms |
| Frequency-aware skip fusion and edge-guided attention, boundary and distance heads | Boundary-Guided Consensus Network (`Analysis/13`) | Dice +.005, macro-F1 level |
| A second feature extractor on the zoom crop | Segment-and-zoom (`Analysis/11`), this network | .833 and .817 |
| Reference-bank attention to healthy femurs and the opposite hip | RefFrac (`Analysis/08`, `Analysis/10`) | Level |
| Neck attention and a class head on YOLO | Fracture-Aware Multi-Task YOLO (`Analysis/15`) | .724 |
| A larger encoder (ConvNeXt-Small), higher resolution | Screening (`Analysis/11` section 7) | No gain |

The reason is the same as in section 1. Attention decides *where* to look, but on these femurs the network already looks at the right place (the deletion test: removing the fracture region drops accuracy from 88% to 58%). What limits it is *how well* it can read the grade there, and that depends on the features and labels, not on where it looks.

---

## 3. What the literature offers that we have not tried (2023–2026)

### 3.1 Better starting features: self-supervised and radiograph foundation encoders

| Encoder | What it is | Evidence | Can we use it? |
|---|---|---|---|
| **DINOv3 ConvNeXt** (Meta, 2025) | ConvNeXt-T/S/B/L distilled from a 7-billion-parameter self-supervised model trained on 1.7 billion images | Chest x-ray, full fine-tuning (Tayebi Arasteh et al., Commun Med 2026; 816k radiographs): **ConvNeXt-B with DINOv3 beats ImageNet in all six adult cohorts at 512 × 512** (p ≤ .013), by 0.1–1.0 AUROC points. Gains shrink above 512 px and under heavy label noise | **Yes, a drop-in.** `convnext_tiny.dinov3_lvd1689m` is in timm; checked here: it builds inside our U-Net unchanged. Licence: DINOv3 licence (research use allowed) |
| **RAD-DINO** (Microsoft, 2024) | ViT-B/14 trained with DINOv2 on about 840k chest x-rays, 518 px | Strong on chest findings and line segmentation (Ilse et al. 2025), but trained on chest only, at low resolution, and a ViT needs more data to fine-tune than a CNN | Weights public. Domain mismatch (chest, not hip); ViT at 518 px loses fine fracture lines. Risky |
| **SKELEX** (Kim et al., npj Digit Med 2026) | ViT-L/16 MAE-pretrained on 1.3 million musculoskeletal radiographs, including about 180k hip and pelvis images | FracAtlas fracture detection AUROC .928 against .915 for ResNet-101; hip fracture AUROC 1.000 against .919; +2.4% over ResNet-101 averaged over 12 tasks. On wrist fractures ResNet-101 was better | **No:** weights are not released (data "upon reasonable request") |
| **XR-0** (2025) | ViT-B/14, DINOv2 on 1.15 million multi-anatomy x-rays | Frozen-backbone results only; DINOv2 itself was better on MURA (bones) | No public weights |
| Radio-DINO (2025) | DINO on RadImageNet (CT, MRI, ultrasound) | No radiograph results | Wrong modality |

**What this means.** A radiograph-specific encoder would be the strongest change, but the one built for bones (SKELEX) is not available. The DINOv3 ConvNeXt is available, fits our pipeline without any change, and is the only one with a full fine-tuning result against an ImageNet ConvNeXt on x-rays (small but consistent gains). Expected gain on our task: small, roughly 0 to +.01 macro-F1.

### 3.2 Learning from other networks: distillation and mutual learning

- **Knowledge distillation** (Hinton et al. 2015): a "student" learns from the soft probabilities of a "teacher" as well as from the labels. The soft probabilities carry how similar the classes look ("this Garden I-II looks 30% like III-IV"). That is the kind of information the hard labels lack on our ambiguous femurs.
- **Born-again networks** (Furlanello et al., ICML 2018): a student of the same architecture can beat its teacher.
- **Deep mutual learning** (Zhang et al., CVPR 2018): two networks are trained *at the same time*, and each also learns from the other's predictions. Each one ends up better than when trained alone, typically by 1–2 points on small datasets, and it needs no pre-trained teacher.
- **Ensemble distillation in recent work:** a single student distilled from 5 teachers about matched the 5-teacher ensemble (respiratory sound, Toikkanen and Kim 2025). In segmentation, corrected soft labels from a teacher team added +2.2 to +3.9 Dice points over a hard-label U-Net (MICCAI 2024, PLC-KD).

**Our own data say this is where the room is** (`Analysis/16` section 3, and a new check here):

| Probabilities averaged (out of fold) | Macro-F1 | Difference against ConvNeXt U-Net |
|---|---|---|
| ConvNeXt U-Net alone | .825 | |
| Two ConvNeXt U-Net trainings | .824 | none: the same architecture makes the same mistakes |
| **ConvNeXt U-Net + SegFormer (MiT-B2)** | **.840** | **+.015** (p = .12) |
| ConvNeXt U-Net + SegFormer + ResNet-34 U-Net | .837 | +.011 |
| ConvNeXt U-Net + SegFormer + DenseNet-121 | .830 | +.004 |
| 20 networks | .842 | +.016 (p = .089) |

The pair rows were checked after the fact, so they show where the room is; they are not a result. The finding is clear, though: a CNN and a transformer make *different* mistakes, so their average is better than either. Two copies of the same network give nothing. Almost all of the 20-network gain is already in the ConvNeXt U-Net + SegFormer pair.

**A trap to avoid.** Distilling from our saved out-of-fold predictions would leak labels. The teacher that scored a training femur was itself trained on the student's held-out fold. Mutual learning inside one run avoids this, because both peers only ever see the training folds.

### 3.3 Other ideas checked

| Idea | Why not first |
|---|---|
| Self-supervised pretraining on our own x-rays | We have about 1,800 radiographs (HUSJA-UA plus FracAtlas); the radiology scaling study (Ilse et al. 2025) needed at least 30,000 in-domain images to beat open foundation weights |
| SAM or MedSAM mask refinement | Changes the mask, not the class: it can raise Dice but cannot move macro-F1, which is Rule A's main part |
| Larger encoder, higher resolution | Screened, no gain (`Analysis/11` section 7) |
| Opposite-hip comparison | Tested in RefFrac's partner run: level |
| Attention, edge, geometry, zoom modules | Tested six times: level (section 2) |
| Recent hip-fracture papers (Garden with EfficientNetV2 + attention + YOLOv10, Front Med 2026; YOLOv5 + crop classifiers, Sci Rep 2025; YOLOv8, J Southeast Asian Orthop 2026) | Each uses its own data, with no comparison against a strong baseline on the same split, and several have leakage risks. They report that Garden I-II and non-displaced fractures are the hardest. That matches us, but they bring no new mechanism |

---

## 4. The options, ranked by the chance of passing Rule A

Rule A (`Analysis/16` section 9.1): out-of-fold macro-F1 at least .845 and significantly better than both ConvNeXt U-Net runs (and all baselines after Holm); Dice at least .767; test set not significantly lower.

| Rank | Option | Expected out-of-fold macro-F1 | Chance of passing | Kaggle time |
|---|---|---|---|---|
| 1 | **Peer-Distilled Fracture Network:** DINOv3 ConvNeXt U-Net trained together with a SegFormer peer; the ConvNeXt U-Net alone is used | .830–.845 | **about 1 in 6** | about 4.5 h |
| 2 | DINOv3 encoder alone (the ConvNeXt U-Net with new weights; nothing else changed) | .820–.835 | about 1 in 12 | about 2.5 h |
| 3 | Offline distillation from saved teachers (needs nested training to avoid leakage) | .830–.842 | about 1 in 10 | over 10 h |
| 4 | RAD-DINO ViT U-Net | .800–.830 | about 1 in 20 | about 5 h |
| 5 | Self-supervised pretraining on our own x-rays | .815–.830 | about 1 in 20 | about 6 h |

Option 2 is the "DINOv3 removed" control of option 1, so it is run anyway if option 1 passes (as an ablation).

---

## 5. The recommended design: Peer-Distilled Fracture Network

**Idea in one line:** keep the ConvNeXt U-Net exactly as it is, give it better starting weights, and let it learn during training from a different kind of network that makes different mistakes. At test time, only the ConvNeXt U-Net is used.

```
                      training only                              training and test
  femur crop ──► SegFormer peer (MiT-B2 encoder,      femur crop ──► ConvNeXt U-Net (DINOv3 weights)
                 its own mask head and a                             mask head + class head
                 6-class head)                                        (the baseline, unchanged)
                     │   class probabilities, mask                    │
                     └──────────── ◄── mutual distillation ──► ───────┘
                       each learns from the labels AND from the other's softened predictions
```

### Module 1: DINOv3 starting weights for the ConvNeXt encoder

- **What it is:** the same ConvNeXt-Tiny encoder, with weights from Meta's DINOv3 instead of ImageNet-22k labels. DINOv3 learnt from 1.7 billion images without labels, by matching views of the same image. It is known for dense features that keep fine local structure.
- **Why it is there:** our weak spots are fine-structure judgements (is the neck fracture displaced, is the lesser trochanter a separate fragment). Label-trained ImageNet features are tuned to recognise objects; self-supervised features keep more local detail. On chest x-rays this change alone gave small but consistent gains with a ConvNeXt at 512 px.
- **Cost:** none. Same size, same speed.

### Module 2: a SegFormer peer that is trained at the same time

- **What it is:** a second network of a different kind: a transformer encoder (MiT-B2) with SegFormer's light decoder, our second-best baseline on both macro-F1 (.817) and Dice (.766) (`S09_segformer_b2`). It gets the same input and the same two outputs as the ConvNeXt U-Net (a fracture mask and a 6-class head).
- **Why it is there:** a teacher only helps if it knows something the student does not. Our data show that a ConvNeXt U-Net and a SegFormer make different mistakes (their average is .840), while two ConvNeXt U-Nets make the same ones (.824). The transformer looks at the whole femur at once through self-attention. The CNN builds up from local patterns. They disagree in useful places.
- **Cost:** training time only. It is dropped at test time.

### Module 3: two-way distillation of the class and the mask (mutual learning)

- **What it is:** each network's loss gets one extra term. It measures how far the network's class probabilities and mask probabilities are from the **other** network's, softened with a temperature (KL divergence, temperature 2, weight 1; it is switched on gradually over the first 10 epochs, so that neither network copies an untrained peer). The labels are still used in full.
- **Why it is there:** it passes on "dark knowledge". When the label says Garden III-IV but the femur looks 40% like I-II, the peer's soft prediction tells the network that this femur is ambiguous. It is then not forced to memorise a hard answer that may be wrong, which is what drove over-fitting on our 36 "no run is right" femurs. Because both networks learn only from the training folds, there is no leakage into the held-out fold.
- **Why two-way:** in mutual learning each network improves the other during training. A fixed teacher would first have to be trained separately (twice the time), and would be no better than the SegFormer baseline we already have.

### Module 4: the test-time rule is unchanged

- **What it is:** at test time only the ConvNeXt U-Net runs, with the same decision rule as the baseline: the out-of-fold Youden threshold, then the top class.
- **Why it is there:** the claim is then "one network of the same size and speed as the baseline, trained better". That is a fair comparison with every baseline. The peer alone and the pair average are reported as secondary results, never used for the verdict.

### What is deliberately NOT added

No new attention, no gate, no crop, no extra heads. Six tied methods showed that each extra module also adds a new way to fail. Every setting not named above is the baseline's (60 epochs, batch 16, 768 × 512, AdamW, the same augmentation, final weights).

### What would make the paper novel

The paper would show three things:
1. On HUSJA-UA, the remaining errors are mostly ambiguous grades that cross-architecture peers disagree on (the weak-spot analysis of 28 runs).
2. Mutual distillation between a CNN U-Net and a transformer, both of which segment and classify, transfers that disagreement into one network.
3. Self-supervised DINOv3 features help on hip radiographs.

The first point is new on this dataset. The design of a two-task, two-architecture mutual distillation for fracture grading is, to our knowledge, not published for hip radiographs. That claim needs a final literature check before writing.

---

## 6. The honest limit

- **The smallest gain that can reach significance.** Against .825 on 1,043 femurs (701 x-rays), the 20-network average at +.016 gave p = .089, and the ConvNeXt U-Net + SegFormer pair at +.015 gave p = .12. Rule A needs about +.020 to reach p < .05. So the student must **beat its own teacher pair**, which born-again networks sometimes do, but not reliably.
- **The label ceiling.** 36 femurs are wrong in all 28 runs. If every other femur were right, accuracy would be 96.5%. We are at 88.4%, so there is room in principle. But most of the remaining errors are grades that readers also disagree on.
- **What if it fails.** As with every rule so far, we stop and decide together, and nothing is retried with changed settings.

---

## 7. Plan if the person picks option 1

1. Fix Rule A for this method in this document (unchanged from `Analysis/16` section 9.1), and its settings, before any code.
2. Code: a `pdn` network kind in `src/femurseg/` (the two networks, the mutual-distillation loss and the ramp), connected to `scripts/train_net.py`; unit tests (including half precision); a CPU smoke run.
3. One Kaggle run `N5_pdn_full` (5 folds and the test set, about 4.5 h on T4 x2).
4. File it and apply Rule A. If it passes: ablations (DINOv3 only, mutual learning with ImageNet weights), a second seed, FracAtlas, explainability.

## 8. Decision for the person

Which model to build next (card in the thread). The recommendation is option 1.

---

## Sources

- Tayebi Arasteh et al., "Resolution-dependent self-supervised transfer in chest radiograph classification," Commun Med 2026: https://pmc.ncbi.nlm.nih.gov/articles/PMC13558615/
- Ilse et al., "Data Scaling Laws for Radiology Foundation Models," 2025: https://arxiv.org/html/2509.12818
- SKELEX, "A generalizable large-scale foundation model for musculoskeletal radiographs": https://arxiv.org/pdf/2602.03076 ; npj Digit Med 2026: https://www.nature.com/articles/s41746-026-02826-9
- XR-0, "Multi Anatomy X-Ray Foundation Model," 2025: https://arxiv.org/html/2509.12146v2
- Radio-DINO: https://github.com/Snarci/Radio-DINO
- RAD-DINO model card: https://huggingface.co/microsoft/rad-dino ; paper https://arxiv.org/abs/2401.10815
- DINOv3 ConvNeXt weights in timm: https://huggingface.co/timm/convnext_small.dinov3_lvd1689m
- Wang et al., "Progressively Correcting Soft Labels via Teacher Team for Knowledge Distillation in Medical Image Segmentation," MICCAI 2024: https://papers.miccai.org/miccai-2024/paper/2751_paper.pdf
- Toikkanen and Kim, "Architecture-Agnostic Knowledge Distillation from Ensembles," Interspeech 2025: https://arxiv.org/abs/2505.22027
- Zhang et al., "Deep Mutual Learning," CVPR 2018; Furlanello et al., "Born-Again Neural Networks," ICML 2018; Hinton et al., "Distilling the Knowledge in a Neural Network," 2015
- Han et al., Garden classification with EfficientNetV2 and attention, Front Med 2026: https://pmc.ncbi.nlm.nih.gov/articles/PMC13099755/
- Uvet et al., hip fracture detection against 35 clinicians, Sci Rep 2025: https://www.nature.com/articles/s41598-025-98852-w
- Kittipichai, YOLOv8 hip fracture classification, J Southeast Asian Orthop 2026: https://www.jseaortho.org/index.php/jsao/article/download/263/220
- Our evidence: `results/analysis/weak_spots/report.txt`, `Analysis/16` sections 3 and 10, `Analysis/11` section 7

---

## 9. The person's choice and the rule fixed before any code (2026-12-05)

The person chose to build and test **all three options**, each as its own Kaggle run in a separate notebook, in parallel (2026-12-05 10:36 UTC). Fixed now, before any code or result:

| Run | Model | Option |
|---|---|---|
| `N5_dinov3_unet` | **DINOv3 ConvNeXt U-Net**: the ConvNeXt U-Net unchanged, with DINOv3 weights | 2 |
| `N5_raddino_unet` | **RAD-DINO U-Net**: the RAD-DINO chest-radiograph foundation encoder in a U-Net-style decoder | 4 |
| `N5_pdn_full` | **Peer-Distilled Fracture Network**: the DINOv3 ConvNeXt U-Net trained with a SegFormer peer | 1 |

### 9.1 Rule A for three models at once (decides pass or fail for each)

Testing three models gives three chances to pass by luck. The comparison with the ConvNeXt U-Net is therefore corrected across the three (Holm). Each model passes only if all of the following hold:

1. **Out-of-fold macro-F1 at least .845.**
2. **Better than both ConvNeXt U-Net runs** (`S10_m0_convnext_unet`, `A1_m0_deletion`). For each model, take the larger of its two paired p-values (randomisation test by x-ray, `scripts/run_stats.py`). Holm-correct these three p-values across the three models. The model passes this part if its corrected p-value is < .05.
3. **Better than every one of the 10 baselines** after Holm across that model's 11 comparisons (`--family-holm`, as for the earlier methods).
4. **Out-of-fold Dice (missed = 0) at least .767.**
5. **Test set, 5-model ensemble:** 6-class accuracy and macro-F1 not significantly lower than the ConvNeXt U-Net's (p ≥ .05 for "lower").

**If more than one model passes,** the one with the highest out-of-fold macro-F1 is the proposed method, and the others are reported as alternatives. If the Peer-Distilled Fracture Network passes, the DINOv3 ConvNeXt U-Net run is also its "without the peer" ablation.

**If none passes:** we stop and decide together. Nothing is retried with changed settings under this rule.

### 9.2 Secondary (reported, never part of the pass or fail)

- The Peer-Distilled Fracture Network: the SegFormer peer alone and the average of the pair (each with its own out-of-fold threshold; its mask rows use the main network's mask).
- The deletion test (explainability) for all three; AUC, Garden I-II recall, IoU, HD95; the comparison with YOLOv8s-seg (the article's model).
- FracAtlas zero-shot, later, for any model that passes.

### 9.3 Fixed settings (no tuning)

All three follow the ConvNeXt U-Net protocol (`scripts/train_net.py`): input 768 × 512, 60 epochs, batch 16 (micro-batches as the GPU allows), AdamW (learning rate 2 × 10⁻⁴, weight decay 0.05), cosine schedule with 2 warm-up epochs, the same augmentation, mixed precision, final weights, threshold = out-of-fold Youden, test ensemble of the 5 fold models, and the deletion test.

| Model | Settings that differ from the ConvNeXt U-Net |
|---|---|
| DINOv3 ConvNeXt U-Net | Encoder weights `convnext_tiny.dinov3_lvd1689m` (timm) instead of `convnext_tiny.fb_in22k_ft_in1k`. Nothing else |
| RAD-DINO U-Net | Encoder: `microsoft/rad-dino` (ViT-B/14, 86.6 M parameters, MIT licence), input resized inside the network to 756 × 504 (the nearest multiple of 14), RAD-DINO's own normalisation (mean .5307, standard deviation .2583), stochastic depth 0.1. Decoder: features of blocks 3, 6, 9 and 12, made into a 4-level pyramid (×4, ×2, ×1, ×½ of the 54 × 36 token grid), fused top-down with U-Net blocks (256, 128, 64, 32 channels), plus a small full-resolution image stem for fine edges, and a one-channel mask head. Class head: the CLS token and the mean of the patch tokens of block 12, LayerNorm, dropout 0.2, linear to 6 classes. The encoder learns at a quarter of the learning rate (5 × 10⁻⁵), a standard choice for fine-tuning a pretrained ViT |
| Peer-Distilled Fracture Network | Main network: the DINOv3 ConvNeXt U-Net above. Peer: SegFormer (MiT-B2 encoder, ImageNet weights, as in `S09_segformer_b2`) with a one-channel mask head and a 6-class head (average pooling, dropout 0.2, linear). Each network's loss: cross-entropy plus BCE and Dice, as in the ConvNeXt U-Net. Mutual distillation: KL divergence between the two networks' class probabilities and binary KL between their mask probabilities, both at temperature 2, scaled by T², weight 1, each network learning from the other's detached prediction; the weight rises linearly from 0 to 1 over the first 10 epochs. Test time: the main network alone |

**Kaggle:** each run uses one session with T4 x2. Three sessions ran at once on this account before (2026-11-26), so all three can go in parallel; together they need about 12 to 13 GPU-hours of the weekly quota.

### 9.4 Code (Step 42, 2026-12-05)

- **DINOv3 ConvNeXt U-Net:** no new code. `--net m0:convnext_tiny.dinov3_lvd1689m` builds the same layers as the ConvNeXt U-Net, only with other weights (checked by a test).
- **RAD-DINO U-Net:** `src/femurseg/vitunet.py`, `--net vit:rad-dino`. Without downloaded weights it builds the full ViT-B/14 from RAD-DINO's config, so saved weights load offline for the FracAtlas test. The quarter learning rate of the encoder is set in `nets.param_groups`.
- **Peer-Distilled Fracture Network:** `src/femurseg/pdnet.py`, `--net pdn:convnext_tiny.dinov3_lvd1689m:mit_b2 --tf-epochs 10` (the 10-epoch ramp of the distillation weight). The peer and the pair are written as their own rows (`member_peer`, `member_pair`).
- **Checks:** 10 unit tests (`tests/test_three_nets.py`), including half precision for the two new networks and the distillation terms (zero for identical predictions; no gradient to the teacher side). A CPU smoke run (`tests/smoke_train_three_nets.py`) does the pre-flight, then 2 folds of training and prediction, with the deletion test, for each of the three runs exactly as named in `kaggle/runs.json`. All 139 unit tests pass.

## 10. Verdict against Rule A: none of the three models passes (2026-12-06)

Runs (all at code `e6b29b9`, 5 folds and the test set, T4 x2, exit code 0): `N5_dinov3_unet` (register line 53, 143 min), `N5_raddino_unet` (line 54, 415 min), `N5_pdn_full` (line 55, 321 min). Statistics: `results/analysis/N5_dinov3_unet_vs_baselines/`, `N5_raddino_unet_vs_baselines/`, `N5_pdn_full_vs_baselines/` (`scripts/run_stats.py`, paired tests by x-ray, Holm across each model's 11 comparisons).

| Part of Rule A (section 9.1) | Required | DINOv3 ConvNeXt U-Net | RAD-DINO U-Net | Peer-Distilled Fracture Network |
|---|---|---|---|---|
| 1. Out-of-fold macro-F1 | at least .845 | **.760** | **.784** | **.755** |
| 2. Better than both ConvNeXt U-Net runs (.825, .825), Holm across the three models | p < .05 for "better" | No: **significantly lower**, −.066 (p = .0004 and .0002) | No: **significantly lower**, −.041 (p = .012 and .020) | No: **significantly lower**, −.070 (p = .0006 and .0002) |
| 3. Better than all 10 baselines after Holm | all | No (lower than SegFormer, p = .006) | No | No (lower than SegFormer, p = .003) |
| 4. Out-of-fold Dice (missed = 0) | at least .767 | **.751** | **.758** | **.761** |
| 5. Test ensemble not significantly lower | p ≥ .05 | holds (85.2%, .762 against 86.7%, .779) | holds (82.4%, .756) | holds (86.7%, .802) |
| **Result** | | **Fails** | **Fails** | **Fails** |

Because every difference against the ConvNeXt U-Net is negative, the Holm step across the three models (part 2) cannot change the result: no model has a p-value for "better" anywhere near .05. As fixed in section 9.1, we stop and decide together; nothing is retried with changed settings under this rule.

**What went wrong, model by model (out of fold, 1,043 femurs):**

| | Correct | Missed | False alarms | Wrong location | Wrong grade | Evans I-II vs III-V | Garden I-II vs III-IV |
|---|---|---|---|---|---|---|---|
| ConvNeXt U-Net | 922 | 19 | 3 | 34 | 65 | 42 | 23 |
| DINOv3 ConvNeXt U-Net | 877 | 36 | 9 | 43 | 78 | 51 | 27 |
| RAD-DINO U-Net | 899 | 20 | 6 | 46 | 72 | 45 | 27 |
| Peer-Distilled Fracture Network | 882 | 24 | 17 | 51 | 69 | 43 | 26 |
| its SegFormer peer alone (secondary) | 906 | 18 | 6 | 44 | 69 | 41 | 28 |
| SegFormer baseline, trained alone | 917 | 16 | 11 | 34 | 65 | 42 | 23 |

1. **DINOv3 starting weights made the ConvNeXt U-Net worse, not better.** With every other setting the same, the network learnt much more slowly: on fold 0 its class loss on the training femurs was .39 at epoch 31 against .006 for the ImageNet-started ConvNeXt U-Net, and its mask Dice loss .21 against .07. After 60 epochs it had still not fitted the training set as well, and it lost on every kind of error. The ImageNet weights we use (`fb_in22k_ft_in1k`) were trained with labels and then fine-tuned for classification; DINOv3's were trained without labels for general features. Our fixed recipe (60 epochs, one learning rate for all layers) suits the first and not the second. The chest x-ray result (section 3.1) used far more images (up to 216,000 per dataset), where slower fitting matters less.
2. **The chest-radiograph foundation encoder (RAD-DINO) was the best of the three but still clearly below the baseline.** It detected fractures as well as the ConvNeXt U-Net (AUC .993, 20 missed), but placed and graded them worse (46 location and 72 grade errors). The likely causes, as feared in section 3.1, are the chest-only pretraining and the 14 × 14 patches, which blur the thin lines that separate the grades. It was also the slowest run (415 min).
3. **The Peer-Distilled Fracture Network inherited the DINOv3 problem.** Its main network started from the same DINOv3 weights and learnt slowly, so it was the weaker partner. Distillation then pulled the SegFormer down as well: the peer reached .794 against .817 when the same SegFormer is trained alone, and the pair .788. Mutual learning helps when both partners are good; here the weak one held back the strong one.
4. **The test set does not change this.** All three are level with the ConvNeXt U-Net on 210 femurs (the peer alone reached 88.1% and .820 there, but test differences of this size are not significant, section 6 of `Analysis/16`).
5. **Explainability still holds for all three:** removing the predicted fracture region drops accuracy to 41.2%, 59.6% and 39.0%, while a same-size control region leaves 83.0%, 85.4% and 83.5%.

**What this means.** Nine method families have now been compared with the ConvNeXt U-Net on these labels. None beat it, and these three are the first to be significantly worse. Changing the starting features, the network type or the training signal did not help. Section 6 already showed why the room is small: even averaging 20 trained networks gains only +.016 (p = .089). The next direction is the person's decision.
