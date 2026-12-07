# 19. One more in-domain model: bring in new information (Fracture-Pretrained ConvNeXt U-Net) (2026-12-06)

*Step 46. The person chose "One more in-domain model" after ten approaches tied the ConvNeXt U-Net (`Analysis/18` section 9). This file holds the search, the design, the rule fixed before any code, and the honest odds. Section 9 will hold the verdict.*

## 0. Short answer

- Every one of the ten earlier approaches changed **how** the network learns from the same 1,043 training femurs: architecture, heads, references, zoom, encoders, distillation, loss weights. None beat the ConvNeXt U-Net. `Analysis/18` showed why: 79 of its 121 errors are made by almost every network, with high confidence, and its class head memorises the training grades by epoch ~20. More ways of reading the same pictures cannot add what the pictures and labels do not hold.
- So this attempt adds **new information**: 20,327 wrist x-rays from another hospital in which radiologists boxed every fracture (GRAZPEDWRI-DX, CC BY 4.0). The ConvNeXt U-Net first learns there what a fracture line looks like and where it is; then it is trained on our hips exactly as before.
- **Name:** Fracture-Pretrained ConvNeXt U-Net. **Run:** `N7_fracture_pretrained` (one Kaggle run, about 4 hours, the dataset is downloaded inside the run).
- **Rule A** (section 6) is the same as for the last two methods and is fixed here before any code.
- **Honest odds:** about 1 in 10 that it passes Rule A. It is the only kind of change not yet tried, and it aims at the missed fractures and the location errors (53 of the 121 errors), but most remaining errors are grade errors (65), which the wrist data does not teach directly.
- **Verdict (2026-12-07, section 9): fails Rule A.** Out-of-fold macro-F1 .810 (ConvNeXt U-Net .825, p = .27); the wrist stage learnt fractures (held-out AUC .991), but the missed and location errors it aimed at did not fall.

## 1. Why new information, and not another change to the network

| What earlier steps changed | Steps | Result against the ConvNeXt U-Net (out-of-fold macro-F1 .825) |
|---|---|---|
| Heads that decide from the predicted region, geometry, hierarchy | Paper A, Analysis/06-10 | tie |
| Healthy reference femurs, the other hip of the same x-ray | Paper B, Analysis/07-10 | tie |
| Full-resolution zoom on the fracture | Analysis/11 | tie (.829) |
| Boundary heads, consensus targets, mean teacher | Analysis/13 | tie |
| Multi-task YOLO | Analysis/15 | lower (.724) |
| Weak-spot members, intensity augmentation | Analysis/16 | tie (.817) |
| Foundation encoders (DINOv3, RAD-DINO), peer distillation | Analysis/17 | lower (.760, .784, .755) |
| Self-distillation, outline-conflict weights | Analysis/18 | tie (.809) |

All of these see only our 1,043 training femurs and their labels. The evidence of `Analysis/18` (sections 2-3) says the network already fits those perfectly and still makes the same errors as every other network. The one thing no step has added is labelled fracture evidence from outside the dataset.

## 2. The search for new information (2026-12-06)

| Candidate | What it is | Usable here? |
|---|---|---|
| **GRAZPEDWRI-DX** (Nagy et al., Scientific Data 2022; figshare 10.6084/m9.figshare.14825193) | 20,327 wrist x-rays of 6,091 children, 16-bit PNG; radiologists drew 18,090 fracture boxes on 13,550 images, plus periosteal reaction, metal, pronator sign, soft-tissue and bone-anomaly marks; YOLO and PASCAL VOC labels; 15.2 GB of zips | **Yes.** CC BY 4.0, free without registration, the largest public set of x-rays with drawn fracture locations. Chosen. |
| Bath hip fracture dataset (researchdata.bath.ac.uk/1011) | the data behind a 3,659-x-ray hip fracture study | No: the deposit holds only the figures' data and scripts, no images |
| Roboflow hip fracture projects (kmitl-medai v3; proximal-femur-fracture v26) | 218 and 756 images, boxes, classes not defined | No: too small, unclear labels, licence of the second not shown |
| PENGWIN Task 2 (Zenodo 10913196) | 50,000 synthetic x-rays made from 100 pelvis CTs, pelvic fragment masks | No: pelvic ring fractures on simulated images, 35 GB; licence stated differently on Zenodo (CC BY 4.0) and in the challenge paper (CC BY-NC-SA) |
| Turkish pelvic radiographs (Scientific Reports 2025, s41598-025-98852-w) | 1,657 x-rays, fracture boxes | No: only on request |
| SKELEX (arXiv 2602.03076), XR-0 (arXiv 2509.12146), DINO-Ortho (Skeletal Radiology 2026) | musculoskeletal foundation models trained on 44k to 1.2 million x-rays | No: weights not public (DINO-Ortho: "upon acceptance"); also foundation encoders lowered the score in Step 43 |
| MURA (Stanford) | 40k upper-limb x-rays, normal or abnormal per study | No: research-use agreement, no locations |
| FracAtlas | 4,083 x-rays with fracture masks | No: it is our external test set and must stay unseen |

## 3. What the new data could fix

The ConvNeXt U-Net's 121 out-of-fold errors (`results/analysis/N6_sdo_check/report.txt`; pairs from `results/S10_m0_convnext_unet/per_case_oof.csv`):

| Kind | Errors | Largest pairs | Can wrist fracture boxes help? |
|---|---|---|---|
| Missed fracture | 19 | Evans stable 6, Garden I-II 6, Garden III-IV 5 | **Yes**: subtle, undisplaced fractures are what the wrist set is full of (children's buckle and hairline fractures) |
| Location (neck vs trochanteric vs subtrochanteric) | 34 | Garden III-IV called Evans stable 8, Garden I-II called Evans stable 7, Evans unstable called Garden III-IV 5 | **Partly**: the location class is decided by where the fracture line runs; better line finding should help |
| Grade (Garden I-II vs III-IV; Evans stable vs unstable) | 65 | Evans unstable called stable 25, stable called unstable 17, Garden I-II called III-IV 13, III-IV called I-II 10 | **Weakly**: the grade depends on displacement and on broken-off fragments, which fracture boxes do not describe |
| False alarm | 3 | | no change expected |

So the method aims at about 53 errors (missed plus location) and touches the grade errors only through better fracture finding. Garden I-II (F1 .62, the largest macro-F1 lever in `Analysis/18` section 3.1) loses 6 femurs as missed and 7 to a location error: those 13 are in range; its 13 grade errors are not.

## 4. The design: Fracture-Pretrained ConvNeXt U-Net

### The network in plain words (unchanged)

The ConvNeXt U-Net looks at the hip x-ray (768 x 512 pixels). Its **encoder** turns the picture into features; its **decoder** turns them back into a mask that marks the fractured area; its **class head** pools the encoder's features and gives the six classes (healthy, Garden I-II, Garden III-IV, Evans stable, Evans unstable, subtrochanteric). It is trained for 60 epochs on each fold with the same recipe as before. Nothing of this changes.

### Module 1: fracture pretraining on wrist x-rays (new)

**What it does, in plain words.** Before the network sees any hip, it practises on about 19,300 wrist x-rays (5% of the children are kept aside to check it). For every wrist x-ray it must do two things with the very same parts it will later use on hips:

1. **Mask:** colour in every box a radiologist drew around a fracture. This trains the encoder and the decoder to find a fracture line and its extent, even a faint one.
2. **Six findings:** say yes or no to fracture, periosteal reaction, metal, pronator sign, soft-tissue swelling and bone anomaly. This trains the class head's pooling to collect the evidence of a fracture from the whole picture.

Each wrist x-ray is turned into an 8-bit picture (the middle 99% of its grey values), fitted into 640 x 512 pixels without stretching (the same height-to-width shape as our hips), and gets the same flips, small rotations and brightness changes that our hips get. Five passes over the wrist set, about one hour on Kaggle's two GPUs.

**Why it should help.** On ImageNet the network learnt cats, cars and textures. A fracture line is a thin break in a bright cortex or a change in the bone's inner pattern; the wrist set shows it 18,090 times, drawn by radiologists; our whole set holds 680 fractured femurs. Starting the hip training from features that already respond to fracture lines should help most where our network is weakest at finding: the faint, undisplaced fractures it misses, and the fractures whose line it places in the wrong region.

**Why the wrist and not the hip.** No public hip set with drawn fractures exists (section 2). Bone is bone on an x-ray: cortex, trabeculae and a break look alike across joints; what differs is the anatomy around it, which the hip training then learns.

### Module 2: hand-over to the hip training (new, small)

**What it does, in plain words.** Every fold of the hip training starts from the wrist-trained encoder, decoder and class-head pooling, instead of from ImageNet. Only the very last layer of the class head starts fresh, because it answers a different question (six hip classes instead of six wrist findings). After that, the hip training is the ConvNeXt U-Net's recipe, unchanged: same size, epochs, learning rate, augmentations, loss and decision rule. The pretrained file is the same for all five folds and is made once at the start of the run; no hip x-ray takes part in making it, so nothing of a held-out fold leaks into training.

### What is unchanged, deliberately

The network, the hip recipe, the threshold rule and the evaluation are exactly those of the ConvNeXt U-Net, so any difference comes from the starting weights alone. That makes the comparison clean and the result easy to explain, whichever way it goes.

### What would make the paper novel

A cross-anatomy transfer of fracture localisation: radiologist-drawn wrist fracture boxes teach a hip network to find and type proximal femur fractures, with a measured check of which error kinds it fixes. Published hip work uses ImageNet or self-supervised starts; we found no hip fracture study that starts from a supervised fracture-localisation task on another joint.

## 5. The honest limit and the odds

- The ten earlier approaches tied. Their shared errors point to a limit of one front view and its labels, especially for grades (`Analysis/18` sections 3 and 6). New fracture-line knowledge can move missed and location errors, not that limit.
- In-domain pretraining on medical images is reported to help small datasets modestly (for example RadImageNet, Mei et al., Radiology: Artificial Intelligence 2022), not by large steps. The wrist set is in-domain for x-rays and fractures but not for the hip and not for adults.
- To pass, the method must lift macro-F1 from .825 to at least .845 and be significantly better than both ConvNeXt U-Net trainings. A second training of the same network already moves macro-F1 by up to ± .01 and fixes 5 of the 79 systematic errors by chance.
- **Odds: about 1 in 10** for passing Rule A. If it fails, it would be the eleventh approach to tie, and the case for writing up the baseline-strength analysis as the finding becomes very strong.

## 6. The rule fixed before any code (2026-12-06)

### 6.1 Rule A (decides pass or fail)

The run is `N7_fracture_pretrained`, the **Fracture-Pretrained ConvNeXt U-Net**. It passes only if all hold:

1. **Out-of-fold macro-F1 at least .845.**
2. **Better than both ConvNeXt U-Net runs** (`S10_m0_convnext_unet`, `A1_m0_deletion`): the larger of the two paired p-values (randomisation test by x-ray, `scripts/run_stats.py`) is < .05.
3. **Better than every one of the 10 baselines** after Holm across its 11 comparisons (`--family-holm`).
4. **Out-of-fold Dice (missed = 0) at least .767.**
5. **Test set, 5-model ensemble:** 6-class accuracy and macro-F1 not significantly lower than the ConvNeXt U-Net's (p ≥ .05 for "lower").

**If it fails:** we stop and decide together. Nothing is retried with changed settings under this rule.

### 6.2 Secondary (reported, never part of the pass or fail)

- Did the wrist stage learn fractures? AUC of the fracture finding and Dice of the box mask on the held-out 5% of the children (`pretrain/pretrain_meta.json`).
- Did it fix what it aims at? Errors by kind (missed, location, grade), the 79 systematic errors fixed and new errors made, errors with probability > .9 (as in `scripts/sdo_check.py`).
- Deletion test (the class head's dependence on the fracture region), as for the ConvNeXt U-Net.

### 6.3 Fixed settings (no tuning)

| Setting | Value |
|---|---|
| Wrist source | GRAZPEDWRI-DX, all files of the figshare record except the Supervisely and notebook archives, downloaded inside the Kaggle run |
| Wrist images | 8-bit from the 0.5-99.5 percentile window; fitted into 640 x 512 without stretching; labels from YOLO (PASCAL VOC if absent) |
| Wrist targets | mask = filled fracture boxes; six findings: fracture, periosteal reaction, metal, pronator sign, soft tissue, bone anomaly |
| Held out | 5% of the children (by patient id from dataset.csv, fixed hash) |
| Wrist training | ConvNeXt-Tiny U-Net from ImageNet-22k weights, 5 epochs, batch 16, AdamW lr 2e-4, weight decay .05, half-epoch warm-up then cosine, mixed precision, both GPUs; loss = mask BCE + mask Dice + findings BCE; seed 2026 |
| Hand-over | all weights except the class head's last linear layer |
| Hip training | the ConvNeXt U-Net recipe unchanged: 768 x 512, 60 epochs, batch 16, lr 2e-4, 5 folds two at a time, test set, deletion test |

## 7. Code (Step 46, 2026-12-06)

- `src/femurseg/fracpretrain.py`: the wrist stage (download with resume, preparation, dataset, loss, training, held-out check) and `init_from` (the hand-over, which refuses weights that do not fit the network).
- `scripts/pretrain_fracture.py`: the wrist stage as a command.
- `scripts/train_net.py`: `--fracture-pretrain grazpedwri` runs the wrist stage first (its log and record in `results/<run>/pretrain/`), then every fold and the pre-flight start from its weights (`--init-weights`); the fold meta records the file's md5.
- `kaggle/runs.json`: `N7_fracture_pretrained`.
- Tests: `tests/test_fracpretrain.py`, 9 tests (fake wrist set in the dataset's layout, YOLO and VOC labels, letterbox and boxes, patient split, the hand-over, wrong weights refused) and `tests/smoke_train_fracpretrain.py` (the run's own arguments from `kaggle/runs.json` on synthetic hips and a fake wrist set, CPU: wrist stage, pre-flight, two folds, test set, deletion test). All pass; the whole suite is 161 tests, all passing.
- Found and fixed while testing: data-loader workers forked after the image preparation hung on OpenCV's threads, so the wrist stage starts its workers fresh (spawn).
- If the figshare download fails on Kaggle, the run stops before any hip training with "fracture pretraining failed" and the log in `results/<run>/pretrain/pretrain_log.txt`; the fallback is to add the dataset's zips as a Kaggle dataset and pass `--pretrain-source <its folder>`.

## Sources

- Nagy E, Janisch M, Hržić F, Sorantin E, Tschauner S. A pediatric wrist trauma X-ray dataset (GRAZPEDWRI-DX) for machine learning. Scientific Data 9, 222 (2022). https://pmc.ncbi.nlm.nih.gov/articles/PMC9122976 ; data: https://figshare.com/articles/dataset/GRAZPEDWRI-DX/14825193 (CC BY 4.0)
- Bath hip fracture dataset: https://researchdata.bath.ac.uk/1011/
- PENGWIN Task 2: https://zenodo.org/records/10913196 ; mirror card https://huggingface.co/datasets/MedOtter/PENGWIN_Task2
- Hip fracture detection on Turkish pelvic radiographs, Scientific Reports 2025: https://www.nature.com/articles/s41598-025-98852-w
- SKELEX: https://www.arxiv.org/abs/2602.03076 ; XR-0: https://arxiv.org/html/2509.12146v2 ; DINO-Ortho: https://link.springer.com/article/10.1007/s00256-026-05442-6
- Roboflow projects: https://universe.roboflow.com/kmitl-medai/hip-fracture-detection/dataset/3 ; https://universe.roboflow.com/thesisyolo-v8/proximal-femur-fracture/dataset/26
- Mei X et al. RadImageNet: an open radiologic deep learning research dataset for effective transfer learning. Radiology: Artificial Intelligence 2022.

## 9. Verdict against Rule A: the Fracture-Pretrained ConvNeXt U-Net fails (2026-12-07)

*Step 47. Run `N7_fracture_pretrained` (register line 59, code f1e9fa2, 195 min on Kaggle T4 x2, all 5 folds and the test set, exit code 0). Statistics: `results/analysis/N7_fracture_pretrained_vs_baselines/`; module check: `scripts/fpt_check.py` -> `results/analysis/N7_fpt_check/report.txt`.*

### 9.1 Rule A (section 6.1)

| Condition | Needed | Result | Holds? |
|---|---|---|---|
| 1. Out-of-fold macro-F1 | at least .845 | **.810** (95% interval .776–.841) | **No** |
| 2. Better than both ConvNeXt U-Net runs | larger p < .05 | −.015 (p = .27) and −.015 (p = .32): lower, not significant | **No** |
| 3. Better than all 10 baselines after Holm | 10 of 10 | 4 of 10 (the three YOLO baselines and EfficientNet-B4); level with the other six | **No** |
| 4. Out-of-fold Dice (missed = 0) | at least .767 | .768; but significantly lower than both ConvNeXt U-Net runs (−.008, p < .001; −.010, p = .003) | yes, barely |
| 5. Test ensemble not significantly lower | p ≥ .05 | accuracy 84.8% against 86.7% (p = .39); macro-F1 .748 against .779 (p = .31) | yes |

**Fails.** As fixed before the run, nothing is retried under this rule; we stop and decide together.

### 9.2 Did the wrist stage learn fractures? Yes

All 20,327 wrist x-rays were downloaded and prepared inside the run (four image archives, 16.2 GB; 340 s). The label counts match the dataset paper exactly (13,550 images with a fracture, 18,090 fracture boxes). After 5 epochs (50 min), the held-out wrist x-rays gave a fracture AUC of .991 and a box Dice of .831. One deviation from section 6.3: the patient column of dataset.csv was not found, so the 5% held out were chosen by image, not by child; a child's other x-rays may sit in training, which can make this check optimistic. It does not touch the hip results.

### 9.3 Did it fix what it aimed at? No

| | ConvNeXt U-Net | ConvNeXt U-Net, 2nd training | Fracture-Pretrained |
|---|---|---|---|
| Errors (of 1,043) | 121 | 122 | 135 |
| Missed fractures (aimed at) | 19 | 20 | **25** |
| Location errors (aimed at) | 34 | 38 | **34** |
| Grade errors | 65 | 60 | 70 |
| Systematic errors fixed (of 79) | – | 5 | 8 |
| New errors on femurs the ConvNeXt U-Net got right | – | 29 | 41 |
| Errors with probability > .9 | 94 | 92 | 102 |
| Hip class loss on the training femurs, epoch 60 | .0016 | .0022 | .0001 |

The wrist knowledge did not carry over to the errors it was aimed at: more fractures were missed, not fewer (Garden III-IV misses rose from 5 to 9), and the location errors stayed at 34. The hip class head memorised the training grades even more completely (class loss .0001), and the errors stayed confident.

### 9.4 What this adds to the evidence

- This is the eleventh approach, and the first that brought in new labelled data. Like the ten before it, it ties the ConvNeXt U-Net on classification and is slightly lower on Dice.
- Starting features were changed three ways now: general self-supervised features (DINOv3), chest x-ray features (RAD-DINO) and supervised fracture features from 20,000 wrist x-rays. None helped; the ImageNet-22k start of the ConvNeXt U-Net remains the best.
- Together with section 3 of `Analysis/18` (79 errors shared by almost every network, all made with high confidence), this makes it very likely that the remaining errors are set by what one front-view radiograph and its labels can show, not by the network or its starting knowledge.
