# Glossary: folder names and the names used in the documents

The documents call every model, run and analysis by its full name. The folders and the code still use short folder names, because scripts, the Kaggle run list (`kaggle/runs.json`) and the register depend on them. This page links the two.

## Models and runs (`results/<folder>/`)

| Folder | Name in the documents | What it is |
|---|---|---|
| `S00_env_check`, `S00_env_check_r2` | environment check | Kaggle data and library check, no training |
| `S00_net_check` | network check | Memory and time check of every network on a T4 GPU, no training |
| `S01_yolov8s_seg_1024` | **YOLOv8s-seg** | The published method (base article), reproduced at 1024 px |
| `S02_yolov8s_seg_640` | YOLOv8s-seg at 640 px | The same model at the article's best-Dice size |
| `S03_yolo11s_seg_1024` | YOLO11s-seg | The newer YOLO version |
| `S04_densenet121` | DenseNet-121 | Image classifier, the article's best classifier |
| `S05_efficientnet_b4` | EfficientNet-B4 | Image classifier |
| `S06_convnext_tiny` | ConvNeXt-T classifier | Image classifier with our backbone; first step of the SLG-Net ablation chain |
| `S07_unet_r34` | ResNet-34 U-Net | Standard segmenter with a classification head |
| `S08_deeplabv3p_r34` | ResNet-34 DeepLabV3+ | Standard segmenter with a classification head |
| `S09_segformer_b2` | SegFormer-B2 | Standard segmenter with a classification head |
| `S10_m0_convnext_unet` | **ConvNeXt U-Net** | Our core model: ConvNeXt-T encoder, U-Net decoder (fracture mask) and a 6-class head. SLG-Net and RefFrac both extend it |
| `A1_m0_deletion` | second ConvNeXt U-Net run | ConvNeXt U-Net trained again with the same settings, plus the region-deletion test |
| `A2_region` | region-pooling model | ConvNeXt U-Net + region pooling (SLG-Net ablation chain) |
| `A3_geometry` | geometry model | + region geometry |
| `A4_hierarchy` | hierarchy model | + location → grade hierarchy |
| `A5_shared_grade` | shared-trunk model | + one grade trunk shared by the neck and pertrochanteric grades |
| `A6_slgnet` | **SLG-Net** | + logit adjustment: the full Paper A model |
| `A6_dev_*` | SLG-Net fold-0 development runs | Teacher-forcing, detached-mask and pooling-scale questions |
| `R00_reference_bank`, `R00_reference_bank_r2` | reference bank | Healthy reference femurs and the pair index (second version: pelvis-side rule) |
| `R1_aasn` | AASN-style model | The closest published idea (AASN), adapted |
| `R2_random_ref` | random-reference model | One random healthy reference |
| `R3_nearest_ref` | nearest-reference model | The single most similar healthy reference |
| `R4_refrac` | **RefFrac** | The 3 most similar healthy references, local cross-attention, difference fusion: the full Paper B model |
| `R4_dev_*` | RefFrac fold-0 development runs | Whole-reference and margin-loss questions |
| `R5_concat` | concatenation model | RefFrac with concatenation instead of the difference |
| `R6a_no_align` | no-alignment model | RefFrac without alignment |
| `R6b_affine` | affine-alignment model | RefFrac with one global affine alignment |
| `R7_partner` | own-hip model | Trained with the patient's own healthy other hip as the reference |
| `N_segzoom_fold0`, `N_segzoom_fold0_seed2` | segment-and-zoom network (screening) | ConvNeXt U-Net finds the fracture; a second ConvNeXt-T grades it from a full-resolution crop around the predicted mask. Fold 0, seeds 2026 and 2027 |
| `N_res1152_fold0`, `N_res1152_fold0_seed2` | ConvNeXt U-Net at 1152 × 768 (screening) | The ConvNeXt U-Net at 1.5 times the resolution. Fold 0, two seeds |
| `N_convnext_s_fold0`, `N_convnext_s_fold0_seed2` | ConvNeXt U-Net with ConvNeXt-S (screening) | The ConvNeXt U-Net with the larger ConvNeXt-S encoder. Fold 0, two seeds |
| `N1_segzoom` | segment-and-zoom network, 5 folds | The segment-and-zoom network on 5 folds and the test set, with the oracle and deletion tests. Defined 2026-11-28, run only if the person chooses it (`Analysis/11` section 7.5) |
| `N2_bgc_full` | Boundary-Guided Consensus Network, 5 folds | The full method (frequency-aware skip fusion, edge-guided attention, boundary and distance heads, consensus-aware training) on 5 folds and the test set, with the deletion test (`Analysis/13` sections 12–14) |
| `N2_bgc_train` | Boundary-Guided Consensus Network, training changes only | The ConvNeXt U-Net with the consensus-aware targets and the boundary and distance supervision, no architecture changes (`Analysis/13` sections 12–14) |
| `N3_fracyolo` | Fracture-Aware Multi-Task YOLO, 5 folds | YOLOv8s-seg with the fracture presence head, location-then-grade head, neck attention, finer prototypes with a Dice term and intensity augmentation, on 5 folds and the test set (`Analysis/15` section 9) |
| `N3_fracyolo_predict` | Fracture-Aware Multi-Task YOLO, predictions from saved weights | The out-of-fold and test predictions of the 5 fold models that `N3_fracyolo` trained, made without retraining after that run stopped in its final half-precision validation (`Analysis/15` section 9.5) |
| `N3_fracyolo_vs_baselines` | Statistics folder: Fracture-Aware Multi-Task YOLO against both ConvNeXt U-Net runs and the 10 baselines | Paired bootstrap and Holm comparisons used for the verdict in `Analysis/15` section 9.6 |
| `N4_wst_full` | Weak-Spot-Targeted Fracture Network, 5 folds | The ConvNeXt U-Net with mask geometry, a zoom member, grade smoothing within the location, fixed equal averaging of the two members, an evidence-gated score and intensity augmentation, on 5 folds and the test set (`Analysis/16` section 9) |
| `N4_wst_vs_baselines` | Statistics folder: Weak-Spot-Targeted Fracture Network against both ConvNeXt U-Net runs and the 10 baselines | Paired tests and Holm comparisons used for the verdict in `Analysis/16` section 10 |
| `N_fracatlas_wst` | FracAtlas external test of the Weak-Spot-Targeted Fracture Network | The 5 fold models of `N4_wst_full` on the 148 FracAtlas hips, zero-shot (`Analysis/16` section 9.2) |
| `N5_dinov3_unet` | DINOv3 ConvNeXt U-Net, 5 folds | The ConvNeXt U-Net with DINOv3 self-supervised encoder weights, nothing else changed (`Analysis/17` section 9) |
| `N5_raddino_unet` | RAD-DINO U-Net, 5 folds | The RAD-DINO radiograph foundation encoder (ViT-B/14) with a U-Net-style decoder, a fracture mask and a 6-class head (`Analysis/17` section 9) |
| `N5_pdn_full` | Peer-Distilled Fracture Network, 5 folds | The DINOv3 ConvNeXt U-Net trained together with a SegFormer peer by two-way distillation; the ConvNeXt U-Net alone decides (`Analysis/17` sections 5 and 9) |
| `N5_*_vs_baselines` | Statistics folders: each of the three Analysis/17 models against both ConvNeXt U-Net runs and the 10 baselines | Paired tests and Holm comparisons used for the verdict in `Analysis/17` section 10 |
| `N6_sdo_full` | Self-Distilled, Outline-Debiased ConvNeXt U-Net, 5 folds | The ConvNeXt U-Net unchanged, trained with progressive self-distillation of the class head and double class-loss weight for femurs whose grade their outline contradicts (`Analysis/18` sections 5 and 7) |
| `N6_sdo_sd`, `N6_sdo_ow` | Its two one-module ablations | Self-distillation only; outline-conflict weights only (`Analysis/18` section 7.2) |
| `baseline_strength` | Analysis folder: why the ConvNeXt U-Net does well and where it fails | `scripts/baseline_strength_check.py`; basis of `Analysis/18` sections 1-3 |
| `N6_sdo_*_vs_baselines` | Statistics folders: each Self-Distilled, Outline-Debiased run against both ConvNeXt U-Net runs and the 10 baselines | Paired tests and Holm comparisons used for the verdict in `Analysis/18` section 9 |
| `N6_sdo_check` | Analysis folder: what the two training modules did | `scripts/sdo_check.py`; `Analysis/18` section 9.3 |
| `N7_fracture_pretrained` | Fracture-Pretrained ConvNeXt U-Net, 5 folds | The ConvNeXt U-Net unchanged, every fold started from weights first trained on the GRAZPEDWRI-DX wrist fracture x-rays (`Analysis/19`) |
| `N7_fracture_pretrained_vs_baselines` | Statistics folder: the Fracture-Pretrained ConvNeXt U-Net against both ConvNeXt U-Net runs and the 10 baselines | Paired tests and Holm comparisons used for the verdict in `Analysis/19` section 9 |
| `N7_fpt_check` | Analysis folder: what the wrist pretraining did | `scripts/fpt_check.py`; `Analysis/19` section 9.3 |
| `all_runs_table` | Analysis folder: every 5-fold run on the article's metrics and ours | `scripts/all_runs_table.py`; `Analysis/20` sections 3–4 |
| `review_step48_key_pairs`, `review_step48_geometry_model_vs_baselines` | Statistics folders of the full review | The ConvNeXt U-Net and SLG-Net with region geometry against the article's method and the baselines (`Analysis/20` sections 5 and 8) |
| `Analysis/21` | The full SLG-Net story and the article blueprint (Step 49) | Proposed model = SLG-Net with region geometry (run folder `A3_geometry`); the name SLG-Net must change for the article |
| `Analysis/22` | The evaluation rule for the paper and the five runs (Step 50) | Fixed before the runs: 3 seeds of the proposed model, superiority only if Holm p < .05 in at least 2 of 3 seeds |
| `A3_geometry_s3026`, `A3_geometry_s4026` | Run folders: SLG-Net with region geometry (the proposed model), second and third seed | Same code as `A3_geometry`; oracle and deletion tests; FracAtlas in `fracatlas/` |
| `A3G_geometry_no_region` | Run folder: ablation, SLG-Net with region geometry without region pooling | Head reads the global context and the outline measurements only |
| `S09_segformer_b2_s3026` | Run folder: SegFormer-B2, second seed | Same as `S09_segformer_b2`, seed 3026; FracAtlas in `fracatlas/` |
| `N_fracatlas_geometry` | Run folder: FracAtlas test of the filed proposed model (`A3_geometry`) | PC folder `FracAtlas_kaggle_geometry` (crops + its 5 fold weights) uploaded as a Kaggle dataset |
| `Analysis/23` | Results of the five paper runs (Step 51) | Every paper table, judged by the rule of `Analysis/22` |
| `Analysis/24` | Complete briefing and defence guide (Step 52) | Names and titles, checklist to the manuscript, full explanation, 20 defence questions, glossary of terms |
| `Analysis/25` | Detailed explanations, question by question (Step 53) | Dataset, FracAtlas, cross-validation, baselines, metrics, statistics, deletion, modules, ablation, visualisation, training setup, checklist, next plan |
| MaskGeo-Net | The proposed model's article name (chosen 2026-12-09) | Run folders `A3_geometry`, `A3_geometry_s3026`, `A3_geometry_s4026`; working name "SLG-Net with region geometry" |
| `P_full_tables` | Analysis folder: every comparison table of the paper | `scripts/paper_full_tables.py`; every model on every standard metric, per class, error types, ablation with segmentation metrics |
| `figures/explainer` | Explanatory diagrams and charts (drafts of the paper's method figures) | `scripts/draw_explainer_figures.py`; nine PNGs used in `Analysis/25` |
| `Analysis/26` | Follow-up answers and the push round (Step 54) | Image size, epochs, recipes, SegFormer and backbone ties, ablation extensions, figure standards, push round and its pass rule |
| `Analysis/27` | Results of the push round (Step 55) | The three filed candidates judged by the fixed pass rule: none passes; MaskGeo-Net stays unchanged |
| `Analysis/28` | How to push MaskGeo-Net further: research and a final plan (Step 56) | Measured limits, every idea judged with literature and odds, final round and its pass rule |
| `Analysis/29` | Results of the final round and the three-seed comparison (Step 57) | Neither candidate passes; architecture search closed; verdicts with three seeds of every model |
| `Analysis/30` | Why the push ideas failed, what we are missing, and one last plan (Step 58) | Headroom analysis, literature at architecture, training and data level, plan and pass rule |
| `Analysis/31` | The last round built and checked, launch guide, datasets, augmentation and citing articles (Step 59) | Code modules in plain words, checks, launch steps, research |
| `Analysis/32` | Results of the last round (Step 60) | Neither arm passes; why; MaskGeo-Net final |
| `Analysis/33` | Backbone against SegFormer-B2, and MaskGeo-Net built on SegFormer-B2 (Step 61) | Three-seed comparison, modules in plain words, what it can prove, pass rule, checks, launch |
| `Analysis/37` | Results of the SAM run (Step 65) | Fails the pass rule; why; where the project stands |
| `P_medsam_run` | Statistics of the SAM run | `results/analysis/`: against the backbone and MaskGeo-Net, seed 2026 (`Analysis/37`) |
| `P_loss_headroom` | What loss-function changes could reach, measured on saved predictions (no training) | `results/analysis/`: class offsets by nested cross-validation, error types, mask-class disagreements, three seeds of MaskGeo-Net and the backbone (`Analysis/38`) |
| `P_loss_run` | Statistics and error types of the loss run | `results/analysis/`: MaskGeo-Net with the new loss against the backbone, MaskGeo-Net and the backbone with the same loss, seed 2026 (`Analysis/40`) |
| `P_new_encoders` | Statistics and error types of MaskGeo-Net on Swin-Base and on MambaVision-Tiny | `results/analysis/`: against the backbone and MaskGeo-Net on ConvNeXt, seed 2026, Holm across the 4 pairs (`Analysis/42`) |
| `P_selective_check` | Selective prediction pre-check | `results/analysis/`: confidence scores against errors on saved predictions (`Analysis/42` section 4.1) |
| `P_language_guided` | Statistics and error types of the language-guided run | `results/analysis/`: MaskGeo-Net with the text head against the backbone, MaskGeo-Net and the plain MedSigLIP classifier, seed 2026 (`Analysis/44`) |
| `Analysis/36` | The SAM run built and checked, and how to launch it (Step 64) | Modules in plain words, pass rule, launch |
| `A3_medsam` | MaskGeo-Net seed 2026 (filed weights) with self-prompted MedSAM refinement (`--trained-weights auto:A3_geometry --medsam`) | `Analysis/35` section 4, `Analysis/36` |
| `A3_lossmc` | MaskGeo-Net trained with the mask-consistent margin loss (`--lossmc`), seed 2026 | `Analysis/38` section 5, `Analysis/39` |
| `S10_lossmc` | The backbone (ConvNeXt U-Net) trained with the same mask-consistent margin loss, the fairness control | `Analysis/38` section 5, `Analysis/39` |
| `A3_swinb` | MaskGeo-Net on a Swin-Base encoder (larger transformer, ImageNet-22k), seed 2026 | `Analysis/41` |
| `A3_mambavision` | MaskGeo-Net on a MambaVision-Tiny encoder (hybrid Mamba-transformer), seed 2026 | `Analysis/41` |
| `S10_swinb` | The plain U-Net on the same Swin-Base encoder, the fairness control (stage 2 only) | `Analysis/41` section 3 |
| `S10_mambavision` | The plain U-Net on the same MambaVision-Tiny encoder, the fairness control (stage 2 only) | `Analysis/41` section 3 |
| `A3_text` | MaskGeo-Net with a text-matching class head (network variant `A3T`): class scores are similarities to MedSigLIP embeddings of written class definitions, seed 2026 | `Analysis/43` |
| `S12_medsiglip` | The plain MedSigLIP image classifier (last 2 of 27 blocks trained), 448 × 448, the baseline for the language-guided run | `Analysis/43` section 3 |
| `Analysis/35` | Can SAM help beat the backbone, and what to do now (Step 63) | SAM family in plain words, perfect-outline limit, one SAM design with pass rule, honest paper claims |
| `Analysis/34` | Results of MaskGeo-Net on SegFormer-B2 (Step 62) | Stage 1 fails; why; MaskGeo-Net beats its backbone on FracAtlas and the deletion test |
| `P_segformer_trunk_stage1` | Statistics of the SegFormer-trunk runs | `results/analysis/`: paired tests against both SegFormer baselines and the ConvNeXt models (`Analysis/34`) |
| `P_segformer_trunk_interpretability` | Oracle and deletion tests of the SegFormer-trunk runs | `results/analysis/` (`Analysis/34`) |
| `P_fracatlas_heads` | FracAtlas, MaskGeo-Net head against its own seed-matched backbone (4 pairs) | `results/analysis/`, built by `scripts/fracatlas_heads_check.py` (`Analysis/34`) |
| `A3_segformer` | MaskGeo-Net heads on a SegFormer-B2 trunk (`--net slg:mit_b2:A3`), seed 2026, with FracAtlas; fails stage 1 (.791) | `Analysis/33`, `Analysis/34` |
| `S09_segformer_plainhead` | SegFormer-B2 trunk with a binary fracture mask and a plain class head (`--net slg:mit_b2:A1`): the fair backbone of `A3_segformer` | `Analysis/33` |
| `A3D_dysample` | Final-round run: MaskGeo-Net with DySample upsampling in the decoder (fails, .834) | `Analysis/28` section 6, `Analysis/29` |
| `A3F_dual_encoder` | Final-round run: MaskGeo-Net with ConvNeXt-Tiny and SegFormer MiT-B2 encoders fused (fails, .793) | `Analysis/28` section 6, `Analysis/29` |
| `S10_m0_convnext_unet_s3026`, `S10_m0_convnext_unet_s4026`, `S09_segformer_b2_s4026` | Extra seeds of the backbone and SegFormer-B2 (done; three seeds of each) | `Analysis/28` sections 5–6, `Analysis/29` |
| `figures/drawio` | Editable draw.io diagrams | `maskgeo_net_architecture.drawio`: open at app.diagrams.net, export as PDF or SVG |
| `A3A_attention_pool` | Push-round run: MaskGeo-Net + mask-guided attention pooling | Variant `A3A` in `src/femurseg/slg.py` (`Analysis/26` section 9) |
| `A3S_shape_encoder` | Push-round run: MaskGeo-Net + outline-shape encoder | Variant `A3S` in `src/femurseg/slg.py` (`Analysis/26` section 9) |
| `A3_geometry_e100` | Push-round run: MaskGeo-Net trained 100 epochs | Same code as `A3_geometry` (`Analysis/26` section 9) |
| `A3_geometry_1152` | Push-round run: MaskGeo-Net at 768 × 1152 input | Same code as `A3_geometry` (`Analysis/26` section 9) |
| `P_push_round_vs_backbone` | Paired statistics of the push round | `results/analysis/`: each candidate against the backbone and against MaskGeo-Net seed 2026 (`Analysis/27`) |
| `P_push_round_table` | Tables of the push round | `results/analysis/`: pass-rule verdicts and ranked tables, built by `scripts/push_round_table.py` (`Analysis/27`) |
| `P_final_round_vs_backbone` | Statistics of the final round | `results/analysis/`: each final-round candidate against the backbone, MaskGeo-Net and SegFormer-B2 (`Analysis/29`) |
| `P_final_round_table` | Tables of the final round | `results/analysis/`: pass-rule verdicts, built by `scripts/push_round_table.py --round final` (`Analysis/29`) |
| `P_three_seed_s3026_vs_baselines`, `P_three_seed_s4026_vs_baselines` | MaskGeo-Net seeds 3026 and 4026 against the 10 baselines, seed-matched | `results/analysis/` (`Analysis/29`) |
| `P_interp_three_seed_s3026`, `P_interp_three_seed_s4026` | Region deletion test against the seed-matched backbone | `results/analysis/` (`Analysis/29`) |
| `P_three_seed_ensembles` | Three-seed ensembles of MaskGeo-Net, the backbone and SegFormer-B2 | `results/analysis/` (`Analysis/29`) |
| `P_three_seed_rule_verdict` | The rule of report 22 applied over three seeds | `results/analysis/`, built by `scripts/three_seed_rule.py` (`Analysis/29`) |
| `P_headroom_check` | How much room is left above the backbone | `results/analysis/`: systematic, shared and model-specific errors over 38 strong runs, built by `scripts/headroom_check.py` (`Analysis/30`) |
| `P_last_round_vs_backbone` | Statistics of the last round | `results/analysis/`: each arm against the backbone, its same-recipe backbone and MaskGeo-Net (`Analysis/32`) |
| `P_last_round_table` | Tables of the last round | `results/analysis/`: pass rule of `Analysis/30` section 7 and ranked tables, built by `scripts/last_round_table.py` (`Analysis/32`) |
| `A3_selfpretrain`, `S10_selfpretrain`, `A3_elr`, `S10_elr` | Last-round runs: MaskGeo-Net and the backbone with self-supervised pre-training on our own x-rays (`--selfpretrain-epochs 50`), and with early-learning regularisation (`--elr`); all filed, neither MaskGeo-Net arm passes (.808, .792) | `Analysis/30` section 5, `Analysis/31`, `Analysis/32` |
| `P_A3_geometry_vs_baselines`, `P_A3_geometry_s3026_vs_baselines`, `P_A3_geometry_s4026_vs_baselines` | Statistics folders: each seed of the proposed model against the ten baselines | Paired tests, Holm across the ten baselines within the seed (`Analysis/23` section 3) |
| `P_rule_verdict` | Analysis folder: the two-of-three-seeds verdict per baseline | `scripts/paper_rule_check.py` (`Analysis/23` section 3) |
| `P_segformer_seed2_ablation_backbone` | Statistics folder: against the SegFormer-B2 second seed, the ablation, and the deletion pairs | `Analysis/23` sections 2, 4 and 6 |
| `P_seed_ensemble_vs_baselines` | Statistics folder: the three seeds of the proposed model averaged, against the baselines | `scripts/seed_ensemble.py`; secondary result (`Analysis/23` section 5) |
| `P_interp_s3026`, `P_interp_s4026`, `P_interp_oracle_risk` | Analysis folders: region deletion, oracle and risk–coverage tests of the new seeds | `scripts/run_interpretability.py` (`Analysis/23` section 7) |
| `P_fracatlas_table` | Analysis folder: FracAtlas table of every model | `scripts/fracatlas_table.py` (`Analysis/23` section 8) |
| `N_fracatlas_zero_shot` | FracAtlas zero-shot test | Every baseline and SLG-Net, as trained on HUSJA-UA, on the 148 FracAtlas hips (`scripts/eval_fracatlas.py`, `Analysis/11` section 8.4) |
| `N_fracatlas_segzoom` | FracAtlas test of the segment-and-zoom network | The same zero-shot test for the 5-fold segment-and-zoom network (needs its weights) |

Run series in the register: **S** = shared baselines, **A** = Paper A (SLG-Net), **R** = Paper B (RefFrac), **N** = the new method (`Analysis/11`).

## Analyses (`results/analysis/<folder>/`)

| Folder | Name in the documents | Question |
|---|---|---|
| `C01_yolo_1024_vs_640` | YOLO resolution analysis | Does 1024 px beat 640 px for YOLOv8s-seg? Do we reproduce the article? |
| `C02_yolov8_vs_yolo11` | YOLO version analysis | YOLOv8s-seg vs YOLO11s-seg |
| `C03_classifiers_vs_yolo` | classifier analysis | The three classifiers vs YOLOv8s-seg |
| `C04_segmenters_vs_yolo` | segmenter analysis | The segmenters and ConvNeXt U-Net vs YOLOv8s-seg |
| `C05_mask_task_s06_vs_s10` | mask-task analysis | Does learning the mask help the classifier? (ConvNeXt-T classifier vs ConvNeXt U-Net) |
| `C06_paperA_dev_fold0` | SLG-Net development analysis | SLG-Net's fold-0 development decisions |
| `C07_paperA_ablation_chain` | SLG-Net ablation analysis | Each step of the SLG-Net chain against the step before |
| `C08_paperA_interpretability` | SLG-Net interpretability analysis | Oracle, region deletion, risk–coverage, geometry; SLG-Net vs ConvNeXt U-Net under deletion |
| `C09_paperA_main_table` | SLG-Net main-table analysis | SLG-Net against every baseline |
| `C10_paperB_orientation_review` | orientation review | Review of the left/right rule of the reference bank |
| `C11_paperA_seed2` | SLG-Net second-seed check | Does SLG-Net's frozen design hold with another seed? |
| `C12_paperB_dev_fold0` | RefFrac development analysis | RefFrac's fold-0 development decisions |
| `C13_paperB_reference` | reference analysis | Does a healthy reference help, and does retrieval matter? |
| `C14_paperB_partner` | own-hip analysis | The patient's own other hip, and the pairing shortcut |
| `C15_paperB_components` | RefFrac component analysis | Alignment, fusion and the AASN-style model |
| `C16_paperB_main_table` | RefFrac main-table analysis | RefFrac against every baseline |
| `C17_ensembles` | ensemble analysis | Do ensembles of saved predictions buy accuracy? |
| `M1_baseline_table` | baseline table | All ten baselines side by side |
| `standard_metrics_all_runs` | standard-metrics tables | Every model with the standard metrics only (`Analysis/11` section 2.2): accuracy, macro precision, recall and F1, per-class precision, recall and F1, sensitivity, specificity, AUC, confusion matrices, Dice, IoU, HD95 |
| `N_screening_fold0` | fold-0 screening scores | The three new method candidates (two seeds each) and the two ConvNeXt U-Net runs on fold 0: standard metrics (`standard_metrics.md`) and intervals with paired tests (`stats.md`). `Analysis/11` section 7.5 |
| `label_limit` | label-limit check | Who decides a femur's Dice: the femur's share against the network's across all mask runs, outline sizes training against test, and the same on FracAtlas (`Analysis/14` section 1) |
| `yolo_gap` | YOLO gap check | Where YOLOv8s-seg loses to the ConvNeXt U-Net (error kinds, shared femurs, ceilings if one gap were fixed) (`Analysis/15` section 1) |
| `weak_spots` | Weak-spot check | What each of the 28 five-fold runs got wrong, femurs no run gets right, the ConvNeXt U-Net's errors by confusion, and ceilings from averaging saved predictions (`scripts/weak_spot_check.py`, `Analysis/16`) |
| `N2_bgc_vs_mask_baselines` | Boundary-Guided Consensus Network against the mask baselines | Both new-method runs against the seven mask-producing baselines and the second ConvNeXt U-Net run: intervals and paired tests, out of fold and test set (`Analysis/13` section 14) |
| `N2_bgc_vs_classifiers` | Boundary-Guided Consensus Network against the classifiers | Both new-method runs against DenseNet-121, EfficientNet-B4 and the ConvNeXt-T classifier (accuracy tests of the pass rule) |
| `N1_segzoom_vs_baselines` | segment-and-zoom against the baselines | The 5-fold segment-and-zoom network against the ConvNeXt U-Net (both runs), YOLOv8s-seg and SegFormer-B2: intervals and paired tests, out of fold and test set. `Analysis/11` section 7.6 |

## Other terms
- **OOF (out of fold):** each of the 1,043 training femurs is predicted by the fold model that did not see it. This is the main evaluation scope.
- **Test:** the 210 femurs of the released test set, predicted by the ensemble of the 5 fold models.
- **Garden I-II recall:** share of the 57 (OOF) or 16 (test) undisplaced neck fractures that are found and graded correctly.
- **Paper A / Paper B:** the two original plans (SLG-Net and RefFrac). Since 2026-11-28 they form one combined paper.
