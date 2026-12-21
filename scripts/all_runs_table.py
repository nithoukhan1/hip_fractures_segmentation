"""One table of every 5-fold run (baselines and new methods) on the base article's metrics and ours, out of fold
and on the released test set (Analysis/20). Reads only filed metrics.json files.

    python scripts/all_runs_table.py      -> results/analysis/all_runs_table/table.md and table.csv
"""
import csv
import json
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])
ARTICLE = {"auc": 0.981, "acc": 181 / 210, "dice_det": 0.77}  # Gonzalez et al. 2025, final YOLOv8s-seg, test set (86.19% = 181 of 210)
RUNS = [  # (folder, full name, group)
    ("S01_yolov8s_seg_1024", "YOLOv8s-seg 1024 px (the article's method, reproduced)", "Baseline"),
    ("S02_yolov8s_seg_640", "YOLOv8s-seg 640 px", "Baseline"),
    ("S03_yolo11s_seg_1024", "YOLO11s-seg 1024 px", "Baseline"),
    ("S04_densenet121", "DenseNet-121 classifier", "Baseline"),
    ("S05_efficientnet_b4", "EfficientNet-B4 classifier", "Baseline"),
    ("S06_convnext_tiny", "ConvNeXt-Tiny classifier", "Baseline"),
    ("S07_unet_r34", "ResNet-34 U-Net", "Baseline"),
    ("S08_deeplabv3p_r34", "ResNet-34 DeepLabV3+", "Baseline"),
    ("S09_segformer_b2", "SegFormer-B2", "Baseline"),
    ("S10_m0_convnext_unet", "ConvNeXt U-Net", "Baseline (our core model)"),
    ("A1_m0_deletion", "ConvNeXt U-Net, second training", "Baseline (our core model)"),
    ("A2_region", "SLG-Net chain: + region pooling", "New: SLG-Net (Paper A)"),
    ("A3_geometry", "SLG-Net chain: + region geometry", "New: SLG-Net (Paper A)"),
    ("A4_hierarchy", "SLG-Net chain: + location-to-grade hierarchy", "New: SLG-Net (Paper A)"),
    ("A5_shared_grade", "SLG-Net chain: + shared grade trunk", "New: SLG-Net (Paper A)"),
    ("A6_slgnet", "SLG-Net (full, + logit adjustment)", "New: SLG-Net (Paper A)"),
    ("R1_aasn", "AASN-style reference model", "New: RefFrac (Paper B)"),
    ("R2_random_ref", "One random healthy reference", "New: RefFrac (Paper B)"),
    ("R3_nearest_ref", "One nearest healthy reference", "New: RefFrac (Paper B)"),
    ("R4_refrac", "RefFrac (full)", "New: RefFrac (Paper B)"),
    ("R5_concat", "RefFrac with concatenation", "New: RefFrac (Paper B)"),
    ("R6a_no_align", "RefFrac without alignment", "New: RefFrac (Paper B)"),
    ("R6b_affine", "RefFrac with affine alignment", "New: RefFrac (Paper B)"),
    ("R7_partner", "Own other hip as reference", "New: RefFrac (Paper B)"),
    ("N1_segzoom", "Segment-and-Zoom Network", "New method"),
    ("N2_bgc_full", "Boundary-Guided Consensus Network", "New method"),
    ("N2_bgc_train", "Boundary-Guided Consensus Network, training changes only", "New method"),
    ("N3_fracyolo_predict", "Fracture-Aware Multi-Task YOLO", "New method"),
    ("N4_wst_full", "Weak-Spot-Targeted Fracture Network", "New method"),
    ("N5_dinov3_unet", "DINOv3 ConvNeXt U-Net", "New method"),
    ("N5_raddino_unet", "RAD-DINO U-Net", "New method"),
    ("N5_pdn_full", "Peer-Distilled Fracture Network", "New method"),
    ("N6_sdo_full", "Self-Distilled, Outline-Debiased ConvNeXt U-Net", "New method"),
    ("N6_sdo_sd", "  ablation: self-distillation only", "New method"),
    ("N6_sdo_ow", "  ablation: outline weights only", "New method"),
    ("N7_fracture_pretrained", "Fracture-Pretrained ConvNeXt U-Net", "New method"),
    ("A3_geometry_s3026", "SLG-Net with region geometry (proposed), second seed", "Paper runs (Step 50)"),
    ("A3_geometry_s4026", "SLG-Net with region geometry (proposed), third seed", "Paper runs (Step 50)"),
    ("A3G_geometry_no_region", "Ablation: region geometry without region pooling", "Paper runs (Step 50)"),
    ("S09_segformer_b2_s3026", "SegFormer-B2, second seed", "Paper runs (Step 50)"),
    ("A3A_attention_pool", "MaskGeo-Net + mask-guided attention pooling", "Push round (Step 54)"),
    ("A3S_shape_encoder", "MaskGeo-Net + outline-shape encoder", "Push round (Step 54)"),
    ("A3_geometry_1152", "MaskGeo-Net at 768 x 1152 input", "Push round (Step 54)"),
    ("A3_geometry_e100", "MaskGeo-Net trained 100 epochs", "Push round (Step 54)"),
    ("A3D_dysample", "MaskGeo-Net + DySample upsampling", "Final round (Step 56)"),
    ("A3F_dual_encoder", "MaskGeo-Net + SegFormer encoder (dual encoder)", "Final round (Step 56)"),
    ("S10_m0_convnext_unet_s3026", "ConvNeXt U-Net, seed 3026", "Final round (Step 56)"),
    ("S10_m0_convnext_unet_s4026", "ConvNeXt U-Net, seed 4026", "Final round (Step 56)"),
    ("S09_segformer_b2_s4026", "SegFormer-B2, third seed", "Final round (Step 56)"),
    ("A3_selfpretrain", "MaskGeo-Net + self-supervised pre-training", "Last round (Step 59)"),
    ("S10_selfpretrain", "ConvNeXt U-Net + self-supervised pre-training", "Last round (Step 59)"),
    ("A3_elr", "MaskGeo-Net + early-learning regularisation", "Last round (Step 59)"),
    ("S10_elr", "ConvNeXt U-Net + early-learning regularisation", "Last round (Step 59)"),
    ("A3_segformer", "MaskGeo-Net on SegFormer-B2", "SegFormer-B2 trunk (Step 61)"),
    ("S09_segformer_plainhead", "SegFormer-B2 with a plain class head", "SegFormer-B2 trunk (Step 61)"),
    ("A3_medsam", "MaskGeo-Net + self-prompted MedSAM refinement", "SAM run (Step 64)"),
    ("A3_lossmc", "MaskGeo-Net + mask-consistent margin loss", "Loss run (Step 67)"),
    ("S10_lossmc", "ConvNeXt U-Net + mask-consistent margin loss", "Loss run (Step 67)"),
    ("A3_swinb", "MaskGeo-Net on a Swin-Base encoder", "New encoder (Step 69)"),
    ("A3_mambavision", "MaskGeo-Net on a MambaVision-Tiny encoder", "New encoder (Step 69)"),
    ("A3_text", "MaskGeo-Net with a class-definition text head (MedSigLIP)", "Language-guided (Step 71)"),
    ("S12_medsiglip", "Plain MedSigLIP image classifier", "Language-guided (Step 71)"),
]


def g(d, k):
    v = (d or {}).get(k)
    return None if v is None else float(v)


rows = []
for run, name, group in RUNS:
    m = json.load(open(f"results/{run}/metrics.json"))
    o, te, tm = m.get("oof", {}), m.get("test_ensemble", {}), m.get("test_models_mean", {})
    rows.append({"run": run, "name": name, "group": group,
                 "oof_auc": g(o, "auc_fracture"), "oof_acc": g(o, "accuracy_6class"), "oof_mf1": g(o, "macro_f1"),
                 "oof_dice": g(o, "dice_fractured_mean"), "oof_dice_det": g(o, "dice_detected_mean"),
                 "test1_auc": g(tm, "auc_fracture"), "test1_acc": g(tm, "accuracy_6class"),
                 "test1_dice_det": g(tm, "dice_detected_mean"),
                 "teste_auc": g(te, "auc_fracture"), "teste_acc": g(te, "accuracy_6class"), "teste_mf1": g(te, "macro_f1"),
                 "teste_dice_det": g(te, "dice_detected_mean"), "teste_dice": g(te, "dice_fractured_mean"),
                 "minutes": g(m, "minutes_total")})
out = Path("results/analysis/all_runs_table")
out.mkdir(parents=True, exist_ok=True)
with open(out / "table.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)


def f3(v, pct=False, mark=None):
    if v is None:
        return "–"
    s = f"{100 * v:.1f}%" if pct else f"{v:.3f}"
    return f"**{s}**" if mark is not None and v > mark + 1e-9 else s


lines = ["# Every 5-fold run on the base article's metrics and ours", "",
         "Out of fold: 1,043 femurs (701 x-rays) of the released training set, 5 folds grouped by x-ray (patient identifiers are not released). "
         "Test: the released test set, 210 femurs (146 x-rays), the same test set as the article. Accuracy = 6-class "
         "accuracy; Dice (detected) = mean over fractures the model found, the article's definition; Dice (all) = "
         "every fractured femur, a missed one counts 0. Test, one model = mean of the 5 fold models (comparable with "
         "the article's single model); test, ensemble = the 5 fold models averaged. **Bold** = better than the article "
         f"(AUC {ARTICLE['auc']}, accuracy {100 * ARTICLE['acc']:.2f}%, Dice {ARTICLE['dice_det']}).", "",
         "| Model | Group | OOF AUC | OOF accuracy | OOF macro-F1 | OOF Dice (all) | OOF Dice (detected) "
         "| Test one model: AUC | accuracy | Dice (detected) | Test ensemble: AUC | accuracy | macro-F1 | Dice (detected) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
         f"| Base article, final YOLOv8s-seg (one split) | Published | – | – | – | – | – | {ARTICLE['auc']} | "
         f"{100 * ARTICLE['acc']:.2f}% | {ARTICLE['dice_det']} | – | – | – | – |"]
for r in rows:
    lines.append(f"| {r['name']} | {r['group']} | {f3(r['oof_auc'])} | {f3(r['oof_acc'], True)} | {f3(r['oof_mf1'])} | "
                 f"{f3(r['oof_dice'])} | {f3(r['oof_dice_det'])} | {f3(r['test1_auc'], mark=ARTICLE['auc'])} | "
                 f"{f3(r['test1_acc'], True, ARTICLE['acc'])} | {f3(r['test1_dice_det'], mark=ARTICLE['dice_det'])} | "
                 f"{f3(r['teste_auc'], mark=ARTICLE['auc'])} | {f3(r['teste_acc'], True, ARTICLE['acc'])} | "
                 f"{f3(r['teste_mf1'])} | {f3(r['teste_dice_det'], mark=ARTICLE['dice_det'])} |")
(out / "table.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
