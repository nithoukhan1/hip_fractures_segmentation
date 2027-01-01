# Every 5-fold run on the base article's metrics and ours

Out of fold: 1,043 femurs (701 x-rays) of the released training set, 5 folds grouped by x-ray (patient identifiers are not released). Test: the released test set, 210 femurs (146 x-rays), the same test set as the article. Accuracy = 6-class accuracy; Dice (detected) = mean over fractures the model found, the article's definition; Dice (all) = every fractured femur, a missed one counts 0. Test, one model = mean of the 5 fold models (comparable with the article's single model); test, ensemble = the 5 fold models averaged. **Bold** = better than the article (AUC 0.981, accuracy 86.19%, Dice 0.77).

| Model | Group | OOF AUC | OOF accuracy | OOF macro-F1 | OOF Dice (all) | OOF Dice (detected) | Test one model: AUC | accuracy | Dice (detected) | Test ensemble: AUC | accuracy | macro-F1 | Dice (detected) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Base article, final YOLOv8s-seg (one split) | Published | – | – | – | – | – | 0.981 | 86.19% | 0.77 | – | – | – | – |
| YOLOv8s-seg 1024 px (the article's method, reproduced) | Baseline | 0.975 | 83.2% | 0.744 | 0.740 | 0.800 | **0.985** | 84.6% | 0.741 | **0.994** | **88.1%** | 0.845 | 0.751 |
| YOLOv8s-seg 640 px | Baseline | 0.975 | 82.6% | 0.751 | 0.746 | 0.798 | 0.979 | 82.2% | 0.741 | **0.994** | 83.8% | 0.787 | 0.752 |
| YOLO11s-seg 1024 px | Baseline | 0.974 | 82.2% | 0.719 | 0.743 | 0.800 | **0.988** | 81.1% | 0.737 | **0.994** | 85.2% | 0.801 | 0.750 |
| DenseNet-121 classifier | Baseline | 0.992 | 86.8% | 0.802 | nan | nan | **0.997** | 84.8% | nan | **0.999** | 85.7% | 0.760 | nan |
| EfficientNet-B4 classifier | Baseline | 0.990 | 84.8% | 0.755 | nan | nan | **0.990** | 80.6% | nan | **0.994** | 81.0% | 0.744 | nan |
| ConvNeXt-Tiny classifier | Baseline | 0.990 | 86.4% | 0.784 | nan | nan | **0.998** | 83.5% | nan | **1.000** | 84.8% | 0.742 | nan |
| ResNet-34 U-Net | Baseline | 0.990 | 86.3% | 0.800 | 0.748 | 0.772 | **0.993** | 84.6% | 0.718 | **0.999** | **86.7%** | 0.799 | 0.736 |
| ResNet-34 DeepLabV3+ | Baseline | 0.990 | 86.2% | 0.800 | 0.749 | 0.781 | **0.993** | 85.5% | 0.733 | **0.999** | 86.2% | 0.778 | 0.750 |
| SegFormer-B2 | Baseline | 0.994 | 87.9% | 0.817 | 0.766 | 0.784 | **0.997** | **86.8%** | 0.735 | **0.999** | **88.1%** | 0.804 | 0.747 |
| ConvNeXt U-Net | Baseline (our core model) | 0.995 | 88.4% | 0.825 | 0.777 | 0.799 | **0.999** | 86.0% | 0.746 | **0.999** | **86.7%** | 0.779 | 0.749 |
| ConvNeXt U-Net, second training | Baseline (our core model) | 0.994 | 88.3% | 0.825 | 0.778 | 0.802 | **0.999** | 85.0% | 0.743 | **1.000** | 85.2% | 0.783 | 0.738 |
| SLG-Net chain: + region pooling | New: SLG-Net (Paper A) | 0.996 | 88.3% | 0.820 | 0.772 | 0.790 | **0.999** | **86.3%** | 0.737 | **0.999** | 86.2% | 0.785 | 0.743 |
| SLG-Net chain: + region geometry | New: SLG-Net (Paper A) | 0.996 | 88.9% | 0.838 | 0.777 | 0.792 | **0.998** | **86.5%** | 0.742 | **0.999** | 85.7% | 0.786 | 0.739 |
| SLG-Net chain: + location-to-grade hierarchy | New: SLG-Net (Paper A) | 0.994 | 87.8% | 0.823 | 0.770 | 0.786 | **0.998** | **86.3%** | 0.745 | **0.999** | **87.1%** | 0.800 | 0.737 |
| SLG-Net chain: + shared grade trunk | New: SLG-Net (Paper A) | 0.994 | 88.0% | 0.820 | 0.769 | 0.783 | **0.998** | 85.5% | 0.743 | **1.000** | **87.1%** | 0.792 | 0.739 |
| SLG-Net (full, + logit adjustment) | New: SLG-Net (Paper A) | 0.996 | 87.0% | 0.806 | 0.774 | 0.796 | **0.999** | **86.3%** | 0.745 | **0.999** | **88.6%** | 0.820 | 0.747 |
| AASN-style reference model | New: RefFrac (Paper B) | 0.994 | 87.7% | 0.820 | 0.781 | 0.795 | **0.999** | 85.4% | 0.738 | **0.999** | 86.2% | 0.798 | 0.748 |
| One random healthy reference | New: RefFrac (Paper B) | 0.994 | 87.8% | 0.814 | 0.781 | 0.798 | **0.999** | 86.1% | 0.744 | **0.999** | **86.7%** | 0.804 | 0.746 |
| One nearest healthy reference | New: RefFrac (Paper B) | 0.993 | 88.0% | 0.826 | 0.775 | 0.788 | **0.996** | 85.1% | 0.740 | **0.999** | 84.3% | 0.765 | 0.742 |
| RefFrac (full) | New: RefFrac (Paper B) | 0.994 | 88.2% | 0.826 | 0.777 | 0.797 | **0.998** | 86.0% | 0.744 | **1.000** | 85.7% | 0.779 | 0.749 |
| RefFrac with concatenation | New: RefFrac (Paper B) | 0.996 | 88.7% | 0.827 | 0.780 | 0.802 | **0.998** | 85.8% | 0.747 | **0.999** | 84.8% | 0.741 | 0.751 |
| RefFrac without alignment | New: RefFrac (Paper B) | 0.995 | 87.1% | 0.807 | 0.777 | 0.798 | **0.997** | 85.9% | 0.746 | **0.999** | 85.7% | 0.788 | 0.751 |
| RefFrac with affine alignment | New: RefFrac (Paper B) | 0.995 | 87.7% | 0.814 | 0.776 | 0.799 | **0.998** | 85.3% | 0.749 | **0.998** | 86.2% | 0.792 | 0.753 |
| Own other hip as reference | New: RefFrac (Paper B) | 0.995 | 87.8% | 0.819 | 0.780 | 0.800 | **0.998** | 85.5% | 0.745 | **0.999** | **86.7%** | 0.796 | 0.752 |
| Segment-and-Zoom Network | New method | 0.995 | 88.5% | 0.833 | 0.781 | 0.804 | **0.999** | 85.7% | 0.751 | **0.999** | 84.8% | 0.764 | 0.754 |
| Boundary-Guided Consensus Network | New method | 0.996 | 88.5% | 0.833 | 0.781 | 0.795 | **0.999** | 85.3% | 0.732 | **0.999** | 85.2% | 0.768 | 0.728 |
| Boundary-Guided Consensus Network, training changes only | New method | 0.994 | 87.9% | 0.821 | 0.776 | 0.795 | **0.998** | 86.2% | 0.746 | **1.000** | **86.7%** | 0.787 | 0.751 |
| Fracture-Aware Multi-Task YOLO | New method | 0.993 | 84.2% | 0.724 | 0.765 | 0.793 | **0.994** | 85.0% | 0.732 | **0.998** | **87.1%** | 0.792 | 0.743 |
| Weak-Spot-Targeted Fracture Network | New method | 0.984 | 87.8% | 0.817 | 0.761 | 0.792 | **0.985** | 86.0% | 0.740 | **0.996** | 85.2% | 0.776 | 0.749 |
| DINOv3 ConvNeXt U-Net | New method | 0.980 | 84.1% | 0.760 | 0.751 | 0.793 | **0.992** | 82.3% | 0.732 | **0.997** | 85.2% | 0.762 | 0.747 |
| RAD-DINO U-Net | New method | 0.993 | 86.2% | 0.784 | 0.758 | 0.781 | **0.993** | 81.6% | 0.730 | **0.995** | 82.4% | 0.756 | 0.723 |
| Peer-Distilled Fracture Network | New method | 0.984 | 84.6% | 0.755 | 0.761 | 0.789 | **0.990** | 84.5% | 0.742 | **0.996** | **86.7%** | 0.802 | 0.732 |
| Self-Distilled, Outline-Debiased ConvNeXt U-Net | New method | 0.994 | 87.6% | 0.809 | 0.774 | 0.793 | **0.998** | 85.4% | 0.744 | **0.999** | 85.7% | 0.780 | 0.746 |
|   ablation: self-distillation only | New method | 0.994 | 87.9% | 0.819 | 0.776 | 0.796 | **0.998** | 85.0% | 0.745 | **0.999** | 85.2% | 0.767 | 0.748 |
|   ablation: outline weights only | New method | 0.995 | 88.2% | 0.817 | 0.776 | 0.795 | **0.998** | **86.4%** | 0.742 | **0.999** | 84.8% | 0.754 | 0.744 |
| Fracture-Pretrained ConvNeXt U-Net | New method | 0.995 | 87.1% | 0.810 | 0.768 | 0.797 | **0.998** | 84.2% | 0.748 | **0.999** | 84.8% | 0.748 | 0.747 |
| SLG-Net with region geometry (proposed), second seed | Paper runs (Step 50) | 0.996 | 87.7% | 0.821 | 0.774 | 0.785 | **0.998** | **86.5%** | 0.742 | **0.999** | 84.8% | 0.774 | 0.747 |
| SLG-Net with region geometry (proposed), third seed | Paper runs (Step 50) | 0.996 | 88.5% | 0.827 | 0.768 | 0.795 | **0.998** | **87.0%** | 0.751 | **0.999** | **87.1%** | 0.792 | 0.759 |
| Ablation: region geometry without region pooling | Paper runs (Step 50) | 0.993 | 87.4% | 0.811 | 0.779 | 0.796 | **0.999** | 85.3% | 0.745 | **1.000** | **87.1%** | 0.801 | 0.745 |
| SegFormer-B2, second seed | Paper runs (Step 50) | 0.993 | 86.8% | 0.802 | 0.766 | 0.792 | **0.996** | 84.7% | 0.741 | **0.999** | **87.1%** | 0.817 | 0.757 |
| MaskGeo-Net + mask-guided attention pooling | Push round (Step 54) | 0.993 | 87.8% | 0.811 | 0.770 | 0.792 | **0.998** | **86.4%** | 0.745 | **0.999** | **88.1%** | 0.810 | 0.753 |
| MaskGeo-Net + outline-shape encoder | Push round (Step 54) | 0.995 | 88.4% | 0.820 | 0.770 | 0.794 | **0.995** | 86.2% | 0.746 | **0.998** | 84.8% | 0.758 | 0.757 |
| MaskGeo-Net at 768 x 1152 input | Push round (Step 54) | 0.996 | 87.9% | 0.817 | 0.767 | 0.794 | **0.998** | 86.2% | 0.750 | **0.999** | **86.7%** | 0.809 | 0.767 |
| MaskGeo-Net trained 100 epochs | Push round (Step 54) | 0.993 | 87.3% | 0.810 | 0.772 | 0.801 | **0.997** | 85.5% | 0.749 | **0.999** | **86.7%** | 0.780 | 0.745 |
| MaskGeo-Net + DySample upsampling | Final round (Step 56) | 0.997 | 89.1% | 0.834 | 0.771 | 0.801 | **0.997** | **86.5%** | 0.754 | **0.998** | **87.6%** | 0.791 | 0.763 |
| MaskGeo-Net + SegFormer encoder (dual encoder) | Final round (Step 56) | 0.995 | 87.2% | 0.793 | 0.767 | 0.793 | **0.999** | 85.9% | 0.744 | **0.999** | **88.1%** | 0.818 | 0.746 |
| ConvNeXt U-Net, seed 3026 | Final round (Step 56) | 0.995 | 88.0% | 0.822 | 0.777 | 0.805 | **0.997** | 84.6% | 0.748 | **0.998** | 85.7% | 0.770 | 0.751 |
| ConvNeXt U-Net, seed 4026 | Final round (Step 56) | 0.997 | 88.1% | 0.820 | 0.780 | 0.800 | **0.999** | 85.3% | 0.748 | **0.999** | **86.7%** | 0.789 | 0.751 |
| SegFormer-B2, third seed | Final round (Step 56) | 0.992 | 87.7% | 0.816 | 0.769 | 0.791 | **0.996** | 85.8% | 0.739 | **0.996** | 84.3% | 0.759 | 0.755 |
| MaskGeo-Net + self-supervised pre-training | Last round (Step 59) | 0.994 | 86.7% | 0.808 | 0.767 | 0.788 | **0.997** | 85.5% | 0.743 | **0.999** | 86.2% | 0.785 | 0.745 |
| ConvNeXt U-Net + self-supervised pre-training | Last round (Step 59) | 0.995 | 88.1% | 0.827 | 0.779 | 0.796 | **0.999** | 85.5% | 0.740 | **1.000** | 84.3% | 0.762 | 0.738 |
| MaskGeo-Net + early-learning regularisation | Last round (Step 59) | 0.993 | 86.8% | 0.792 | 0.764 | 0.785 | **0.994** | 85.7% | 0.742 | **0.998** | 85.7% | 0.766 | 0.758 |
| ConvNeXt U-Net + early-learning regularisation | Last round (Step 59) | 0.992 | 87.3% | 0.814 | 0.775 | 0.790 | **0.997** | 86.2% | 0.739 | **1.000** | **86.7%** | 0.797 | 0.732 |
| MaskGeo-Net on SegFormer-B2 | SegFormer-B2 trunk (Step 61) | 0.995 | 86.2% | 0.791 | 0.765 | 0.793 | **0.998** | **86.4%** | 0.738 | **0.999** | **86.7%** | 0.783 | 0.752 |
| SegFormer-B2 with a plain class head | SegFormer-B2 trunk (Step 61) | 0.994 | 86.8% | 0.805 | 0.764 | 0.790 | **0.998** | 85.4% | 0.739 | **0.999** | **87.1%** | 0.790 | 0.742 |
| MaskGeo-Net + self-prompted MedSAM refinement | SAM run (Step 64) | 0.995 | 88.7% | 0.837 | 0.766 | 0.798 | **0.998** | 86.1% | 0.742 | **0.999** | **86.7%** | 0.773 | 0.753 |
| MaskGeo-Net + mask-consistent margin loss | Loss run (Step 67) | 0.996 | 88.7% | 0.836 | 0.770 | 0.798 | **0.996** | **86.7%** | 0.747 | **0.999** | 86.2% | 0.788 | 0.762 |
| ConvNeXt U-Net + mask-consistent margin loss | Loss run (Step 67) | 0.995 | 88.0% | 0.825 | 0.784 | 0.796 | **0.999** | 85.5% | 0.742 | **0.999** | 86.2% | 0.785 | 0.751 |
| MaskGeo-Net on a Swin-Base encoder | New encoder (Step 69) | 0.997 | 87.3% | 0.808 | 0.778 | 0.793 | **0.996** | 85.0% | 0.735 | **0.999** | **87.1%** | 0.815 | 0.738 |
| MaskGeo-Net on a MambaVision-Tiny encoder | New encoder (Step 69) | 0.991 | 85.4% | 0.786 | 0.756 | 0.788 | **0.997** | 85.0% | 0.733 | **0.999** | 84.8% | 0.790 | 0.744 |
| MaskGeo-Net with a class-definition text head (MedSigLIP) | Language-guided (Step 71) | 0.983 | 87.6% | 0.805 | 0.771 | 0.798 | **0.993** | 85.2% | 0.742 | **0.999** | 84.8% | 0.744 | 0.761 |
| Plain MedSigLIP image classifier | Language-guided (Step 71) | 0.975 | 79.4% | 0.686 | nan | nan | 0.972 | 73.1% | nan | 0.973 | 75.7% | 0.666 | nan |
