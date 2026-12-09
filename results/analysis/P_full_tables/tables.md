# Every comparison table of the paper (MaskGeo-Net)

Built by `scripts/paper_full_tables.py` from each run's `metrics.json`. Decisions at each run's own out-of-fold Youden threshold. Dice (all fractures): a missed fracture counts 0. Dice (detected): the article's definition, only fractures the model found. Classifiers have no outline, so no Dice.

**How to read:** rows are ranked by macro-F1 (the primary endpoint), best first. The best value of each column is in **bold** (ties too; for error counts the lowest). The ablation chain keeps its build-up order.

## Table A. Out of fold (1,043 femurs, five-fold cross-validation)

| Rank | Model | AUC | Sensitivity | Specificity | 6-class accuracy | Macro-F1 | Kappa | Balanced accuracy | Garden I-II recall | Dice (all fractures) | Dice (detected) | IoU (all fractures) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | MaskGeo-Net, seed 2026 | 0.996 | 0.981 | 0.972 | 88.9% | **0.838** | 0.854 | **0.825** | **0.684** | 0.777 | 0.792 | 0.657 |
| 2 | MaskGeo-Net, three-seed ensemble (secondary) | **0.997** | 0.976 | 0.983 | **89.0%** | 0.834 | **0.855** | 0.817 | 0.614 | 0.775 | 0.794 | – |
| 3 | MaskGeo-Net, mean ± SD of 3 seeds | 0.996 ± 0.000 | 0.977 ± 0.010 | 0.978 ± 0.012 | 88.4% ± 0.6 | 0.829 ± 0.008 | 0.847 ± 0.007 | 0.815 ± 0.011 | 0.637 ± 0.054 | 0.773 ± 0.005 | 0.791 ± 0.005 | 0.653 ± 0.004 |
| 4 | MaskGeo-Net, seed 4026 | 0.996 | 0.966 | **0.992** | 88.5% | 0.827 | 0.848 | 0.803 | 0.579 | 0.768 | 0.795 | 0.649 |
| 5 | ConvNeXt U-Net (backbone) | 0.995 | 0.972 | **0.992** | 88.4% | 0.825 | 0.847 | 0.804 | 0.544 | 0.777 | 0.799 | 0.658 |
| 6 | ConvNeXt U-Net, second training | 0.994 | 0.971 | 0.989 | 88.3% | 0.825 | 0.846 | 0.811 | 0.614 | **0.778** | **0.802** | **0.660** |
| 7 | MaskGeo-Net, seed 3026 | 0.996 | **0.985** | 0.970 | 87.7% | 0.821 | 0.839 | 0.817 | 0.649 | 0.774 | 0.785 | 0.653 |
| 8 | SegFormer-B2, seed 2026 | 0.994 | 0.976 | 0.970 | 87.9% | 0.817 | 0.841 | 0.810 | 0.579 | 0.766 | 0.784 | 0.644 |
| 9 | SegFormer-B2, seed 3026 | 0.993 | 0.968 | 0.981 | 86.8% | 0.802 | 0.826 | 0.797 | 0.526 | 0.766 | 0.792 | 0.646 |
| 10 | DenseNet-121 classifier | 0.992 | 0.962 | 0.983 | 86.8% | 0.802 | 0.825 | 0.787 | 0.579 | – | – | – |
| 11 | ResNet-34 U-Net | 0.990 | 0.969 | 0.970 | 86.3% | 0.800 | 0.820 | 0.802 | 0.614 | 0.748 | 0.772 | 0.626 |
| 12 | ResNet-34 DeepLabV3+ | 0.990 | 0.959 | 0.964 | 86.2% | 0.800 | 0.818 | 0.798 | 0.596 | 0.749 | 0.781 | 0.629 |
| 13 | ConvNeXt-Tiny classifier | 0.990 | 0.966 | 0.978 | 86.4% | 0.784 | 0.820 | 0.763 | 0.474 | – | – | – |
| 14 | EfficientNet-B4 classifier | 0.990 | 0.954 | 0.975 | 84.8% | 0.755 | 0.798 | 0.740 | 0.386 | – | – | – |
| 15 | YOLOv8s-seg 640 px | 0.975 | 0.935 | 0.970 | 82.6% | 0.751 | 0.772 | 0.765 | 0.544 | 0.746 | 0.798 | 0.630 |
| 16 | YOLOv8s-seg 1024 px (the article's method, retrained) | 0.975 | 0.925 | 0.970 | 83.2% | 0.744 | 0.779 | 0.738 | 0.509 | 0.740 | 0.800 | 0.625 |
| 17 | YOLO11s-seg 1024 px | 0.974 | 0.928 | 0.956 | 82.2% | 0.719 | 0.765 | 0.717 | 0.386 | 0.743 | 0.800 | 0.628 |

## Table B1. Released test set, one model (mean of the 5 fold models)

| Rank | Model | AUC | Sensitivity | Specificity | 6-class accuracy | Macro-F1 | Kappa | Balanced accuracy | Garden I-II recall | Dice (all fractures) | Dice (detected) | IoU (all fractures) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | SegFormer-B2, seed 2026 | 0.997 | 0.986 | 0.982 | 86.8% | **0.797** | 0.831 | 0.777 | 0.412 | 0.725 | 0.735 | 0.590 |
| 2 | MaskGeo-Net, seed 4026 | 0.998 | 0.961 | 0.991 | **87.0%** | **0.797** | **0.833** | 0.775 | 0.312 | 0.722 | **0.751** | 0.592 |
| 3 | YOLOv8s-seg 1024 px (the article's method, retrained) | 0.985 | 0.935 | 0.978 | 84.6% | 0.791 | 0.803 | **0.780** | 0.438 | 0.693 | 0.741 | 0.564 |
| 4 | MaskGeo-Net, mean ± SD of 3 seeds | 0.998 ± 0.000 | 0.977 ± 0.014 | 0.981 ± 0.011 | 86.6% ± 0.3 | 0.789 ± 0.007 | 0.829 ± 0.003 | 0.768 ± 0.007 | 0.317 ± 0.007 | 0.728 ± 0.006 | 0.745 ± 0.005 | 0.597 ± 0.005 |
| 5 | MaskGeo-Net, seed 3026 | 0.998 | **0.989** | 0.982 | 86.5% | 0.788 | 0.827 | 0.769 | 0.325 | **0.734** | 0.742 | **0.602** |
| 6 | ResNet-34 DeepLabV3+ | 0.993 | 0.961 | 0.978 | 85.5% | 0.784 | 0.815 | 0.764 | 0.375 | 0.704 | 0.733 | 0.573 |
| 7 | MaskGeo-Net, seed 2026 | 0.998 | 0.982 | 0.969 | 86.5% | 0.782 | 0.827 | 0.761 | 0.312 | 0.729 | 0.742 | 0.596 |
| 8 | ConvNeXt U-Net (backbone) | **0.999** | 0.983 | **1.000** | 86.0% | 0.776 | 0.821 | 0.757 | 0.312 | **0.734** | 0.746 | 0.600 |
| 9 | ResNet-34 U-Net | 0.993 | 0.972 | 0.972 | 84.6% | 0.770 | 0.803 | 0.752 | 0.375 | 0.698 | 0.718 | 0.563 |
| 10 | SegFormer-B2, seed 3026 | 0.996 | 0.966 | 0.988 | 84.7% | 0.767 | 0.804 | 0.747 | 0.350 | 0.715 | 0.741 | 0.582 |
| 11 | YOLOv8s-seg 640 px | 0.979 | 0.939 | 0.972 | 82.2% | 0.758 | 0.772 | 0.744 | 0.412 | 0.696 | 0.741 | 0.567 |
| 12 | ConvNeXt U-Net, second training | **0.999** | 0.985 | 0.985 | 85.0% | 0.756 | 0.809 | 0.741 | 0.300 | 0.732 | 0.743 | 0.599 |
| 13 | YOLO11s-seg 1024 px | 0.988 | 0.941 | 0.948 | 81.1% | 0.750 | 0.760 | 0.743 | **0.463** | 0.693 | 0.737 | 0.564 |
| 14 | DenseNet-121 classifier | 0.997 | 0.967 | 0.988 | 84.8% | 0.749 | 0.804 | 0.730 | 0.312 | – | – | – |
| 15 | EfficientNet-B4 classifier | 0.990 | 0.932 | 0.972 | 80.6% | 0.736 | 0.750 | 0.710 | 0.338 | – | – | – |
| 16 | ConvNeXt-Tiny classifier | 0.998 | 0.963 | 0.994 | 83.5% | 0.732 | 0.788 | 0.714 | 0.275 | – | – | – |

The article's own published row on this test set: AUC 0.981, 6-class accuracy 86.19%, Dice 0.77 (one selected run of six; mean of its six runs: AUC 0.986, accuracy 84.4%).

## Table B2. Released test set, five-fold ensemble

| Rank | Model | AUC | Sensitivity | Specificity | 6-class accuracy | Macro-F1 | Kappa | Balanced accuracy | Garden I-II recall | Dice (all fractures) | Dice (detected) | IoU (all fractures) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | YOLOv8s-seg 1024 px (the article's method, retrained) | 0.994 | 0.966 | 0.985 | **88.1%** | **0.845** | **0.849** | **0.840** | 0.500 | 0.725 | 0.751 | 0.594 |
| 2 | SegFormer-B2, seed 3026 | 0.999 | 0.945 | **1.000** | 87.1% | 0.817 | 0.835 | 0.789 | 0.438 | 0.715 | 0.757 | 0.588 |
| 3 | MaskGeo-Net, three-seed ensemble (secondary) | 0.999 | 0.979 | **1.000** | 87.6% | 0.806 | 0.842 | 0.783 | 0.312 | 0.732 | 0.747 | – |
| 4 | SegFormer-B2, seed 2026 | 0.999 | 0.986 | **1.000** | **88.1%** | 0.804 | 0.848 | 0.786 | 0.375 | 0.737 | 0.747 | 0.604 |
| 5 | YOLO11s-seg 1024 px | 0.994 | 0.972 | 0.969 | 85.2% | 0.801 | 0.813 | 0.801 | 0.438 | 0.730 | 0.750 | 0.599 |
| 6 | ResNet-34 U-Net | 0.999 | 0.966 | **1.000** | 86.7% | 0.799 | 0.829 | 0.771 | 0.375 | 0.711 | 0.736 | 0.579 |
| 7 | MaskGeo-Net, seed 4026 | 0.999 | 0.966 | **1.000** | 87.1% | 0.792 | 0.835 | 0.773 | 0.250 | 0.733 | **0.759** | 0.604 |
| 8 | YOLOv8s-seg 640 px | 0.994 | 0.972 | 0.938 | 83.8% | 0.787 | 0.795 | 0.774 | **0.562** | 0.731 | 0.752 | 0.599 |
| 9 | MaskGeo-Net, seed 2026 | 0.999 | 0.993 | 0.908 | 85.7% | 0.786 | 0.818 | 0.767 | 0.312 | 0.734 | 0.739 | 0.603 |
| 10 | MaskGeo-Net, mean ± SD of 3 seeds | 0.999 ± 0.000 | 0.984 ± 0.016 | 0.944 ± 0.049 | 85.9% ± 1.2 | 0.784 ± 0.009 | 0.820 ± 0.015 | 0.766 ± 0.008 | 0.292 ± 0.036 | 0.736 ± 0.005 | 0.748 ± 0.010 | 0.606 ± 0.005 |
| 11 | ConvNeXt U-Net, second training | **1.000** | **1.000** | 0.938 | 85.2% | 0.783 | 0.812 | 0.763 | 0.438 | 0.738 | 0.738 | 0.605 |
| 12 | ConvNeXt U-Net (backbone) | 0.999 | 0.993 | **1.000** | 86.7% | 0.779 | 0.829 | 0.757 | 0.312 | **0.744** | 0.749 | **0.611** |
| 13 | ResNet-34 DeepLabV3+ | 0.999 | 0.931 | **1.000** | 86.2% | 0.778 | 0.822 | 0.753 | 0.250 | 0.698 | 0.750 | 0.573 |
| 14 | MaskGeo-Net, seed 3026 | 0.999 | 0.993 | 0.923 | 84.8% | 0.774 | 0.806 | 0.757 | 0.312 | 0.742 | 0.747 | **0.611** |
| 15 | DenseNet-121 classifier | 0.999 | 0.986 | 0.969 | 85.7% | 0.760 | 0.817 | 0.744 | 0.250 | – | – | – |
| 16 | EfficientNet-B4 classifier | 0.994 | 0.924 | 0.985 | 81.0% | 0.744 | 0.755 | 0.720 | 0.312 | – | – | – |
| 17 | ConvNeXt-Tiny classifier | **1.000** | 0.993 | 0.969 | 84.8% | 0.742 | 0.805 | 0.727 | 0.250 | – | – | – |

## Table C. Per-class recall and F1, out of fold

Femurs per class: No fracture 363, Neck Garden I-II 57, Neck Garden III-IV 254, Pertroch. Evans I-II 134, Pertroch. Evans III-V 199, Subtrochanteric 36. Ranked by macro-F1; bold = the best F1 of that class.

| Rank | Model | No fracture recall / F1 | Neck Garden I-II recall / F1 | Neck Garden III-IV recall / F1 | Pertroch. Evans I-II recall / F1 | Pertroch. Evans III-V recall / F1 | Subtrochanteric recall / F1 |
|---|---|---|---|---|---|---|---|
| 1 | MaskGeo-Net, seed 2026 | **0.97 / 0.97** | **0.68 / 0.70** | 0.91 / 0.91 | **0.81 / 0.79** | 0.85 / 0.85 | 0.72 / 0.81 |
| 2 | MaskGeo-Net, seed 4026 | **0.99 / 0.97** | 0.58 / 0.69 | 0.90 / 0.90 | 0.80 / 0.76 | **0.85 / 0.86** | 0.69 / 0.78 |
| 3 | ConvNeXt U-Net (backbone) | **0.99 / 0.97** | 0.54 / 0.62 | 0.91 / 0.91 | 0.79 / 0.75 | **0.84 / 0.86** | **0.75 / 0.84** |
| 4 | ConvNeXt U-Net, second training | **0.99 / 0.97** | 0.61 / 0.67 | **0.92 / 0.92** | 0.77 / 0.74 | 0.82 / 0.85 | 0.75 / 0.81 |
| 5 | MaskGeo-Net, seed 3026 | **0.97 / 0.97** | 0.65 / 0.66 | 0.90 / 0.90 | 0.76 / 0.74 | 0.84 / 0.84 | 0.78 / 0.81 |
| 6 | SegFormer-B2, seed 2026 | 0.97 / 0.96 | 0.58 / 0.62 | 0.91 / 0.91 | 0.77 / 0.75 | 0.86 / 0.85 | 0.78 / 0.80 |
| 7 | SegFormer-B2, seed 3026 | 0.98 / 0.96 | 0.53 / 0.56 | 0.87 / 0.89 | 0.75 / 0.74 | 0.84 / 0.85 | 0.81 / 0.82 |
| 8 | DenseNet-121 classifier | 0.98 / 0.96 | 0.58 / 0.64 | 0.89 / 0.89 | 0.76 / 0.74 | 0.81 / 0.83 | 0.69 / 0.75 |
| 9 | ResNet-34 U-Net | 0.97 / 0.96 | 0.61 / 0.60 | 0.87 / 0.89 | 0.78 / 0.75 | 0.79 / 0.83 | 0.78 / 0.78 |
| 10 | ResNet-34 DeepLabV3+ | 0.96 / 0.94 | 0.60 / 0.62 | 0.89 / 0.90 | 0.77 / 0.74 | 0.79 / 0.82 | 0.78 / 0.77 |
| 11 | ConvNeXt-Tiny classifier | 0.98 / 0.96 | 0.47 / 0.57 | 0.92 / 0.89 | 0.76 / 0.74 | 0.80 / 0.83 | 0.64 / 0.71 |
| 12 | EfficientNet-B4 classifier | 0.98 / 0.95 | 0.39 / 0.47 | 0.91 / 0.88 | 0.71 / 0.72 | 0.79 / 0.81 | 0.67 / 0.70 |
| 13 | YOLOv8s-seg 640 px | 0.97 / 0.93 | 0.54 / 0.52 | 0.81 / 0.86 | 0.72 / 0.70 | 0.73 / 0.80 | 0.81 / 0.71 |
| 14 | YOLOv8s-seg 1024 px (the article's method, retrained) | 0.97 / 0.92 | 0.51 / 0.49 | 0.83 / 0.88 | 0.72 / 0.72 | 0.79 / 0.82 | 0.61 / 0.64 |
| 15 | YOLO11s-seg 1024 px | 0.96 / 0.91 | 0.39 / 0.42 | 0.86 / 0.88 | 0.75 / 0.72 | 0.74 / 0.79 | 0.61 / 0.59 |

## Table D. Error types (detection = fracture missed or invented; location = wrong place; grade = right place, wrong grade)

Ranked by out-of-fold errors, fewest first; bold = fewest.

| Rank | Model | Errors, out of fold | Detection | Location | Grade | Errors, test ensemble | Detection | Location | Grade |
|---|---|---|---|---|---|---|---|---|---|
| 1 | MaskGeo-Net, seed 2026 | **116** | 23 | **33** | 60 | 30 | 7 | 6 | 17 |
| 2 | MaskGeo-Net, seed 4026 | 120 | 26 | 37 | **57** | 27 | 5 | 4 | 18 |
| 3 | ConvNeXt U-Net (backbone) | 121 | 22 | 34 | 65 | 28 | **1** | 7 | 20 |
| 4 | ConvNeXt U-Net, second training | 122 | 24 | 38 | 60 | 31 | 4 | 7 | 20 |
| 5 | SegFormer-B2, seed 2026 | 126 | 27 | 34 | 65 | **25** | 2 | 7 | 16 |
| 6 | MaskGeo-Net, seed 3026 | 128 | **21** | 39 | 68 | 32 | 6 | 6 | 20 |
| 7 | DenseNet-121 classifier | 138 | 32 | 39 | 67 | 30 | 4 | 9 | 17 |
| 8 | SegFormer-B2, seed 3026 | 138 | 29 | 39 | 70 | 27 | 8 | 5 | **14** |
| 9 | ConvNeXt-Tiny classifier | 142 | 31 | 43 | 68 | 32 | 3 | 9 | 20 |
| 10 | ResNet-34 U-Net | 143 | 32 | 38 | 73 | 28 | 5 | 5 | 18 |
| 11 | ResNet-34 DeepLabV3+ | 144 | 41 | 36 | 67 | 29 | 10 | 5 | **14** |
| 12 | EfficientNet-B4 classifier | 159 | 40 | 44 | 75 | 40 | 12 | 8 | 20 |
| 13 | YOLOv8s-seg 1024 px (the article's method, retrained) | 175 | 62 | 37 | 76 | **25** | 6 | **2** | 17 |
| 14 | YOLOv8s-seg 640 px | 181 | 55 | 44 | 82 | 34 | 8 | 5 | 21 |
| 15 | YOLO11s-seg 1024 px | 186 | 65 | 45 | 76 | 31 | 6 | 4 | 21 |

The article's final model on the test set: 29 errors = 8 detection / 6 location / 15 grade.

## Table E. Ablation chain, out of fold, seed 2026 (classification and segmentation metrics)

Build-up order kept; bold = best value of each column.

| Model | AUC | Sensitivity | Specificity | 6-class accuracy | Macro-F1 | Kappa | Balanced accuracy | Garden I-II recall | Dice (all fractures) | Dice (detected) | IoU (all fractures) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1. ConvNeXt-Tiny classifier (no segmentation) | 0.990 | 0.966 | 0.978 | 86.4% | 0.784 | 0.820 | 0.763 | 0.474 | – | – | – |
| 2. + decoder and mask loss = ConvNeXt U-Net (backbone) | 0.995 | 0.972 | **0.992** | 88.4% | 0.825 | 0.847 | 0.804 | 0.544 | 0.777 | **0.799** | 0.658 |
| 3. + region pooling only | **0.996** | 0.978 | 0.986 | 88.3% | 0.820 | 0.846 | 0.801 | 0.544 | 0.772 | 0.790 | 0.652 |
| 4. + region geometry only (no region pooling) | 0.993 | 0.978 | 0.981 | 87.4% | 0.811 | 0.835 | 0.806 | 0.632 | **0.779** | 0.796 | **0.660** |
| 5. + region pooling + region geometry = MaskGeo-Net (proposed, seed 2026) | **0.996** | 0.981 | 0.972 | **88.9%** | **0.838** | **0.854** | **0.825** | **0.684** | 0.777 | 0.792 | 0.657 |
| 6. + location-then-grade hierarchy (extension) | 0.994 | 0.979 | 0.986 | 87.8% | 0.823 | 0.840 | 0.813 | 0.649 | 0.770 | 0.786 | 0.651 |
| 7. + shared grade trunk (extension) | 0.994 | **0.982** | 0.986 | 88.0% | 0.820 | 0.842 | 0.805 | 0.614 | 0.769 | 0.783 | 0.651 |
| 8. + logit adjustment = full first design (extension) | **0.996** | 0.972 | 0.983 | 87.0% | 0.806 | 0.829 | 0.802 | 0.614 | 0.774 | 0.796 | 0.655 |

