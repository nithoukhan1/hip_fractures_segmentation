# Standard metrics of every model

Classification: accuracy, macro precision, macro recall and macro-F1 over the 6 classes, fracture sensitivity and specificity, fracture AUC and the one-vs-rest macro AUC of the 6 classes. Segmentation (fractured femurs): Dice and IoU, where a missed fracture counts 0, and HD95 in pixels of the 1024 × 1536 image (median over the fractures the model calls; the number missed is shown beside it). 95% intervals in brackets: bootstrap over whole x-rays (2000 resamples) for accuracy, macro-F1 and Dice, DeLong for the fracture AUC. Each run uses its own out-of-fold fracture threshold. Script: `scripts/run_standard_metrics.py`.

## Out of fold (1,043 femurs)

### Baselines: classification

| Model | Accuracy | Macro precision | Macro recall | Macro-F1 | Sensitivity | Specificity | Fracture AUC | 6-class AUC |
|---|---|---|---|---|---|---|---|---|
| YOLOv8s-seg (published method, our retraining) | 868/1043 = 0.832 (0.810–0.854) | 0.753 | 0.738 | 0.744 (0.707–0.779) | 0.925 | 0.970 | 0.975 (0.967–0.984) | 0.907 |
| YOLOv8s-seg at 640 px | 862/1043 = 0.826 (0.802–0.848) | 0.745 | 0.765 | 0.751 (0.715–0.783) | 0.935 | 0.970 | 0.975 (0.967–0.984) | 0.921 |
| YOLO11s-seg | 857/1043 = 0.822 (0.798–0.844) | 0.725 | 0.717 | 0.719 (0.678–0.754) | 0.928 | 0.956 | 0.974 (0.964–0.983) | 0.916 |
| DenseNet-121 | 905/1043 = 0.868 (0.846–0.886) | 0.822 | 0.787 | 0.802 (0.766–0.833) | 0.962 | 0.983 | 0.992 (0.987–0.996) | 0.955 |
| EfficientNet-B4 | 884/1043 = 0.848 (0.826–0.868) | 0.780 | 0.740 | 0.755 (0.717–0.789) | 0.954 | 0.975 | 0.990 (0.985–0.995) | 0.959 |
| ConvNeXt-T classifier | 901/1043 = 0.864 (0.843–0.884) | 0.817 | 0.763 | 0.784 (0.746–0.816) | 0.966 | 0.978 | 0.990 (0.985–0.996) | 0.964 |
| ResNet-34 U-Net | 900/1043 = 0.863 (0.841–0.883) | 0.799 | 0.802 | 0.800 (0.766–0.832) | 0.969 | 0.970 | 0.990 (0.984–0.995) | 0.929 |
| ResNet-34 DeepLabV3+ | 899/1043 = 0.862 (0.840–0.882) | 0.803 | 0.798 | 0.800 (0.765–0.830) | 0.959 | 0.964 | 0.990 (0.985–0.995) | 0.951 |
| SegFormer-B2 | 917/1043 = 0.879 (0.858–0.898) | 0.826 | 0.810 | 0.817 (0.784–0.847) | 0.976 | 0.970 | 0.994 (0.990–0.998) | 0.951 |
| ConvNeXt U-Net | 922/1043 = 0.884 (0.864–0.902) | 0.856 | 0.804 | 0.825 (0.793–0.855) | 0.972 | 0.992 | 0.995 (0.991–0.998) | 0.970 |
| ConvNeXt U-Net, second run | 921/1043 = 0.883 (0.862–0.902) | 0.844 | 0.811 | 0.825 (0.791–0.855) | 0.971 | 0.989 | 0.994 (0.991–0.998) | 0.965 |

### Baselines: segmentation

| Model | Dice | IoU | HD95, px: median (IQR) | Fractures missed |
|---|---|---|---|---|
| YOLOv8s-seg (published method, our retraining) | 0.740 (0.722–0.755) | 0.625 | 63 (47–85) | 51 of 680 |
| YOLOv8s-seg at 640 px | 0.746 (0.730–0.762) | 0.630 | 63 (48–80) | 44 of 680 |
| YOLO11s-seg | 0.743 (0.726–0.759) | 0.628 | 63 (47–84) | 49 of 680 |
| ResNet-34 U-Net | 0.748 (0.734–0.762) | 0.626 | 64 (47–89) | 21 of 680 |
| ResNet-34 DeepLabV3+ | 0.749 (0.734–0.763) | 0.629 | 62 (47–86) | 28 of 680 |
| SegFormer-B2 | 0.766 (0.753–0.778) | 0.644 | 62 (47–86) | 16 of 680 |
| ConvNeXt U-Net | 0.777 (0.764–0.789) | 0.658 | 61 (46–82) | 19 of 680 |
| ConvNeXt U-Net, second run | 0.778 (0.765–0.790) | 0.660 | 60 (45–82) | 20 of 680 |

### SLG-Net and its ablation chain: classification

| Model | Accuracy | Macro precision | Macro recall | Macro-F1 | Sensitivity | Specificity | Fracture AUC | 6-class AUC |
|---|---|---|---|---|---|---|---|---|
| Region-pooling model | 921/1043 = 0.883 (0.863–0.901) | 0.846 | 0.801 | 0.820 (0.784–0.850) | 0.978 | 0.986 | 0.996 (0.993–0.998) | 0.968 |
| Geometry model | 927/1043 = 0.889 (0.869–0.907) | 0.855 | 0.825 | 0.838 (0.805–0.866) | 0.981 | 0.972 | 0.996 (0.992–0.999) | 0.964 |
| Hierarchy model | 916/1043 = 0.878 (0.858–0.897) | 0.835 | 0.813 | 0.823 (0.790–0.852) | 0.979 | 0.986 | 0.994 (0.989–0.998) | 0.961 |
| Shared-trunk model | 918/1043 = 0.880 (0.861–0.898) | 0.839 | 0.805 | 0.820 (0.786–0.850) | 0.982 | 0.986 | 0.994 (0.990–0.998) | 0.962 |
| SLG-Net | 907/1043 = 0.870 (0.849–0.889) | 0.810 | 0.802 | 0.806 (0.771–0.836) | 0.972 | 0.983 | 0.996 (0.994–0.999) | 0.960 |

### SLG-Net and its ablation chain: segmentation

| Model | Dice | IoU | HD95, px: median (IQR) | Fractures missed |
|---|---|---|---|---|
| Region-pooling model | 0.772 (0.760–0.785) | 0.652 | 61 (46–84) | 15 of 680 |
| Geometry model | 0.777 (0.765–0.788) | 0.657 | 61 (45–83) | 13 of 680 |
| Hierarchy model | 0.770 (0.756–0.783) | 0.651 | 61 (45–82) | 14 of 680 |
| Shared-trunk model | 0.769 (0.755–0.782) | 0.651 | 61 (45–83) | 12 of 680 |
| SLG-Net | 0.774 (0.761–0.786) | 0.655 | 62 (46–81) | 19 of 680 |

### RefFrac and its variants: classification

| Model | Accuracy | Macro precision | Macro recall | Macro-F1 | Sensitivity | Specificity | Fracture AUC | 6-class AUC |
|---|---|---|---|---|---|---|---|---|
| AASN-style model | 915/1043 = 0.877 (0.856–0.896) | 0.836 | 0.808 | 0.820 (0.784–0.849) | 0.982 | 0.981 | 0.994 (0.989–0.998) | 0.970 |
| Random-reference model | 916/1043 = 0.878 (0.858–0.896) | 0.824 | 0.807 | 0.814 (0.779–0.846) | 0.978 | 0.978 | 0.994 (0.991–0.998) | 0.968 |
| Nearest-reference model | 918/1043 = 0.880 (0.860–0.899) | 0.839 | 0.818 | 0.826 (0.791–0.856) | 0.984 | 0.972 | 0.993 (0.988–0.998) | 0.965 |
| RefFrac | 920/1043 = 0.882 (0.862–0.901) | 0.834 | 0.820 | 0.826 (0.792–0.855) | 0.975 | 0.981 | 0.994 (0.991–0.998) | 0.967 |
| Concatenation model | 925/1043 = 0.887 (0.868–0.905) | 0.857 | 0.808 | 0.827 (0.792–0.859) | 0.974 | 0.992 | 0.996 (0.993–0.999) | 0.969 |
| No-alignment model | 908/1043 = 0.871 (0.850–0.890) | 0.820 | 0.797 | 0.807 (0.774–0.836) | 0.974 | 0.983 | 0.995 (0.991–0.998) | 0.965 |
| Affine-alignment model | 915/1043 = 0.877 (0.857–0.896) | 0.837 | 0.798 | 0.814 (0.780–0.845) | 0.971 | 0.989 | 0.995 (0.991–0.999) | 0.971 |
| Own-hip model | 916/1043 = 0.878 (0.857–0.897) | 0.830 | 0.811 | 0.819 (0.784–0.847) | 0.975 | 0.992 | 0.995 (0.991–0.998) | 0.969 |

### RefFrac and its variants: segmentation

| Model | Dice | IoU | HD95, px: median (IQR) | Fractures missed |
|---|---|---|---|---|
| AASN-style model | 0.781 (0.769–0.792) | 0.661 | 60 (46–82) | 12 of 680 |
| Random-reference model | 0.781 (0.769–0.792) | 0.661 | 61 (46–82) | 15 of 680 |
| Nearest-reference model | 0.775 (0.763–0.788) | 0.657 | 61 (46–81) | 11 of 680 |
| RefFrac | 0.777 (0.764–0.789) | 0.658 | 61 (45–83) | 17 of 680 |
| Concatenation model | 0.780 (0.768–0.792) | 0.662 | 61 (45–81) | 18 of 680 |
| No-alignment model | 0.777 (0.764–0.789) | 0.658 | 60 (45–81) | 18 of 680 |
| Affine-alignment model | 0.776 (0.763–0.788) | 0.656 | 60 (46–85) | 20 of 680 |
| Own-hip model | 0.780 (0.767–0.792) | 0.661 | 60 (45–83) | 17 of 680 |

### New method: classification

| Model | Accuracy | Macro precision | Macro recall | Macro-F1 | Sensitivity | Specificity | Fracture AUC | 6-class AUC |
|---|---|---|---|---|---|---|---|---|
| Segment-and-zoom network | 923/1043 = 0.885 (0.865–0.903) | 0.856 | 0.815 | 0.833 (0.799–0.862) | 0.972 | 0.986 | 0.995 (0.992–0.999) | 0.970 |
| Boundary-Guided Consensus Network | 923/1043 = 0.885 (0.865–0.903) | 0.847 | 0.822 | 0.833 (0.800–0.860) | 0.982 | 0.983 | 0.996 (0.992–0.999) | 0.974 |
| Boundary-Guided Consensus Network, training changes only | 917/1043 = 0.879 (0.858–0.898) | 0.843 | 0.806 | 0.821 (0.785–0.851) | 0.976 | 0.983 | 0.994 (0.990–0.998) | 0.968 |

### New method: segmentation

| Model | Dice | IoU | HD95, px: median (IQR) | Fractures missed |
|---|---|---|---|---|
| Segment-and-zoom network | 0.781 (0.769–0.793) | 0.663 | 59 (45–80) | 19 of 680 |
| Boundary-Guided Consensus Network | 0.781 (0.768–0.793) | 0.664 | 60 (44–81) | 12 of 680 |
| Boundary-Guided Consensus Network, training changes only | 0.776 (0.763–0.789) | 0.659 | 59 (45–80) | 16 of 680 |

### Per class: precision / recall / F1 (out of fold)

| Model | No fracture | Neck Garden I-II | Neck Garden III-IV | Pertroch Evans I-II | Pertroch Evans III-V | Subtrochanteric |
|---|---|---|---|---|---|---|
| YOLOv8s-seg (published method, our retraining) | 0.87 / 0.97 / 0.92 | 0.48 / 0.51 / 0.49 | 0.93 / 0.83 / 0.88 | 0.73 / 0.72 / 0.72 | 0.84 / 0.79 / 0.82 | 0.67 / 0.61 / 0.64 |
| YOLOv8s-seg at 640 px | 0.89 / 0.97 / 0.93 | 0.49 / 0.54 / 0.52 | 0.92 / 0.81 / 0.86 | 0.67 / 0.72 / 0.70 | 0.87 / 0.73 / 0.80 | 0.63 / 0.81 / 0.71 |
| YOLO11s-seg | 0.88 / 0.96 / 0.91 | 0.47 / 0.39 / 0.42 | 0.90 / 0.86 / 0.88 | 0.70 / 0.75 / 0.72 | 0.84 / 0.74 / 0.79 | 0.56 / 0.61 / 0.59 |
| DenseNet-121 | 0.93 / 0.98 / 0.96 | 0.72 / 0.58 / 0.64 | 0.90 / 0.89 / 0.89 | 0.73 / 0.76 / 0.74 | 0.85 / 0.81 / 0.83 | 0.81 / 0.69 / 0.75 |
| EfficientNet-B4 | 0.92 / 0.98 / 0.95 | 0.61 / 0.39 / 0.47 | 0.85 / 0.91 / 0.88 | 0.74 / 0.71 / 0.72 | 0.84 / 0.79 / 0.81 | 0.73 / 0.67 / 0.70 |
| ConvNeXt-T classifier | 0.94 / 0.98 / 0.96 | 0.73 / 0.47 / 0.57 | 0.87 / 0.92 / 0.89 | 0.72 / 0.76 / 0.74 | 0.85 / 0.80 / 0.83 | 0.79 / 0.64 / 0.71 |
| ResNet-34 U-Net | 0.94 / 0.97 / 0.96 | 0.58 / 0.61 / 0.60 | 0.90 / 0.87 / 0.89 | 0.72 / 0.78 / 0.75 | 0.87 / 0.79 / 0.83 | 0.78 / 0.78 / 0.78 |
| ResNet-34 DeepLabV3+ | 0.93 / 0.96 / 0.94 | 0.64 / 0.60 / 0.62 | 0.91 / 0.89 / 0.90 | 0.72 / 0.77 / 0.74 | 0.86 / 0.79 / 0.82 | 0.76 / 0.78 / 0.77 |
| SegFormer-B2 | 0.96 / 0.97 / 0.96 | 0.67 / 0.58 / 0.62 | 0.91 / 0.91 / 0.91 | 0.74 / 0.77 / 0.75 | 0.85 / 0.86 / 0.85 | 0.82 / 0.78 / 0.80 |
| ConvNeXt U-Net | 0.95 / 0.99 / 0.97 | 0.72 / 0.54 / 0.62 | 0.90 / 0.91 / 0.91 | 0.72 / 0.79 / 0.75 | 0.88 / 0.84 / 0.86 | 0.96 / 0.75 / 0.84 |
| ConvNeXt U-Net, second run | 0.95 / 0.99 / 0.97 | 0.74 / 0.61 / 0.67 | 0.92 / 0.92 / 0.92 | 0.72 / 0.77 / 0.74 | 0.87 / 0.82 / 0.85 | 0.87 / 0.75 / 0.81 |
| Region-pooling model | 0.96 / 0.99 / 0.97 | 0.72 / 0.54 / 0.62 | 0.89 / 0.90 / 0.90 | 0.75 / 0.80 / 0.77 | 0.85 / 0.85 / 0.85 | 0.90 / 0.72 / 0.80 |
| Geometry model | 0.96 / 0.97 / 0.97 | 0.71 / 0.68 / 0.70 | 0.91 / 0.91 / 0.91 | 0.77 / 0.81 / 0.79 | 0.85 / 0.85 / 0.85 | 0.93 / 0.72 / 0.81 |
| Hierarchy model | 0.96 / 0.99 / 0.97 | 0.66 / 0.65 / 0.65 | 0.90 / 0.88 / 0.89 | 0.73 / 0.78 / 0.76 | 0.85 / 0.83 / 0.84 | 0.90 / 0.75 / 0.82 |
| Shared-trunk model | 0.97 / 0.99 / 0.98 | 0.70 / 0.61 / 0.65 | 0.91 / 0.90 / 0.90 | 0.73 / 0.76 / 0.75 | 0.83 / 0.84 / 0.84 | 0.90 / 0.72 / 0.80 |
| SLG-Net | 0.95 / 0.98 / 0.97 | 0.66 / 0.61 / 0.64 | 0.91 / 0.88 / 0.89 | 0.72 / 0.78 / 0.75 | 0.85 / 0.80 / 0.82 | 0.77 / 0.75 / 0.76 |
| AASN-style model | 0.97 / 0.98 / 0.97 | 0.72 / 0.58 / 0.64 | 0.89 / 0.92 / 0.90 | 0.71 / 0.81 / 0.76 | 0.86 / 0.79 / 0.82 | 0.88 / 0.78 / 0.82 |
| Random-reference model | 0.96 / 0.98 / 0.97 | 0.64 / 0.61 / 0.62 | 0.91 / 0.89 / 0.90 | 0.73 / 0.80 / 0.76 | 0.87 / 0.83 / 0.85 | 0.84 / 0.72 / 0.78 |
| Nearest-reference model | 0.97 / 0.97 / 0.97 | 0.72 / 0.68 / 0.70 | 0.92 / 0.90 / 0.91 | 0.67 / 0.82 / 0.74 | 0.88 / 0.81 / 0.84 | 0.87 / 0.72 / 0.79 |
| RefFrac | 0.95 / 0.98 / 0.97 | 0.68 / 0.70 / 0.69 | 0.92 / 0.90 / 0.91 | 0.72 / 0.81 / 0.76 | 0.89 / 0.81 / 0.85 | 0.84 / 0.72 / 0.78 |
| Concatenation model | 0.95 / 0.99 / 0.97 | 0.74 / 0.56 / 0.64 | 0.91 / 0.90 / 0.90 | 0.71 / 0.83 / 0.77 | 0.90 / 0.84 / 0.87 | 0.93 / 0.72 / 0.81 |
| No-alignment model | 0.95 / 0.98 / 0.97 | 0.62 / 0.56 / 0.59 | 0.89 / 0.87 / 0.88 | 0.72 / 0.78 / 0.75 | 0.87 / 0.83 / 0.85 | 0.87 / 0.75 / 0.81 |
| Affine-alignment model | 0.95 / 0.99 / 0.97 | 0.68 / 0.56 / 0.62 | 0.91 / 0.91 / 0.91 | 0.71 / 0.81 / 0.76 | 0.88 / 0.80 / 0.84 | 0.90 / 0.72 / 0.80 |
| Own-hip model | 0.95 / 0.99 / 0.97 | 0.68 / 0.63 / 0.65 | 0.91 / 0.88 / 0.89 | 0.72 / 0.80 / 0.76 | 0.88 / 0.81 / 0.84 | 0.84 / 0.75 / 0.79 |
| Segment-and-zoom network | 0.95 / 0.99 / 0.97 | 0.70 / 0.58 / 0.63 | 0.90 / 0.90 / 0.90 | 0.74 / 0.81 / 0.77 | 0.88 / 0.84 / 0.86 | 0.97 / 0.78 / 0.86 |
| Boundary-Guided Consensus Network | 0.97 / 0.98 / 0.98 | 0.71 / 0.61 / 0.66 | 0.90 / 0.91 / 0.91 | 0.71 / 0.79 / 0.75 | 0.88 / 0.82 / 0.85 | 0.91 / 0.81 / 0.85 |
| Boundary-Guided Consensus Network, training changes only | 0.96 / 0.98 / 0.97 | 0.76 / 0.60 / 0.67 | 0.90 / 0.90 / 0.90 | 0.70 / 0.83 / 0.76 | 0.88 / 0.81 / 0.84 | 0.87 / 0.72 / 0.79 |

## Test set (210 femurs, ensemble of the 5 fold models)

### Baselines: classification

| Model | Accuracy | Macro precision | Macro recall | Macro-F1 | Sensitivity | Specificity | Fracture AUC | 6-class AUC |
|---|---|---|---|---|---|---|---|---|
| YOLOv8s-seg (published method, our retraining) | 185/210 = 0.881 (0.836–0.923) | 0.877 | 0.840 | 0.845 (0.780–0.898) | 0.966 | 0.985 | 0.994 (0.988–1.000) | 0.972 |
| YOLOv8s-seg at 640 px | 176/210 = 0.838 (0.783–0.885) | 0.836 | 0.774 | 0.787 (0.707–0.849) | 0.972 | 0.938 | 0.994 (0.988–1.000) | 0.971 |
| YOLO11s-seg | 179/210 = 0.852 (0.803–0.899) | 0.828 | 0.801 | 0.801 (0.729–0.860) | 0.972 | 0.969 | 0.994 (0.987–1.000) | 0.975 |
| DenseNet-121 | 180/210 = 0.857 (0.804–0.906) | 0.871 | 0.744 | 0.760 (0.670–0.832) | 0.986 | 0.969 | 0.999 (0.998–1.000) | 0.985 |
| EfficientNet-B4 | 170/210 = 0.810 (0.755–0.864) | 0.840 | 0.720 | 0.744 (0.658–0.814) | 0.924 | 0.985 | 0.994 (0.987–1.000) | 0.975 |
| ConvNeXt-T classifier | 178/210 = 0.848 (0.796–0.896) | 0.836 | 0.727 | 0.742 (0.651–0.816) | 0.993 | 0.969 | 1.000 (0.999–1.000) | 0.969 |
| ResNet-34 U-Net | 182/210 = 0.867 (0.816–0.908) | 0.897 | 0.771 | 0.799 (0.714–0.863) | 0.966 | 1.000 | 0.999 (0.997–1.000) | 0.957 |
| ResNet-34 DeepLabV3+ | 181/210 = 0.862 (0.812–0.907) | 0.901 | 0.753 | 0.778 (0.696–0.847) | 0.931 | 1.000 | 0.999 (0.998–1.000) | 0.971 |
| SegFormer-B2 | 185/210 = 0.881 (0.834–0.923) | 0.869 | 0.786 | 0.804 (0.721–0.870) | 0.986 | 1.000 | 0.999 (0.997–1.000) | 0.967 |
| ConvNeXt U-Net | 182/210 = 0.867 (0.820–0.912) | 0.897 | 0.757 | 0.779 (0.695–0.849) | 0.993 | 1.000 | 0.999 (0.998–1.000) | 0.977 |
| ConvNeXt U-Net, second run | 179/210 = 0.852 (0.797–0.899) | 0.855 | 0.763 | 0.783 (0.695–0.852) | 1.000 | 0.938 | 1.000 (0.999–1.000) | 0.976 |

### Baselines: segmentation

| Model | Dice | IoU | HD95, px: median (IQR) | Fractures missed |
|---|---|---|---|---|
| YOLOv8s-seg (published method, our retraining) | 0.725 (0.694–0.754) | 0.594 | 68 (54–87) | 5 of 145 |
| YOLOv8s-seg at 640 px | 0.731 (0.699–0.758) | 0.599 | 68 (52–89) | 4 of 145 |
| YOLO11s-seg | 0.730 (0.699–0.756) | 0.599 | 69 (54–84) | 4 of 145 |
| ResNet-34 U-Net | 0.711 (0.678–0.740) | 0.579 | 69 (53–88) | 5 of 145 |
| ResNet-34 DeepLabV3+ | 0.698 (0.661–0.734) | 0.573 | 65 (52–86) | 10 of 145 |
| SegFormer-B2 | 0.737 (0.711–0.760) | 0.604 | 69 (53–88) | 2 of 145 |
| ConvNeXt U-Net | 0.744 (0.718–0.766) | 0.611 | 66 (51–88) | 1 of 145 |
| ConvNeXt U-Net, second run | 0.738 (0.712–0.762) | 0.605 | 65 (52–89) | 0 of 145 |

### SLG-Net and its ablation chain: classification

| Model | Accuracy | Macro precision | Macro recall | Macro-F1 | Sensitivity | Specificity | Fracture AUC | 6-class AUC |
|---|---|---|---|---|---|---|---|---|
| Region-pooling model | 181/210 = 0.862 (0.815–0.906) | 0.867 | 0.769 | 0.785 (0.705–0.847) | 0.993 | 0.954 | 0.999 (0.997–1.000) | 0.977 |
| Geometry model | 180/210 = 0.857 (0.803–0.904) | 0.871 | 0.767 | 0.786 (0.703–0.854) | 0.993 | 0.908 | 0.999 (0.997–1.000) | 0.978 |
| Hierarchy model | 183/210 = 0.871 (0.824–0.914) | 0.865 | 0.781 | 0.800 (0.719–0.866) | 0.993 | 0.969 | 0.999 (0.998–1.000) | 0.987 |
| Shared-trunk model | 183/210 = 0.871 (0.827–0.914) | 0.876 | 0.772 | 0.792 (0.712–0.857) | 0.993 | 0.985 | 1.000 (0.999–1.000) | 0.985 |
| SLG-Net | 186/210 = 0.886 (0.842–0.925) | 0.888 | 0.805 | 0.820 (0.747–0.879) | 0.986 | 0.985 | 0.999 (0.997–1.000) | 0.984 |

### SLG-Net and its ablation chain: segmentation

| Model | Dice | IoU | HD95, px: median (IQR) | Fractures missed |
|---|---|---|---|---|
| Region-pooling model | 0.738 (0.712–0.762) | 0.605 | 68 (53–86) | 1 of 145 |
| Geometry model | 0.734 (0.706–0.760) | 0.603 | 66 (53–87) | 1 of 145 |
| Hierarchy model | 0.732 (0.703–0.759) | 0.602 | 65 (50–86) | 1 of 145 |
| Shared-trunk model | 0.734 (0.705–0.760) | 0.604 | 64 (51–85) | 1 of 145 |
| SLG-Net | 0.737 (0.711–0.761) | 0.605 | 67 (52–83) | 2 of 145 |

### RefFrac and its variants: classification

| Model | Accuracy | Macro precision | Macro recall | Macro-F1 | Sensitivity | Specificity | Fracture AUC | 6-class AUC |
|---|---|---|---|---|---|---|---|---|
| AASN-style model | 181/210 = 0.862 (0.813–0.905) | 0.854 | 0.781 | 0.798 (0.716–0.860) | 0.986 | 0.954 | 0.999 (0.998–1.000) | 0.982 |
| Random-reference model | 182/210 = 0.867 (0.817–0.910) | 0.865 | 0.784 | 0.804 (0.723–0.867) | 0.993 | 0.954 | 0.999 (0.998–1.000) | 0.976 |
| Nearest-reference model | 177/210 = 0.843 (0.793–0.891) | 0.838 | 0.751 | 0.765 (0.679–0.835) | 1.000 | 0.938 | 0.999 (0.998–1.000) | 0.981 |
| RefFrac | 180/210 = 0.857 (0.807–0.902) | 0.866 | 0.760 | 0.779 (0.696–0.844) | 0.986 | 0.985 | 1.000 (0.999–1.000) | 0.975 |
| Concatenation model | 178/210 = 0.848 (0.798–0.894) | 0.846 | 0.729 | 0.741 (0.657–0.811) | 0.986 | 0.985 | 0.999 (0.997–1.000) | 0.976 |
| No-alignment model | 180/210 = 0.857 (0.807–0.902) | 0.866 | 0.771 | 0.788 (0.707–0.851) | 0.986 | 0.969 | 0.999 (0.997–1.000) | 0.981 |
| Affine-alignment model | 181/210 = 0.862 (0.811–0.909) | 0.854 | 0.778 | 0.792 (0.718–0.858) | 0.986 | 0.954 | 0.998 (0.996–1.000) | 0.984 |
| Own-hip model | 182/210 = 0.867 (0.818–0.910) | 0.880 | 0.776 | 0.796 (0.715–0.862) | 0.986 | 0.985 | 0.999 (0.997–1.000) | 0.979 |

### RefFrac and its variants: segmentation

| Model | Dice | IoU | HD95, px: median (IQR) | Fractures missed |
|---|---|---|---|---|
| AASN-style model | 0.738 (0.712–0.760) | 0.604 | 68 (53–89) | 2 of 145 |
| Random-reference model | 0.741 (0.716–0.763) | 0.608 | 68 (51–87) | 1 of 145 |
| Nearest-reference model | 0.742 (0.717–0.764) | 0.609 | 66 (53–86) | 0 of 145 |
| RefFrac | 0.739 (0.713–0.763) | 0.607 | 66 (53–86) | 2 of 145 |
| Concatenation model | 0.740 (0.715–0.763) | 0.607 | 66 (53–86) | 2 of 145 |
| No-alignment model | 0.741 (0.716–0.764) | 0.608 | 64 (53–88) | 2 of 145 |
| Affine-alignment model | 0.742 (0.717–0.765) | 0.610 | 66 (52–87) | 2 of 145 |
| Own-hip model | 0.741 (0.716–0.764) | 0.608 | 66 (52–83) | 2 of 145 |

### New method: classification

| Model | Accuracy | Macro precision | Macro recall | Macro-F1 | Sensitivity | Specificity | Fracture AUC | 6-class AUC |
|---|---|---|---|---|---|---|---|---|
| Segment-and-zoom network | 178/210 = 0.848 (0.794–0.895) | 0.883 | 0.742 | 0.764 (0.676–0.835) | 0.986 | 0.985 | 0.999 (0.998–1.000) | 0.977 |
| Boundary-Guided Consensus Network | 179/210 = 0.852 (0.803–0.897) | 0.866 | 0.751 | 0.768 (0.680–0.835) | 1.000 | 0.954 | 0.999 (0.998–1.000) | 0.982 |
| Boundary-Guided Consensus Network, training changes only | 182/210 = 0.867 (0.818–0.910) | 0.876 | 0.765 | 0.787 (0.702–0.852) | 0.993 | 0.985 | 1.000 (0.999–1.000) | 0.979 |

### New method: segmentation

| Model | Dice | IoU | HD95, px: median (IQR) | Fractures missed |
|---|---|---|---|---|
| Segment-and-zoom network | 0.743 (0.719–0.766) | 0.611 | 66 (52–82) | 2 of 145 |
| Boundary-Guided Consensus Network | 0.728 (0.698–0.756) | 0.599 | 66 (52–87) | 0 of 145 |
| Boundary-Guided Consensus Network, training changes only | 0.746 (0.721–0.768) | 0.614 | 65 (51–87) | 1 of 145 |

### Per class: precision / recall / F1 (test set)

| Model | No fracture | Neck Garden I-II | Neck Garden III-IV | Pertroch Evans I-II | Pertroch Evans III-V | Subtrochanteric |
|---|---|---|---|---|---|---|
| YOLOv8s-seg (published method, our retraining) | 0.93 / 0.98 / 0.96 | 0.80 / 0.50 / 0.62 | 0.85 / 0.98 / 0.91 | 0.77 / 0.97 / 0.86 | 1.00 / 0.69 / 0.82 | 0.92 / 0.92 / 0.92 |
| YOLOv8s-seg at 640 px | 0.94 / 0.94 / 0.94 | 0.64 / 0.56 / 0.60 | 0.85 / 0.98 / 0.91 | 0.68 / 0.94 / 0.79 | 0.90 / 0.64 / 0.75 | 1.00 / 0.58 / 0.74 |
| YOLO11s-seg | 0.94 / 0.97 / 0.95 | 0.70 / 0.44 / 0.54 | 0.82 / 0.98 / 0.89 | 0.75 / 0.97 / 0.85 | 0.93 / 0.62 / 0.74 | 0.83 / 0.83 / 0.83 |
| DenseNet-121 | 0.97 / 0.97 / 0.97 | 1.00 / 0.25 / 0.40 | 0.77 / 0.98 / 0.86 | 0.79 / 0.91 / 0.85 | 0.84 / 0.86 / 0.85 | 0.86 / 0.50 / 0.63 |
| EfficientNet-B4 | 0.85 / 0.98 / 0.91 | 1.00 / 0.31 / 0.48 | 0.80 / 0.95 / 0.87 | 0.75 / 0.62 / 0.68 | 0.75 / 0.79 / 0.77 | 0.89 / 0.67 / 0.76 |
| ConvNeXt-T classifier | 0.98 / 0.97 / 0.98 | 0.67 / 0.25 / 0.36 | 0.76 / 1.00 / 0.86 | 0.78 / 0.94 / 0.85 | 0.82 / 0.79 / 0.80 | 1.00 / 0.42 / 0.59 |
| ResNet-34 U-Net | 0.93 / 1.00 / 0.96 | 1.00 / 0.38 / 0.55 | 0.84 / 1.00 / 0.91 | 0.77 / 0.88 / 0.82 | 0.85 / 0.79 / 0.81 | 1.00 / 0.58 / 0.74 |
| ResNet-34 DeepLabV3+ | 0.87 / 1.00 / 0.93 | 1.00 / 0.25 / 0.40 | 0.85 / 1.00 / 0.92 | 0.83 / 0.85 / 0.84 | 0.85 / 0.83 / 0.84 | 1.00 / 0.58 / 0.74 |
| SegFormer-B2 | 0.97 / 1.00 / 0.98 | 0.86 / 0.38 / 0.52 | 0.82 / 0.98 / 0.89 | 0.82 / 0.97 / 0.89 | 0.87 / 0.81 / 0.84 | 0.88 / 0.58 / 0.70 |
| ConvNeXt U-Net | 0.98 / 1.00 / 0.99 | 1.00 / 0.31 / 0.48 | 0.79 / 1.00 / 0.88 | 0.77 / 0.97 / 0.86 | 0.84 / 0.76 / 0.80 | 1.00 / 0.50 / 0.67 |
| ConvNeXt U-Net, second run | 1.00 / 0.94 / 0.97 | 0.78 / 0.44 / 0.56 | 0.79 / 1.00 / 0.88 | 0.74 / 0.94 / 0.83 | 0.82 / 0.76 / 0.79 | 1.00 / 0.50 / 0.67 |
| Region-pooling model | 0.98 / 0.95 / 0.97 | 0.80 / 0.25 / 0.38 | 0.75 / 1.00 / 0.85 | 0.82 / 0.91 / 0.86 | 0.85 / 0.83 / 0.84 | 1.00 / 0.67 / 0.80 |
| Geometry model | 0.98 / 0.91 / 0.94 | 0.83 / 0.31 / 0.45 | 0.73 / 1.00 / 0.85 | 0.82 / 0.94 / 0.88 | 0.86 / 0.86 / 0.86 | 1.00 / 0.58 / 0.74 |
| Hierarchy model | 0.98 / 0.97 / 0.98 | 0.75 / 0.38 / 0.50 | 0.80 / 1.00 / 0.89 | 0.79 / 0.97 / 0.87 | 0.87 / 0.79 / 0.82 | 1.00 / 0.58 / 0.74 |
| Shared-trunk model | 0.98 / 0.98 / 0.98 | 0.83 / 0.31 / 0.45 | 0.79 / 1.00 / 0.88 | 0.80 / 0.94 / 0.86 | 0.85 / 0.81 / 0.83 | 1.00 / 0.58 / 0.74 |
| SLG-Net | 0.97 / 0.98 / 0.98 | 0.83 / 0.31 / 0.45 | 0.80 / 1.00 / 0.89 | 0.82 / 0.97 / 0.89 | 0.89 / 0.81 / 0.85 | 1.00 / 0.75 / 0.86 |
| AASN-style model | 0.97 / 0.95 / 0.96 | 0.70 / 0.44 / 0.54 | 0.84 / 1.00 / 0.91 | 0.73 / 0.97 / 0.84 | 0.89 / 0.74 / 0.81 | 1.00 / 0.58 / 0.74 |
| Random-reference model | 0.98 / 0.95 / 0.97 | 0.78 / 0.44 / 0.56 | 0.80 / 1.00 / 0.89 | 0.78 / 0.94 / 0.85 | 0.85 / 0.79 / 0.81 | 1.00 / 0.58 / 0.74 |
| Nearest-reference model | 1.00 / 0.94 / 0.97 | 0.67 / 0.38 / 0.48 | 0.77 / 1.00 / 0.87 | 0.71 / 1.00 / 0.83 | 0.88 / 0.69 / 0.77 | 1.00 / 0.50 / 0.67 |
| RefFrac | 0.97 / 0.98 / 0.98 | 0.83 / 0.31 / 0.45 | 0.79 / 1.00 / 0.88 | 0.74 / 0.94 / 0.83 | 0.86 / 0.74 / 0.79 | 1.00 / 0.58 / 0.74 |
| Concatenation model | 0.97 / 0.98 / 0.98 | 0.75 / 0.19 / 0.30 | 0.77 / 1.00 / 0.87 | 0.76 / 0.94 / 0.84 | 0.82 / 0.76 / 0.79 | 1.00 / 0.50 / 0.67 |
| No-alignment model | 0.97 / 0.97 / 0.97 | 0.83 / 0.31 / 0.45 | 0.80 / 1.00 / 0.89 | 0.73 / 0.94 / 0.82 | 0.86 / 0.74 / 0.79 | 1.00 / 0.67 / 0.80 |
| Affine-alignment model | 0.97 / 0.95 / 0.96 | 0.71 / 0.31 / 0.43 | 0.80 / 1.00 / 0.89 | 0.75 / 0.97 / 0.85 | 0.89 / 0.76 / 0.82 | 1.00 / 0.67 / 0.80 |
| Own-hip model | 0.97 / 0.98 / 0.98 | 0.86 / 0.38 / 0.52 | 0.82 / 1.00 / 0.90 | 0.72 / 1.00 / 0.84 | 0.91 / 0.71 / 0.80 | 1.00 / 0.58 / 0.74 |
| Segment-and-zoom network | 0.97 / 0.98 / 0.98 | 1.00 / 0.31 / 0.48 | 0.79 / 1.00 / 0.88 | 0.73 / 0.94 / 0.82 | 0.81 / 0.71 / 0.76 | 1.00 / 0.50 / 0.67 |
| Boundary-Guided Consensus Network | 1.00 / 0.95 / 0.98 | 0.83 / 0.31 / 0.45 | 0.75 / 1.00 / 0.85 | 0.76 / 1.00 / 0.86 | 0.86 / 0.74 / 0.79 | 1.00 / 0.50 / 0.67 |
| Boundary-Guided Consensus Network, training changes only | 0.98 / 0.98 / 0.98 | 0.86 / 0.38 / 0.52 | 0.80 / 1.00 / 0.89 | 0.77 / 0.97 / 0.86 | 0.84 / 0.76 / 0.80 | 1.00 / 0.50 / 0.67 |

## Confusion matrices

Rows = true class, columns = predicted class, in the order No fracture, Neck Garden I-II, Neck Garden III-IV, Pertroch Evans I-II, Pertroch Evans III-V, Subtrochanteric. All matrices are in `standard_metrics.json`.

**ConvNeXt U-Net, out of fold**

| True \ predicted | No fracture | Neck Garden I-II | Neck Garden III-IV | Pertroch Evans I-II | Pertroch Evans III-V | Subtrochanteric |
|---|---|---|---|---|---|---|
| No fracture | 360 | 0 | 3 | 0 | 0 | 0 |
| Neck Garden I-II | 6 | 31 | 13 | 7 | 0 | 0 |
| Neck Garden III-IV | 5 | 10 | 231 | 8 | 0 | 0 |
| Pertroch Evans I-II | 6 | 1 | 4 | 106 | 17 | 0 |
| Pertroch Evans III-V | 0 | 1 | 5 | 25 | 167 | 1 |
| Subtrochanteric | 2 | 0 | 0 | 2 | 5 | 27 |

**ConvNeXt U-Net, test set**

| True \ predicted | No fracture | Neck Garden I-II | Neck Garden III-IV | Pertroch Evans I-II | Pertroch Evans III-V | Subtrochanteric |
|---|---|---|---|---|---|---|
| No fracture | 65 | 0 | 0 | 0 | 0 | 0 |
| Neck Garden I-II | 1 | 5 | 10 | 0 | 0 | 0 |
| Neck Garden III-IV | 0 | 0 | 41 | 0 | 0 | 0 |
| Pertroch Evans I-II | 0 | 0 | 0 | 33 | 1 | 0 |
| Pertroch Evans III-V | 0 | 0 | 1 | 9 | 32 | 0 |
| Subtrochanteric | 0 | 0 | 0 | 1 | 5 | 6 |

**YOLOv8s-seg (published method, our retraining), out of fold**

| True \ predicted | No fracture | Neck Garden I-II | Neck Garden III-IV | Pertroch Evans I-II | Pertroch Evans III-V | Subtrochanteric |
|---|---|---|---|---|---|---|
| No fracture | 352 | 7 | 2 | 0 | 1 | 1 |
| Neck Garden I-II | 15 | 29 | 10 | 3 | 0 | 0 |
| Neck Garden III-IV | 13 | 21 | 211 | 8 | 1 | 0 |
| Pertroch Evans I-II | 11 | 3 | 1 | 96 | 21 | 2 |
| Pertroch Evans III-V | 5 | 1 | 3 | 24 | 158 | 8 |
| Subtrochanteric | 7 | 0 | 0 | 0 | 7 | 22 |

**YOLOv8s-seg (published method, our retraining), test set**

| True \ predicted | No fracture | Neck Garden I-II | Neck Garden III-IV | Pertroch Evans I-II | Pertroch Evans III-V | Subtrochanteric |
|---|---|---|---|---|---|---|
| No fracture | 64 | 1 | 0 | 0 | 0 | 0 |
| Neck Garden I-II | 2 | 8 | 6 | 0 | 0 | 0 |
| Neck Garden III-IV | 0 | 1 | 40 | 0 | 0 | 0 |
| Pertroch Evans I-II | 1 | 0 | 0 | 33 | 0 | 0 |
| Pertroch Evans III-V | 1 | 0 | 1 | 10 | 29 | 1 |
| Subtrochanteric | 1 | 0 | 0 | 0 | 0 | 11 |

