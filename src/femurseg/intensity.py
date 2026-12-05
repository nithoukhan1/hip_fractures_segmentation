"""Causality-inspired intensity augmentation (Ouyang et al., IEEE TMI 2023): global intensity non-linear augmentation
with random shallow convolution networks (GIN) and interventional pseudo-correlation augmentation with a smooth random
mixing map (IPA). Used by the Fracture-Aware Multi-Task YOLO (Analysis/15, module 5) and the Weak-Spot-Targeted Fracture
Network (Analysis/16, module 5). Plain PyTorch, no Ultralytics."""
from __future__ import annotations

import random

import torch
import torch.nn.functional as F

AUG_PROB = 0.5              # probability of the intensity augmentation per training image
GIN_LAYERS = 4
GIN_CHANNELS = 2
IPA_GRID = 4


def _gin(x1):
    """One random shallow conv net (Ouyang et al.): x1 (1, 1, H, W) -> same shape, rescaled to x1's norm."""
    h, c_in = x1, 1
    for layer in range(GIN_LAYERS):
        c_out = 1 if layer == GIN_LAYERS - 1 else GIN_CHANNELS
        k = random.choice((1, 3))
        w = torch.randn(c_out, c_in, k, k, device=x1.device)
        b = torch.randn(c_out, device=x1.device)
        h = F.conv2d(h, w, b, padding=k // 2)
        if layer < GIN_LAYERS - 1:
            h = F.leaky_relu(h, 0.2)
        c_in = c_out
    return h / (h.norm() + 1e-6) * x1.norm()


def intensity_augment(img, p: float = AUG_PROB):
    """Module 5 on a batch in [0, 1] (B, 3, H, W): per image with probability p, either a random-net view blended with
    the original by a uniform weight, or two random-net views blended through a smooth random map. Works on the grey
    image and copies it to the three channels; the result is rescaled to the input's range."""
    out = img.clone()
    with torch.autocast(device_type=img.device.type, enabled=False):
        for i in range(img.shape[0]):
            if random.random() >= p:
                continue
            x = img[i:i + 1].float().mean(1, keepdim=True)
            if random.random() < 0.5:
                alpha = random.random()
                y = alpha * _gin(x) + (1 - alpha) * x
            else:
                m = F.interpolate(torch.rand(1, 1, IPA_GRID, IPA_GRID, device=img.device), size=x.shape[-2:],
                                  mode="bilinear", align_corners=True)
                y = m * _gin(x) + (1 - m) * _gin(x)
            lo, hi = x.min(), x.max()
            y = (y - y.min()) / (y.max() - y.min() + 1e-6) * (hi - lo) + lo
            out[i] = y.expand(-1, 3, -1, -1)[0].to(img.dtype)
    return out
