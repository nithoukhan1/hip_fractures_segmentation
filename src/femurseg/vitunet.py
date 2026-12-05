"""RAD-DINO U-Net (Analysis/17 section 9.3): a radiograph foundation encoder (ViT-B/14, DINOv2-trained on chest
x-rays, Hugging Face ``microsoft/rad-dino``, MIT licence) with a U-Net-style decoder, a fracture mask and a 6-class
head, trained with the ConvNeXt U-Net's loss and decision rule.

Network, for an input of H x W (768 x 512 in the run):
  1. the ImageNet-normalised input is mapped to RAD-DINO's own normalisation (mean .5307, standard deviation .2583)
     and resized to the nearest multiple of 14 (756 x 504 -> a 54 x 36 grid of patch tokens);
  2. the ViT's blocks 3, 6, 9 and 12 (of 12) are reshaped to feature maps and made into a pyramid: x4 and x2 by
     transposed convolutions, x1 by a 1 x 1 convolution, x1/2 by a strided convolution (as in ViTDet / UNETR);
  3. a U-Net decoder fuses the pyramid top-down (256, 128, 64, 32 channels), then joins a small two-layer stem on the
     image at half resolution (fine edges that 14 x 14 patches lose), and a 1 x 1 head gives the mask logit, resized
     to H x W;
  4. the class head reads block 12: the CLS token and the mean of the patch tokens, LayerNorm, dropout, linear (6).
The encoder's parameters carry ``backbone_lr_scale`` (0.25): nets.param_groups gives them a quarter of the learning
rate. Output: {"seg": (B, 1, H, W), "cls": (B, 6)} like the ConvNeXt U-Net, so its loss and decision rule apply.

``vit:rad-dino`` is the model of the run; ``vit:tiny`` is a small random ViT of the same design for the tests (no
download). Without pretrained weights the full model is built from RAD-DINO's config (no download), so saved weights
load offline (scripts/eval_fracatlas.py).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

HF_IDS = {"rad-dino": "microsoft/rad-dino"}
RAD_DINO_CONFIG = dict(hidden_size=768, num_hidden_layers=12, num_attention_heads=12, mlp_ratio=4, patch_size=14,
                       image_size=518, qkv_bias=True, layerscale_value=1.0, layer_norm_eps=1e-6, use_swiglu_ffn=False,
                       hidden_act="gelu", apply_layernorm=True)
TINY_CONFIG = dict(hidden_size=48, num_hidden_layers=4, num_attention_heads=2, mlp_ratio=2, patch_size=14,
                   image_size=518, qkv_bias=True, layerscale_value=1.0, layer_norm_eps=1e-6, use_swiglu_ffn=False,
                   hidden_act="gelu", apply_layernorm=True)
RAD_DINO_MEAN, RAD_DINO_STD = 0.5307, 0.2583
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
DROP_PATH = 0.1
BACKBONE_LR_SCALE = 0.25
DECODER_CHANNELS = (256, 128, 64, 32)
STEM_CHANNELS = 32


def conv_block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UpBlock(nn.Module):
    """Up-sample the coarser map to the size of the skip, concatenate, two 3 x 3 convolutions."""

    def __init__(self, cin: int, cskip: int, cout: int):
        super().__init__()
        self.conv = conv_block(cin + cskip, cout)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class ViTUNet(nn.Module):
    def __init__(self, name: str = "rad-dino", pretrained: bool = True, drop_rate: float = 0.2):
        super().__init__()
        from transformers import Dinov2Config, Dinov2Model

        if name == "tiny":
            cfg = Dinov2Config(**TINY_CONFIG, drop_path_rate=DROP_PATH)
            self.vit = Dinov2Model(cfg)
        elif name in HF_IDS:
            if pretrained:
                self.vit = Dinov2Model.from_pretrained(HF_IDS[name], drop_path_rate=DROP_PATH)
            else:
                self.vit = Dinov2Model(Dinov2Config(**RAD_DINO_CONFIG, drop_path_rate=DROP_PATH))
        else:
            raise ValueError(f"vit:{name}: choose from {', '.join(list(HF_IDS) + ['tiny'])}")
        c = self.vit.config.hidden_size
        n = self.vit.config.num_hidden_layers
        self.patch = self.vit.config.patch_size
        self.taps = [n // 4, n // 2, 3 * n // 4, n]  # blocks 3, 6, 9, 12 (hidden_states[0] = embeddings)
        p1, p2, p3, p4 = c // 8, c // 4, c // 2, c   # pyramid channels (96, 192, 384, 768 for ViT-B)
        self.pyr1 = nn.Sequential(nn.ConvTranspose2d(c, p2, 2, 2), nn.BatchNorm2d(p2), nn.GELU(),
                                  nn.ConvTranspose2d(p2, p1, 2, 2))
        self.pyr2 = nn.ConvTranspose2d(c, p2, 2, 2)
        self.pyr3 = nn.Conv2d(c, p3, 1)
        self.pyr4 = nn.Conv2d(c, p4, 3, stride=2, padding=1)
        d1, d2, d3, d4 = DECODER_CHANNELS
        self.up3 = UpBlock(p4, p3, d1)
        self.up2 = UpBlock(d1, p2, d2)
        self.up1 = UpBlock(d2, p1, d3)
        self.stem = nn.Sequential(nn.Conv2d(3, STEM_CHANNELS, 3, stride=2, padding=1, bias=False),
                                  nn.BatchNorm2d(STEM_CHANNELS), nn.ReLU(inplace=True),
                                  nn.Conv2d(STEM_CHANNELS, STEM_CHANNELS, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(STEM_CHANNELS), nn.ReLU(inplace=True))
        self.up0 = UpBlock(d3, STEM_CHANNELS, d4)
        self.seg_head = nn.Conv2d(d4, 1, 1)
        self.cls_norm = nn.LayerNorm(2 * c)
        self.cls_drop = nn.Dropout(drop_rate)
        self.fc = nn.Linear(2 * c, 6)
        self.backbone_lr_scale = BACKBONE_LR_SCALE
        im_mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        im_std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        self.register_buffer("im_mean", im_mean, persistent=False)
        self.register_buffer("im_std", im_std, persistent=False)

    def backbone_parameters(self):
        return self.vit.parameters()

    def forward(self, x):
        h, w = x.shape[-2:]
        raw = x * self.im_std.to(x.dtype) + self.im_mean.to(x.dtype)          # back to [0, 1]
        v = (raw - RAD_DINO_MEAN) / RAD_DINO_STD
        hp, wp = max(1, round(h / self.patch)) * self.patch, max(1, round(w / self.patch)) * self.patch
        v = F.interpolate(v, size=(hp, wp), mode="bilinear", align_corners=False) if (hp, wp) != (h, w) else v
        v = v.to(next(self.vit.parameters()).dtype)
        out = self.vit(pixel_values=v, output_hidden_states=True)
        gh, gw = hp // self.patch, wp // self.patch
        maps = []
        for t in self.taps:
            tok = out.hidden_states[t][:, 1:, :]                               # drop the CLS token
            maps.append(tok.transpose(1, 2).reshape(tok.shape[0], -1, gh, gw))
        f1, f2, f3, f4 = self.pyr1(maps[0]), self.pyr2(maps[1]), self.pyr3(maps[2]), self.pyr4(maps[3])
        d = self.up3(f4, f3)
        d = self.up2(d, f2)
        d = self.up1(d, f1)
        d = self.up0(d, self.stem(x))
        seg = F.interpolate(self.seg_head(d), size=(h, w), mode="bilinear", align_corners=False)
        last = out.last_hidden_state                                           # after the final LayerNorm
        feat = torch.cat([last[:, 0], last[:, 1:].mean(dim=1)], dim=1)
        cls = self.fc(self.cls_drop(self.cls_norm(feat.to(self.cls_norm.weight.dtype))))
        return {"seg": seg, "cls": cls}


def build_vitunet(name: str, pretrained: bool = True, drop_rate: float = 0.2) -> ViTUNet:
    return ViTUNet(name, pretrained=pretrained, drop_rate=drop_rate)
