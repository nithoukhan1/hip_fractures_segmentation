"""Weak-Spot-Targeted Fracture Network (Analysis/16, settings fixed in section 9.3 before any code).

The ConvNeXt U-Net, unchanged in its encoder, decoder and mask loss, with one module per weak spot found in the 28
earlier runs (Analysis/16 sections 1-3):

  Module 1, geometry-grounded location: the whole-femur member decides from the global context, the 1/16 and 1/32
     encoder features pooled inside the predicted mask (times the mask confidence) and the 8 geometry numbers of the
     mask (SLG-Net's region-and-geometry head, src/femurseg/slg.py; variant "nogeom" drops the geometry).
  Module 2, fracture-zoom grading: the zoom member decides from a WINDOW x WINDOW crop of the full-resolution image
     around the predicted fracture (src/femurseg/zoomnet.py: centre, teacher forcing, jitter), through a second
     encoder of the same timm model, plus the crop centre. Variant "nozoom" has no zoom member.
  Module 3, disagreement-aware grade targets: for a fractured femur with a grade (neck, pertrochanteric), SMOOTH of the
     target moves to the other grade of the same location; location and the other classes stay hard. Variant
     "nosmooth" uses hard targets.
  Module 4, two-view equal averaging: 6-class probabilities = 0.5 x whole-femur member + 0.5 x zoom member, fixed
     weights; each member has its own cross-entropy (weight 1). "cls" holds the log of the averaged probabilities, so
     softmax(cls) gives them back (as SLG-Net's chain rule does).
  Module 5, evidence-gated decision and intensity augmentation: fracture score = sqrt(p_image x A / (A + A50)), with
     p_image = 1 - P(no fracture), A = pixels of the predicted mask (probability >= 0.5) at the input size and A50 =
     the median released fracture area of the fold's training femurs at the input size (set by the training script,
     saved with the weights). Training images get the causality-inspired intensity augmentation (femurseg.intensity)
     with probability AUG_PROB. Variant "nogate" uses score = p_image and no augmentation.

Input: the femur at full resolution (B, 3, H, W) = 1536 x 1024; the U-Net sees it averaged down by 2 (as in
segment-and-zoom). Outputs: "seg" (B, 1, H, W) mask logits at the input size, "cls" (B, 6) log-probabilities of the
averaged decision, "cls_whole" and "cls_zoom" (B, 6) the members' logits, "geom" (B, 8), "centre" (B, 2) crop centre
(y, x) in input pixels, "area" (B,) predicted mask pixels at the input size, "a50" (scalar).
"""
from __future__ import annotations

from .slg import EMPTY_MASS_REF, N_GEOM, REF_PIXELS, TOPK_REF, geometry, mask_confidence, region_pool
from .zoomnet import JITTER, TOPK_HALF, WINDOW, ZOOM_INPUT, clamp_centre, crop, mask_centre

VARIANTS: dict[str, dict[str, bool]] = {
    "full": {"geom": True, "zoom": True, "smooth": True, "gate": True},
    "nogeom": {"geom": False, "zoom": True, "smooth": True, "gate": True},
    "nozoom": {"geom": True, "zoom": False, "smooth": True, "gate": True},
    "nosmooth": {"geom": True, "zoom": True, "smooth": False, "gate": True},
    "nogate": {"geom": True, "zoom": True, "smooth": True, "gate": False},
}
SMOOTH = 0.1         # Module 3: share of the target moved to the other grade of the same location
MEMBER_WEIGHT = 0.5  # Module 4: fixed weight of each member
SIBLING = {1: 2, 2: 1, 3: 4, 4: 3}  # Garden I-II <-> III-IV, Evans I-II <-> III-V


def parse_variant(variant: str) -> dict[str, bool]:
    if variant not in VARIANTS:
        raise ValueError(f"unknown Weak-Spot-Targeted Fracture Network variant '{variant}'; "
                         f"expected one of {', '.join(VARIANTS)}")
    return dict(VARIANTS[variant])


def soft_targets(y, smooth: float):
    """(B,) cls6 -> (B, 6) targets: one-hot, except graded fractures, which give ``smooth`` to the sibling grade."""
    import torch

    t = torch.nn.functional.one_hot(y, 6).float()
    if smooth > 0:
        sib = torch.tensor([-1, 2, 1, 4, 3, -1], device=y.device)[y]
        graded = sib >= 0
        if graded.any():
            rows = graded.nonzero()[:, 0]
            t[rows, y[rows]] = 1.0 - smooth
            t[rows, sib[rows]] = smooth
    return t


def gated_score(p_image, area, a50):
    """Module 5: sqrt(p_image x A / (A + A50)), all tensors, float32."""
    e = area.float() / (area.float() + float(a50))
    return (p_image.float().clamp_min(0) * e).sqrt()


def build_wstnet(arch: str, variant: str, pretrained: bool = True, drop_rate: float = 0.2, window: int = WINDOW,
                 zoom_input: int = ZOOM_INPUT, jitter: int = JITTER):
    """Create the network on the timm model ``arch`` (downloads ImageNet weights when ``pretrained``)."""
    import segmentation_models_pytorch as smp
    import timm
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    cfg = parse_variant(variant)

    class WSTNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.variant, self.cfg = variant, dict(cfg)
            self.window, self.zoom_input, self.jitter = window, zoom_input, jitter
            self.unet = smp.Unet(encoder_name=f"tu-{arch}", encoder_weights="imagenet" if pretrained else None,
                                 in_channels=3, classes=1)
            head = getattr(timm.create_model(arch, pretrained=pretrained, num_classes=6, drop_rate=drop_rate),
                           "head", None)
            if head is None or not hasattr(head, "norm") or not hasattr(head, "global_pool"):
                raise ValueError(f"wst:{arch}: the timm model has no pooled, normalised classifier head")
            self.ctx_pool, self.ctx_norm = head.global_pool, head.norm
            chans = self.unet.encoder.out_channels
            self.level = {16: len(chans) - 2, 32: len(chans) - 1}
            self.region_norm = nn.ModuleDict({str(s): nn.LayerNorm(chans[self.level[s]]) for s in (16, 32)})
            d_g = 64 if cfg["geom"] else 0
            if cfg["geom"]:
                self.geom_embed = nn.Sequential(nn.Linear(N_GEOM, d_g), nn.GELU())
            self.drop = nn.Dropout(drop_rate)
            self.fc_whole = nn.Linear(chans[-1] + chans[self.level[16]] + chans[self.level[32]] + d_g, 6)
            if cfg["zoom"]:
                self.zoom = timm.create_model(arch, pretrained=pretrained, num_classes=0)  # pooled + LayerNorm
                self.fc_zoom = nn.Linear(self.zoom.num_features + 2, 6)
            # Module 5: median training fracture area at the input size (set per fold before training; saved)
            self.register_buffer("a50", torch.tensor(1.0))

        def forward(self, x, gt=None, tf_prob: float = 0.0):
            """x (B, 3, H, W) at full resolution; gt (B, 1, H, W) released mask in {0, 1} at the input size
            (training: teacher forcing with probability tf_prob per femur; tf_prob >= 1: the oracle test)."""
            h, w = x.shape[-2:]
            half = F.avg_pool2d(x, 2)
            feats = self.unet.encoder(half)
            seg_half = self.unet.segmentation_head(self.unet.decoder(feats))
            seg = F.interpolate(seg_half, size=(h, w), mode="bilinear", align_corners=False)
            out = {"seg": seg}
            with torch.autocast(device_type=x.device.type, enabled=False):
                m = torch.sigmoid(seg_half.float())
                m_head = m
                use = None
                if gt is not None and tf_prob > 0:
                    g_half = F.avg_pool2d(gt.float(), 2)
                    has = gt.flatten(1).sum(1) > 0
                    use = has if tf_prob >= 1 else has & (torch.rand(has.shape[0], device=x.device) < tf_prob)
                    m_head = torch.where(use[:, None, None, None], g_half, m)
                # the heads run in their parameters' dtype (float32 normally; float16 if the whole model is halved)
                dt = self.fc_whole.weight.dtype
                npix = m_head.shape[-2] * m_head.shape[-1]
                q = mask_confidence(m_head, max(1, round(TOPK_REF * npix / REF_PIXELS)))
                c = self.ctx_norm(self.ctx_pool(feats[-1].to(dt))).flatten(1)
                r = torch.cat([q[:, None].to(dt) * self.region_norm[str(s)](
                    region_pool(feats[self.level[s]], m_head).to(dt)) for s in (16, 32)], dim=1)
                parts = [c, r]
                g = geometry(m_head, q, EMPTY_MASS_REF * npix / REF_PIXELS)
                out["geom"] = g
                if self.cfg["geom"]:
                    parts.append(self.geom_embed(g.to(dt)))
                l_whole = self.fc_whole(self.drop(torch.cat(parts, dim=1))).float()
                out["cls_whole"] = l_whole
                out["area"] = (torch.sigmoid(seg.float()) >= 0.5).flatten(1).sum(1).float()
                out["a50"] = self.a50
                if not self.cfg["zoom"]:
                    out["cls"] = F.log_softmax(l_whole, dim=1)
                    return out
                centre = mask_centre(m.detach(), TOPK_HALF) * 2               # half-size pixels -> input pixels
                if use is not None and use.any():
                    centre = torch.where(use[:, None], mask_centre(gt.float(), 1), centre)
                if self.training and self.jitter > 0:
                    centre = centre + (torch.rand_like(centre) * 2 - 1) * self.jitter
                centre = clamp_centre(centre, (h, w), self.window)
                out["centre"] = centre
            z = self.zoom(crop(x, centre, self.window, self.zoom_input))
            with torch.autocast(device_type=x.device.type, enabled=False):
                dt = self.fc_zoom.weight.dtype
                pos = torch.stack([centre[:, 0] / h, centre[:, 1] / w], dim=1)
                l_zoom = self.fc_zoom(self.drop(torch.cat([z.to(dt), pos.to(dt)], dim=1))).float()
                out["cls_zoom"] = l_zoom
                p = MEMBER_WEIGHT * torch.softmax(l_whole, 1) + (1 - MEMBER_WEIGHT) * torch.softmax(l_zoom, 1)
                out["cls"] = torch.log(p.clamp_min(1e-12))
            return out

    return WSTNet()


def make_wst_loss(variant: str, seg_weight: float = 1.0):
    """(outputs, mask (B, H, W) long, cls6 (B,) long) -> (total, {part: value}): each member's cross-entropy against
    the (Module 3) targets, weight 1 each, plus the ConvNeXt U-Net's mask loss (binary cross-entropy + Dice)."""
    import torch.nn.functional as F
    from segmentation_models_pytorch.losses import DiceLoss

    cfg = parse_variant(variant)
    dice_bin = DiceLoss(mode="binary", from_logits=True)
    smooth = SMOOTH if cfg["smooth"] else 0.0

    def loss(out: dict, mask, y):
        t = soft_targets(y, smooth)
        seg = out["seg"].float()
        target = (mask > 0).float().unsqueeze(1)
        parts = {"ce_whole": F.cross_entropy(out["cls_whole"].float(), t)}
        if "cls_zoom" in out:
            parts["ce_zoom"] = F.cross_entropy(out["cls_zoom"].float(), t)
        parts["seg_bce"] = F.binary_cross_entropy_with_logits(seg, target)
        parts["seg_dice"] = dice_bin(seg, target)
        total = (parts["ce_whole"] + parts.get("ce_zoom", 0.0)
                 + seg_weight * (parts["seg_bce"] + parts["seg_dice"]))
        return total, {k: float(v.detach()) for k, v in parts.items()}

    return loss


def postprocess_wst(variant: str, out: dict) -> dict:
    """Per-image decision values: conf (B, 5), score (B,), top_cls6 (B,), fmap (B, H, W), centre, and the members'
    own probabilities (for the secondary "whole-femur member only" and "zoom member only" results)."""
    import torch

    cfg = parse_variant(variant)
    p = torch.softmax(out["cls"].float(), dim=1)
    p_image = 1.0 - p[:, 0]
    score = gated_score(p_image, out["area"], out["a50"]) if cfg["gate"] else p_image
    share = p[:, 1:] / p[:, 1:].sum(1, keepdim=True).clamp_min(1e-12)
    res = {"conf": score[:, None] * share, "score": score, "top_cls6": share.argmax(1) + 1,
           "fmap": torch.sigmoid(out["seg"].float()[:, 0]), "p_image": p_image, "area": out["area"]}
    if "centre" in out:
        res["centre"] = out["centre"]
    for name in ("cls_whole", "cls_zoom"):
        if name in out:
            res["p_" + name[4:]] = torch.softmax(out[name].float(), dim=1)
    return res


def a50_from_masks(masks) -> float:
    """Median fracture area (pixels > 0) of the given masks (iterable of 2-D arrays at the input size); femurs without
    a fracture are skipped. At least 1."""
    import numpy as np

    areas = [int((np.asarray(mk) > 0).sum()) for mk in masks]
    areas = [a for a in areas if a > 0]
    return float(max(1.0, np.median(areas))) if areas else 1.0
