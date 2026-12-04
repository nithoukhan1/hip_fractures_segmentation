"""Fracture-Aware Multi-Task YOLO (Analysis/15 section 9): YOLOv8s-seg plus five modules, each aimed at a gap
measured in the YOLO gap check (Analysis/15 section 1).

  1. Fracture presence head: one "fracture present" logit per image from the neck features.
  2. Location-then-grade head with deformable sampling: a 3x3 deformable conv, an attention map trained against the
     outline, attention-weighted pooling, then location (neck / pertrochanteric / subtrochanteric) and the grade
     within the location (low / high; subtrochanteric has none).
  3. Critical-region attention: x + gamma * CBAM(x) on the three neck outputs that feed the YOLO head (gamma = 0 at
     the start, so training starts from the article's model).
  4. Finer prototypes: the prototype maps are upsampled x2 (to 1/2 of the input) and refined by a residual conv whose
     last layer starts at zero; the mask loss adds a soft Dice term inside the box.
  5. Causality-inspired intensity augmentation (Ouyang et al., IEEE TMI 2023): random shallow conv nets, and two such
     views blended through a smooth random map.

Every setting is fixed in Analysis/15 section 9.1 before any run; nothing here is tuned on the data.

Variants (for the ablations, only if the full method passes): ``full``, ``nohead`` (modules 1+2 off),
``noattn`` (module 3 off), ``noproto`` (module 4 off), ``noaug`` (module 5 off).
"""
from __future__ import annotations

import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.models.yolo.segment import SegmentationTrainer
from ultralytics.nn.modules import Conv
from ultralytics.nn.modules.block import Proto
from ultralytics.nn.modules.conv import CBAM
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils.loss import v8SegmentationLoss
from ultralytics.utils.ops import crop_mask

VARIANTS = ("full", "nohead", "noattn", "noproto", "noaug")

# Fixed settings (Analysis/15 section 9.1).
HEAD_CHANNELS = 128
HEAD_LOSS_WEIGHT = 1.0      # presence + location + grade
ATTN_LOSS_WEIGHT = 1.0      # attention map against the outline
DICE_WEIGHT = 1.0           # soft Dice term added to the mask loss, per fracture
AUG_PROB = 0.5              # probability of the intensity augmentation per training image
GIN_LAYERS = 4
GIN_CHANNELS = 2
IPA_GRID = 4
SCORE_MIX = 0.5             # weight of the head in the fracture score and the per-class score

# YOLO class id -> location (0 neck, 1 pertrochanteric, 2 subtrochanteric) and grade (0 low, 1 high, -1 none).
YOLO_LOCATION = (0, 0, 1, 1, 2)
YOLO_GRADE = (0, 1, 0, 1, -1)


def modules_on(variant: str) -> dict:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; choose from {VARIANTS}")
    return {"head": variant != "nohead", "attn": variant != "noattn", "proto": variant != "noproto",
            "aug": variant != "noaug"}


# --------------------------------------------------------------------------------------------- modules


class ResidualCBAM(nn.Module):
    """Module 3: x + gamma * CBAM(x), gamma learned and zero at the start."""

    def __init__(self, c: int):
        super().__init__()
        self.cbam = CBAM(c)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return x + self.gamma.to(x.dtype) * self.cbam(x)


class ProtoHR(Proto):
    """Module 4: Ultralytics' Proto (same layer names, so the COCO weights load), then x2 bilinear upsampling and a
    residual 3x3 refinement whose last conv starts at zero (so it starts as plain upsampling)."""

    def __init__(self, c1: int, c_: int = 256, c2: int = 32):
        super().__init__(c1, c_, c2)
        self.refine = nn.Sequential(Conv(c2, c2, 3), nn.Conv2d(c2, c2, 3, padding=1))
        nn.init.zeros_(self.refine[1].weight)
        nn.init.zeros_(self.refine[1].bias)

    def forward(self, x):
        p = F.interpolate(super().forward(x), scale_factor=2.0, mode="bilinear", align_corners=False)
        return p + self.refine(p)


class FractureHead(nn.Module):
    """Modules 1 and 2: presence logit, attention map and location-then-grade logits."""

    def __init__(self, c_fine: int, c_deep: int, c: int = HEAD_CHANNELS):
        super().__init__()
        self.proj_fine = Conv(c_fine, c, 1)
        self.proj_deep = Conv(c_deep, c, 1)
        self.offset = nn.Conv2d(c, 18, 3, padding=1)      # 2 x 3 x 3 offsets; zero = plain 3x3 conv
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        self.dcn_weight = nn.Parameter(torch.empty(c, c, 3, 3))
        nn.init.kaiming_uniform_(self.dcn_weight, a=5 ** 0.5)
        self.dcn_bias = nn.Parameter(torch.zeros(c))
        self.bn = nn.BatchNorm2d(c)
        self.attn = nn.Conv2d(c, 1, 1)
        self.presence = nn.Linear(2 * c, 1)
        self.cls = nn.Sequential(nn.Linear(c, c), nn.SiLU(), nn.Linear(c, 5))  # 3 location + neck grade + per grade

    def features(self, fine, deep):
        f = self.proj_fine(fine) + F.interpolate(self.proj_deep(deep), size=fine.shape[-2:], mode="nearest")
        dt = f.dtype
        with torch.autocast(device_type=f.device.type, enabled=False):  # deformable conv in float32 in every mode
            f32 = f.float()
            off = F.conv2d(f32, self.offset.weight.float(), self.offset.bias.float(), padding=1)
            g = deform_conv3x3(f32, off, self.dcn_weight.float(), self.dcn_bias.float())
        return F.silu(self.bn(g.to(dt)))

    def forward(self, fine, deep):
        f = self.features(fine, deep)
        a = self.attn(f)                                                   # (B, 1, H, W) logits
        pooled = torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1)
        presence = self.presence(pooled).squeeze(1)                        # (B,)
        cls_img = self.cls(attention_pool(f, torch.sigmoid(a)[:, 0]))      # (B, 5), pooled over the whole image
        return {"f": f, "attn": a, "presence": presence, "cls": cls_img}


_TAPS = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]


def deform_conv3x3(x, offset, weight, bias):
    """3x3 deformable convolution (stride 1, zero padding) in plain PyTorch with bilinear sampling.
    offset (B, 18, H, W) holds (dy, dx) per tap, taps in row-major order (torchvision's layout). With zero offsets it
    equals F.conv2d(x, weight, bias, padding=1). Written with grid_sample because torchvision's CPU kernel crashes
    under Ultralytics' deterministic mode."""
    B, C, H, W = x.shape
    ys = torch.arange(H, device=x.device, dtype=x.dtype).view(1, H, 1)
    xs = torch.arange(W, device=x.device, dtype=x.dtype).view(1, 1, W)
    cols = []
    for k, (dy, dx) in enumerate(_TAPS):
        py = ys + dy + offset[:, 2 * k]
        px = xs + dx + offset[:, 2 * k + 1]
        grid = torch.stack([2 * px / max(W - 1, 1) - 1, 2 * py / max(H - 1, 1) - 1], -1)
        cols.append(F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=True))
    cols = torch.cat(cols, 1)                                        # (B, 9C, H, W), tap-major
    w = weight.permute(0, 2, 3, 1).reshape(weight.shape[0], 9 * C, 1, 1)
    return F.conv2d(cols, w, bias)


def attention_pool(f, w):
    """Average of f (B or N, C, H, W) weighted by w (same leading dim, H, W). Summed in float32, returned in f's dtype
    (the following Linear layers hold f's dtype too, for example half precision in Ultralytics' final validation)."""
    w = w.float()
    return (torch.einsum("nchw,nhw->nc", f.float(), w) / (w.sum((1, 2))[:, None] + 1e-6)).to(f.dtype)


def hierarchy_probs(cls_logits):
    """(N, 5) logits -> (N, 5) probabilities of the YOLO classes (neck low, neck high, per low, per high, sub)."""
    loc = torch.softmax(cls_logits[:, :3].float(), 1)
    gn, gp = torch.sigmoid(cls_logits[:, 3].float()), torch.sigmoid(cls_logits[:, 4].float())
    return torch.stack([loc[:, 0] * (1 - gn), loc[:, 0] * gn, loc[:, 1] * (1 - gp), loc[:, 1] * gp, loc[:, 2]], 1)


# ----------------------------------------------------------------------------------------------- model


class FracYOLOSeg(SegmentationModel):
    """YOLOv8-seg with the five modules. Same layer names as Ultralytics' model, so the COCO weights load."""

    def __init__(self, cfg="yolov8s-seg.yaml", ch=3, nc=None, verbose=True, variant: str = "full"):
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        self.frac_variant = variant
        on = modules_on(variant)
        head = self.model[-1]
        self.frac_idx = list(head.f)
        chans = [head.cv2[i][0].conv.in_channels for i in range(len(self.frac_idx))]
        self.frac_attn = nn.ModuleDict({str(i): ResidualCBAM(c) for i, c in zip(self.frac_idx, chans)}) if on["attn"] else None
        if on["proto"]:
            old = head.proto
            head.proto = ProtoHR(old.cv1.conv.in_channels, old.cv1.conv.out_channels, old.cv3.conv.out_channels)
        self.frac_head = FractureHead(chans[0], chans[-1]) if on["head"] else None
        self._frac_out = None

    def __getstate__(self):  # never pickle or deep-copy the last forward's outputs
        state = super().__getstate__() if hasattr(super(), "__getstate__") else self.__dict__.copy()
        state = dict(state)
        state["_frac_out"] = None
        return state

    def _predict_once(self, x, profile=False, embed=None):
        if embed or not hasattr(self, "frac_variant"):  # plain pass while Ultralytics builds the model (strides)
            return super()._predict_once(x, profile, embed)
        y = []
        last = len(self.model) - 1
        for m in self.model:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            if m.i == last and self.frac_head is not None:
                self._frac_out = self.frac_head(x[0], x[-1])  # x = the three neck outputs (after module 3)
            x = m(x)
            if self.frac_attn is not None and str(m.i) in self.frac_attn:
                x = self.frac_attn[str(m.i)](x)
            y.append(x if m.i in self.save else None)
        return x

    def init_criterion(self):
        return FracSegLoss(self, dice=self.frac_variant != "noproto")

    def loss(self, batch, preds=None):
        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()
        if preds is None:
            preds = self.forward(batch["img"])
        loss, items = self.criterion(preds, batch)
        if self.frac_head is not None and self._frac_out is not None:
            aux, aux_items = head_losses(self._frac_out, batch, self.frac_head)
            loss = torch.cat([loss, aux * batch["img"].shape[0]])
            items = {**items, **aux_items}
        self._frac_out = None
        return loss, items

    def head_outputs(self):
        """Probabilities of the last forward pass: fracture probability (B,) and the 5 class probabilities (B, 5)."""
        o = self._frac_out
        if o is None:
            return None
        return torch.sigmoid(o["presence"].float()), hierarchy_probs(o["cls"])


# ------------------------------------------------------------------------------------------------ losses


def box_masks(xywh, h, w):
    """Normalised xywh boxes (N, 4) -> (N, h, w) masks of the feature cells inside each box."""
    ys = (torch.arange(h, device=xywh.device, dtype=torch.float32) + 0.5) / h
    xs = (torch.arange(w, device=xywh.device, dtype=torch.float32) + 0.5) / w
    x0, x1 = xywh[:, 0] - xywh[:, 2] / 2, xywh[:, 0] + xywh[:, 2] / 2
    y0, y1 = xywh[:, 1] - xywh[:, 3] / 2, xywh[:, 1] + xywh[:, 3] / 2
    inx = (xs[None] >= x0[:, None]) & (xs[None] <= x1[:, None])
    iny = (ys[None] >= y0[:, None]) & (ys[None] <= y1[:, None])
    m = (iny[:, :, None] & inx[:, None, :]).float()
    # a box thinner than one cell still covers its centre cell
    cx = (xywh[:, 0] * w).long().clamp(0, w - 1)
    cy = (xywh[:, 1] * h).long().clamp(0, h - 1)
    m[torch.arange(len(m)), cy, cx] = 1.0
    return m


def head_losses(out, batch, head):
    """Presence BCE + location CE + grade BCE (weight HEAD_LOSS_WEIGHT) and attention BCE (ATTN_LOSS_WEIGHT)."""
    f, a, presence = out["f"], out["attn"], out["presence"]
    B, _, H, W = f.shape
    dev = f.device
    bidx = batch["batch_idx"].view(-1).long().to(dev)
    cls = batch["cls"].view(-1).long().to(dev)
    # presence target: the image holds at least one outline (correct under mosaic)
    tgt = torch.zeros(B, device=dev)
    if len(bidx):
        tgt[bidx] = 1.0
    l_pres = F.binary_cross_entropy_with_logits(presence.float(), tgt)
    # attention target: share of each feature cell covered by an outline
    masks = batch["masks"].to(dev).float()
    if masks.dim() == 4:
        masks = masks[:, 0]
    fg = (masks > 0).float()
    if fg.shape[0] != B:  # overlap_mask=False: one mask per instance -> merge per image
        merged = torch.zeros(B, *fg.shape[-2:], device=dev)
        merged.index_put_((bidx,), fg, accumulate=True)
        fg = merged.clamp(max=1)
    fg = F.adaptive_avg_pool2d(fg[:, None], (H, W))
    l_attn = F.binary_cross_entropy_with_logits(a.float(), fg)
    # one pooled vector per outlined fracture: attention limited to its box
    if len(bidx):
        w = torch.sigmoid(a.float())[bidx, 0] * box_masks(batch["bboxes"].to(dev).float(), H, W)
        logits = head.cls(attention_pool(f[bidx], w))
        loc = torch.tensor(YOLO_LOCATION, device=dev)[cls]
        grade = torch.tensor(YOLO_GRADE, device=dev)[cls]
        l_loc = F.cross_entropy(logits[:, :3].float(), loc)
        graded = grade >= 0
        if graded.any():
            g_logit = torch.where(loc == 0, logits[:, 3], logits[:, 4]).float()
            l_grade = F.binary_cross_entropy_with_logits(g_logit[graded], grade[graded].float())
        else:
            l_grade = logits.sum() * 0
    else:  # keep every parameter in the graph (multi-GPU safety)
        l_loc = l_grade = out["cls"].sum() * 0 + f.sum() * 0
    l_head = HEAD_LOSS_WEIGHT * (l_pres + l_loc + l_grade)
    l_att = ATTN_LOSS_WEIGHT * l_attn
    vec = torch.stack([l_head, l_att])
    return vec, {"head_loss": l_head.detach(), "attn_loss": l_att.detach()}


class FracSegLoss(v8SegmentationLoss):
    """Ultralytics' segmentation loss plus a soft Dice term per fracture inside its box (module 4)."""

    def __init__(self, model, dice: bool = True, **kw):
        super().__init__(model, **kw)
        self.use_dice = dice

    def calculate_segmentation_loss(self, *args, **kwargs):
        self.single_mask_loss = self._mask_loss_dice if self.use_dice else v8SegmentationLoss.single_mask_loss
        return super().calculate_segmentation_loss(*args, **kwargs)

    @staticmethod
    def _mask_loss_dice(gt_mask, pred, proto, xyxy, area):
        pred_mask = torch.einsum("in,nhw->ihw", pred, proto)
        bce = F.binary_cross_entropy_with_logits(pred_mask, gt_mask, reduction="none")
        base = (crop_mask(bce, xyxy).mean(dim=(1, 2)) / area).sum()
        box = crop_mask(torch.ones_like(pred_mask, dtype=torch.float32), xyxy)  # crop_mask works in place
        p = torch.sigmoid(pred_mask.float()) * box
        g = gt_mask.float() * box
        inter = (p * g).sum((1, 2))
        dice = 1 - (2 * inter + 1) / (p.sum((1, 2)) + g.sum((1, 2)) + 1)
        return base + DICE_WEIGHT * dice.sum()


# ------------------------------------------------------------------------------------------ augmentation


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


# ----------------------------------------------------------------------------------------------- trainer


def make_trainer(variant: str = "full"):
    """A SegmentationTrainer subclass that builds FracYOLOSeg (with the given variant) and applies module 5."""
    on = modules_on(variant)

    class FracTrainer(SegmentationTrainer):
        frac_variant = variant

        def get_model(self, cfg=None, weights=None, verbose=True):
            from ultralytics.utils import RANK
            model = self.set_model_names_for_load(
                FracYOLOSeg(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1,
                            variant=variant))
            if weights:
                model.load(weights)
            return model

        def preprocess_batch(self, batch):
            batch = super().preprocess_batch(batch)
            if on["aug"]:
                batch["img"] = intensity_augment(batch["img"])
            return batch

    return FracTrainer
