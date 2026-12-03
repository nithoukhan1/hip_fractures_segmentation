"""Boundary-Guided Consensus Network (Analysis/13 sections 11-12): the ConvNeXt U-Net with border-aware decoding and
training targets that treat the single-reader outline as uncertain near its border.

Why (measured on HUSJA-UA, Analysis/13 section 3): 80% of the Dice the ConvNeXt U-Net loses is about where the
fracture region ends (its border and extent), the one twice-annotated training image agrees only to Dice .82, and
retraining the same network changes a femur's Dice by .079 SD. Training outlines were drawn by one radiologist each;
the test outlines were reviewed by a committee (base article, "Reference standard").

Network (``--net bgc:<timm model>:<variant>``): the ConvNeXt U-Net of nets.build_net (m0) - same smp U-Net, same
encoder, decoder blocks, mask head and 6-class head - with optional parts. Every added part starts as the identity
(zero-initialised gates and offsets), so at step 0 the network computes exactly the ConvNeXt U-Net.

  freq  Frequency-aware skip fusion (after Chen et al., FreqFusion, IEEE TPAMI 2024), in the three decoder steps that
        have a skip connection (1/16, 1/8, 1/4). A compressed copy of [upsampled coarse features, skip features]
        predicts, per pixel, (a) a 3 x 3 low-pass kernel (softmax) that smooths the upsampled coarse features inside
        the region, (b) a 2-pixel-scale offset that resamples them toward consistent neighbours, and (c) a 3 x 3
        kernel whose complement (identity - kernel) is a high-pass filter that restores border detail from the skip
        features. Learnable gates (initialised 0) blend each part in. This is our compact re-implementation of the
        three FreqFusion components (no CARAFE or mmcv operators), so it runs in plain PyTorch.
  edge  Edge-guided attention with a boundary head at four decoder levels (1/16, 1/8, 1/4, 1/2), after ET-Net
        (Zhang et al., MICCAI 2019) and MEGANet (Bui et al., WACV 2024). Each level predicts its own mask (deep
        supervision) and its own border; a spatial gate from [border, mask, reverse mask, image Laplacian] and a
        channel gate re-weight the level's features (residual, gates initialised to the identity).
  sdm   A signed-distance head on the final decoder features (Xue et al., AAAI 2020) and a full-resolution boundary
        head; the mask also gets the Boundary Difference over Union loss (Sun et al., MICCAI 2023).

Training (see make_bgc_loss and ConsensusTargets): with ``consensus`` the mask target is soft within BAND px of the
drawn border (after Islam and Glocker, IPMI 2021); a running-average teacher (mean teacher, decay EMA_DECAY) is kept,
and from ONSET of training on, border-band pixels the teacher confidently contradicts take the teacher's value (after
Liu et al., ADELE, CVPR 2022 and Yao et al., ICLR 2023); the student's masks at full and 0.75 scale must agree. With
``couple`` (the new part) the boundary and distance targets are built from the corrected target, and their losses
are weighted by the teacher's certainty in the band. At test time the teacher is the model (its weights are saved).

Variants (fixed before any run; Analysis/13 section 12.6):
  full      freq + edge + sdm + consensus + couple      the proposed method (Stage A run 1)
  train     sdm + consensus + couple                    Methods 1 and 2 only, the training changes (Stage A run 2)
  arch      freq + edge + sdm                           architecture only (Stage B ablation)
  nofreq    edge + sdm + consensus + couple             (Stage B ablation)
  noedge    freq + sdm + consensus + couple             (Stage B ablation)
  nocouple  freq + edge + sdm + consensus               border heads learn the raw drawn border (Stage B ablation)

Outputs (dict): "seg" (B, 1, H, W) mask logits and "cls" (B, 6) as the ConvNeXt U-Net, so nets.postprocess treats it
like the ConvNeXt U-Net; plus "bnd" (B, 1, H, W) border logits and "sdm" (B, 1, H, W) signed distance in [-1, 1]
(sdm), "aux_seg"/"aux_bnd" lists of logits at the decoder levels (edge).
"""
from __future__ import annotations

VARIANTS = {
    "full": dict(freq=True, edge=True, sdm=True, consensus=True, couple=True),
    "train": dict(freq=False, edge=False, sdm=True, consensus=True, couple=True),
    "arch": dict(freq=True, edge=True, sdm=True, consensus=False, couple=False),
    "nofreq": dict(freq=False, edge=True, sdm=True, consensus=True, couple=True),
    "noedge": dict(freq=True, edge=False, sdm=True, consensus=True, couple=True),
    "nocouple": dict(freq=True, edge=True, sdm=True, consensus=True, couple=False),
}

# fixed settings (published defaults or chosen before any run; pixels at the 768 x 512 input)
BAND = 12           # soft-target half-width around the drawn border (spatially varying label smoothing)
TAU = 4.0           # softness inside the band: target = sigmoid(-signed distance / TAU)
SDM_CLIP = 32       # signed-distance target clipped at +-SDM_CLIP px and scaled to [-1, 1]
EDGE_HALF = 2       # border target = pixels within EDGE_HALF px of the border
EMA_DECAY = 0.995   # teacher decay per optimizer step (about 3,100 steps in 60 epochs; ~4 epochs behind)
ONSET = 0.4         # share of training after which the teacher corrects border pixels (early-learning point)
CONF_HI = 0.8       # teacher probability above which a band pixel becomes fracture (below 1 - CONF_HI: background)
CONS_SCALE = 0.75   # second scale for the consistency loss
W_AUX_SEG = 0.5     # deep supervision of the level masks
W_BND = 0.5         # border heads (full resolution and levels)
W_SDM = 1.0         # signed-distance head
W_BDOU = 0.5        # Boundary DoU loss on the mask
W_CONS = 1.0        # cross-scale consistency
EDGE_LEVELS = 4     # decoder blocks 0..3 get edge-guided attention (1/16, 1/8, 1/4, 1/2)
FREQ_LEVELS = 3     # decoder blocks 0..2 have a skip connection


def settings() -> dict:
    """The fixed settings, for the run's records."""
    return {"band": BAND, "tau": TAU, "sdm_clip": SDM_CLIP, "edge_half": EDGE_HALF, "ema_decay": EMA_DECAY,
            "onset": ONSET, "conf_hi": CONF_HI, "cons_scale": CONS_SCALE, "w_aux_seg": W_AUX_SEG, "w_bnd": W_BND,
            "w_sdm": W_SDM, "w_bdou": W_BDOU, "w_cons": W_CONS, "edge_levels": EDGE_LEVELS,
            "freq_levels": FREQ_LEVELS}


def parse_variant(name: str) -> dict:
    if name not in VARIANTS:
        raise ValueError(f"Boundary-Guided Consensus Network variant must be one of {', '.join(VARIANTS)}")
    return dict(VARIANTS[name])


# ------------------------------------------------------------------------------------------- distance helpers


def _dilate(x, step: int):
    """One dilation of a (B, 1, H, W) {0, 1} map: 3 x 3 square on odd steps, 4-neighbour cross on even steps
    (alternating gives the octagonal distance, a close approximation of the Euclidean one)."""
    import torch.nn.functional as F

    if step % 2 == 1:
        return F.max_pool2d(x, 3, stride=1, padding=1)
    p = F.pad(x, (1, 1, 1, 1))
    return torch_max(x, p[..., :-2, 1:-1], p[..., 2:, 1:-1], p[..., 1:-1, :-2], p[..., 1:-1, 2:])


def torch_max(*ts):
    out = ts[0]
    for t in ts[1:]:
        out = out.maximum(t)
    return out


def signed_distance(mask, cap: int):
    """mask (B, 1, H, W) {0, 1} float -> signed distance in pixels to the border, capped at +-cap: negative inside,
    positive outside, +-0.5 for the pixels next to the border. A femur without a fracture gets +cap everywhere.
    Computed on the mask's device by repeated dilation (octagonal metric)."""
    import torch

    m = (mask > 0.5).float()
    out_d = torch.full_like(m, float(cap))
    in_d = torch.full_like(m, float(cap))
    grow, shrink = m, 1.0 - m
    for s in range(1, cap + 1):
        grow = _dilate(grow, s)        # pixels within s of the region
        shrink = _dilate(shrink, s)    # pixels within s of the background
        out_d = torch.where((grow > 0) & (out_d >= cap) & (m == 0), torch.full_like(m, s - 0.5), out_d)
        in_d = torch.where((shrink > 0) & (in_d >= cap) & (m == 1), torch.full_like(m, s - 0.5), in_d)
    sd = torch.where(m > 0, -in_d, out_d)
    empty = m.flatten(1).sum(1) == 0
    if empty.any():
        sd[empty] = float(cap)
    return sd


def soft_target(sd, band: int = BAND, tau: float = TAU):
    """Signed distance -> soft mask target: sigmoid(-sd / tau) inside the band |sd| <= band, hard outside it."""
    import torch

    t = torch.sigmoid(-sd / tau)
    return torch.where(sd.abs() <= band, t, (sd < 0).float())


def edge_target(sd, half: int = EDGE_HALF):
    return (sd.abs() <= half).float()


# --------------------------------------------------------------------------------------------- the network


def build_bgcnet(arch: str, variant: str, pretrained: bool = True, drop_rate: float = 0.2):
    """The ConvNeXt U-Net (nets.build_net, m0) with the parts of ``variant`` (VARIANTS)."""
    import segmentation_models_pytorch as smp
    import timm
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    cfg = parse_variant(variant)

    def apply_kernel(x, k):
        """x (B, C, H, W), k (B, 9, H, W) per-pixel 3 x 3 weights -> (B, C, H, W)."""
        b, c, h, w = x.shape
        cols = F.unfold(x, 3, padding=1).view(b, c, 9, h, w)
        return (cols * k.unsqueeze(1)).sum(2)

    class FreqFusion(nn.Module):
        """Frequency-aware fusion of the upsampled coarse features ``up`` and the skip features ``skip``."""

        def __init__(self, c_up: int, c_skip: int, mid: int = 64):
            super().__init__()
            self.comp = nn.Sequential(nn.Conv2d(c_up + c_skip, mid, 1, bias=False), nn.BatchNorm2d(mid),
                                      nn.ReLU(inplace=True))
            self.low = nn.Conv2d(mid, 9, 3, padding=1)
            self.high = nn.Conv2d(mid, 9, 3, padding=1)
            self.offset = nn.Conv2d(mid, 2, 3, padding=1)
            for m in (self.low, self.high, self.offset):
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)
            self.g_low = nn.Parameter(torch.zeros(1))
            self.g_high = nn.Parameter(torch.zeros(1))

        def forward(self, up, skip):
            z = self.comp(torch.cat([up, skip], dim=1))
            k_low = torch.softmax(self.low(z).float(), dim=1).to(up.dtype)
            low = apply_kernel(up, k_low)
            # offset: up to 2 pixels, resampling the smoothed coarse features toward consistent neighbours
            b, _, h, w = up.shape
            off = torch.tanh(self.offset(z).float()) * 2.0
            ys = torch.linspace(-1 + 1 / h, 1 - 1 / h, h, device=up.device)
            xs = torch.linspace(-1 + 1 / w, 1 - 1 / w, w, device=up.device)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            grid = torch.stack([gx, gy], dim=-1).unsqueeze(0).expand(b, h, w, 2)
            grid = grid + torch.stack([off[:, 1] * 2 / w, off[:, 0] * 2 / h], dim=-1)
            low = F.grid_sample(low.float(), grid, mode="bilinear", padding_mode="border",
                                align_corners=False).to(up.dtype)
            up = up + self.g_low.to(up.dtype) * (low - up)
            k_high = torch.softmax(self.high(z).float(), dim=1).to(skip.dtype)
            high = skip - apply_kernel(skip, k_high)            # identity minus a low-pass kernel = high-pass
            skip = skip + self.g_high.to(skip.dtype) * high
            return up, skip

    class EdgeAttention(nn.Module):
        """Edge-guided attention at one decoder level: level mask, level border, spatial and channel gates."""

        def __init__(self, c: int):
            super().__init__()
            self.mask = nn.Conv2d(c, 1, 1)
            self.border = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c),
                                        nn.ReLU(inplace=True), nn.Conv2d(c, 1, 1))
            self.spatial = nn.Sequential(nn.Conv2d(4, 16, 3, padding=1), nn.ReLU(inplace=True),
                                         nn.Conv2d(16, 1, 3, padding=1))
            r = max(4, c // 8)
            self.channel = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, r, 1), nn.ReLU(inplace=True),
                                         nn.Conv2d(r, c, 1))
            for m in (self.spatial[-1], self.channel[-1]):
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)

        def forward(self, f, lap):
            s = self.mask(f)
            b = self.border(f)
            ps, pb = torch.sigmoid(s), torch.sigmoid(b)
            g = torch.tanh(self.spatial(torch.cat([pb, ps, 1 - ps, lap.to(f.dtype)], dim=1)))
            f = f * (1 + g)
            f = f * (1 + torch.tanh(self.channel(f)))
            return f, s, b

    class BGCNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.cfg = cfg
            self.unet = smp.Unet(encoder_name=f"tu-{arch}", encoder_weights="imagenet" if pretrained else None,
                                 in_channels=3, classes=1)
            head = getattr(timm.create_model(arch, pretrained=pretrained, num_classes=6, drop_rate=drop_rate),
                           "head", None)
            if head is None or not hasattr(head, "global_pool"):
                raise ValueError(f"bgc:{arch}: the timm model has no pooled classifier head")
            self.unet.classification_head = head
            enc = self.unet.encoder.out_channels                      # e.g. [3, 0, 96, 192, 384, 768]
            blocks = self.unet.decoder.blocks
            self.block_out = [blk.conv2[0].out_channels for blk in blocks]
            skips = list(enc[1:])[::-1][1:]                          # skip channels per block: 384, 192, 96, 0, ...
            ups = [enc[-1]] + self.block_out[:-1]                    # input channels per block
            self.freq = nn.ModuleList(
                [FreqFusion(ups[i], skips[i]) for i in range(FREQ_LEVELS)]) if cfg["freq"] else None
            self.edge = nn.ModuleList(
                [EdgeAttention(self.block_out[i]) for i in range(EDGE_LEVELS)]) if cfg["edge"] else None
            last = self.block_out[-1]
            if cfg["sdm"]:
                self.sdm_head = nn.Conv2d(last, 1, 3, padding=1)
                self.bnd_head = nn.Conv2d(last, 1, 3, padding=1)
            lapk = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)
            self.register_buffer("lapk", lapk, persistent=False)
            # training only: also predict the mask at CONS_SCALE for the consistency loss. On from the start, so that
            # the pre-flight sizes the micro-batch for the largest step; the training loop turns it off until ONSET.
            self.cons_active = bool(cfg["consensus"])

        def laplacian(self, x):
            """|Laplacian| of the grey image, normalised per image to mean 1 (image high-frequency cue)."""
            g = x[:, :1].float()
            lap = F.conv2d(F.pad(g, (1, 1, 1, 1), mode="replicate"), self.lapk).abs()
            return lap / lap.flatten(1).mean(1).clamp_min(1e-6).view(-1, 1, 1, 1)

        def forward(self, x):
            out = self._forward(x)
            if self.training and self.cons_active:
                xs = F.interpolate(x, scale_factor=CONS_SCALE, mode="bilinear", align_corners=False,
                                   recompute_scale_factor=False)
                out["cons_seg"] = self._forward(xs)["seg"]
            return out

        def _forward(self, x):
            feats = self.unet.encoder(x)
            dec = self.unet.decoder
            shapes = [f.shape[2:] for f in feats][::-1]
            fs = feats[1:][::-1]
            y = dec.center(fs[0])
            skips = fs[1:]
            lap = self.laplacian(x) if self.edge is not None else None
            aux_seg, aux_bnd = [], []
            for i, blk in enumerate(dec.blocks):
                h, w = shapes[i + 1]
                skip = skips[i] if i < len(skips) else None
                up = F.interpolate(y, size=(h, w), mode=blk.interpolation_mode)
                if skip is not None:
                    if self.freq is not None and i < FREQ_LEVELS:
                        up, skip = self.freq[i](up, skip)
                    up = blk.attention1(torch.cat([up, skip], dim=1))
                y = blk.attention2(blk.conv2(blk.conv1(up)))
                if self.edge is not None and i < EDGE_LEVELS:
                    y, s, b = self.edge[i](y, F.adaptive_avg_pool2d(lap, (h, w)))
                    aux_seg.append(s)
                    aux_bnd.append(b)
            out = {"seg": self.unet.segmentation_head(y), "cls": self.unet.classification_head(feats[-1])}
            if cfg["sdm"]:
                out["sdm"] = torch.tanh(self.sdm_head(y))
                out["bnd"] = self.bnd_head(y)
            if self.edge is not None:
                out["aux_seg"], out["aux_bnd"] = aux_seg, aux_bnd
            return out

    return BGCNet()


# ------------------------------------------------------------------------------------- targets and the teacher


class ConsensusTargets:
    """Builds the training targets of one batch (all on the GPU): mask target, border target, signed-distance target
    and per-pixel weights of the border losses. Before the onset (or without ``consensus``): the drawn mask, soft in
    the band when ``consensus``. After the onset: band pixels the teacher confidently contradicts take its value."""

    def __init__(self, cfg: dict):
        self.cfg = cfg

    def __call__(self, mask_bin, teacher_prob=None, corrected: bool = False) -> dict:
        import torch

        cap = max(BAND, SDM_CLIP)
        sd = signed_distance(mask_bin, cap)
        band = sd.abs() <= BAND
        if self.cfg["consensus"]:
            target = soft_target(sd)
        else:
            target = (sd < 0).float()
        weight = torch.ones_like(target)
        n_changed = 0
        if self.cfg["consensus"] and corrected and teacher_prob is not None:
            tp = teacher_prob.float()
            hi, lo = band & (tp > CONF_HI) & (target < 0.5), band & (tp < 1 - CONF_HI) & (target > 0.5)
            n_changed = int((hi | lo).sum())
            target = torch.where(hi, torch.ones_like(target), target)
            target = torch.where(lo, torch.zeros_like(target), target)
            certainty = (2 * tp - 1).abs()                          # 0 = teacher unsure, 1 = sure
            weight = torch.where(band, certainty, weight)
        if self.cfg["couple"] and n_changed:
            sd_b = signed_distance((target > 0.5).float(), cap)  # border and distance of the corrected target
        else:
            sd_b = sd
        if not self.cfg["couple"]:
            weight = torch.ones_like(target)
        return {"mask": target, "edge": edge_target(sd_b), "sdm": sd_b.clamp(-SDM_CLIP, SDM_CLIP) / SDM_CLIP,
                "weight": weight, "band": band.float(), "n_changed": n_changed}


class Teacher:
    """Mean teacher: a running average (decay EMA_DECAY per optimizer step) of the student's weights; buffers (batch
    norm statistics) are copied."""

    def __init__(self, model, decay: float = EMA_DECAY):
        import copy

        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.decay = decay

    def update(self, model):
        import torch

        with torch.no_grad():
            for t, s in zip(self.model.parameters(), model.parameters()):
                t.mul_(self.decay).add_(s.detach(), alpha=1 - self.decay)
            for t, s in zip(self.model.buffers(), model.buffers()):
                t.copy_(s)


# --------------------------------------------------------------------------------------------------- losses


def boundary_dou(prob, target):
    """Boundary Difference over Union loss (Sun et al., MICCAI 2023, their reference implementation), over the batch.
    prob, target (B, 1, H, W) in [0, 1]; alpha from the share of border pixels of the (hardened) target."""
    import torch
    import torch.nn.functional as F

    hard = (target > 0.5).float()
    kernel = torch.tensor([[0.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]], device=prob.device).view(1, 1, 3, 3)
    y = F.conv2d(F.pad(hard, (1, 1, 1, 1)), kernel) * hard
    y = torch.where(y == 5, torch.zeros_like(y), y)
    c, s, smooth = float((y > 0).sum()), float((hard > 0).sum()), 1e-5
    alpha = min(2 * (1 - (c + smooth) / (s + smooth)) - 1, 0.8)
    inter = (prob * target).sum()
    y_sum, z_sum = (target * target).sum(), (prob * prob).sum()
    return (z_sum + y_sum - 2 * inter + smooth) / (z_sum + y_sum - (1 + alpha) * inter + smooth)


def soft_dice(prob, target, eps: float = 1.0):
    num = 2 * (prob * target).flatten(1).sum(1) + eps
    den = prob.flatten(1).sum(1) + target.flatten(1).sum(1) + eps
    return 1 - (num / den).mean()


def edge_loss(logits, target, weight):
    """Border head: class-balanced binary cross-entropy (positives weighted by the negative/positive ratio, at most 20)
    plus soft Dice; per-pixel weights (teacher certainty) multiply the cross-entropy."""
    import torch
    import torch.nn.functional as F

    pos = target.sum().clamp_min(1.0)
    pw = ((target.numel() - pos) / pos).clamp(max=20.0)
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw, reduction="none")
    bce = (bce * weight).sum() / (weight.sum().clamp_min(1.0) * pw.clamp_min(1.0))
    return bce + soft_dice(torch.sigmoid(logits), target)


def _down(t, size, mode: str):
    import torch.nn.functional as F

    if tuple(t.shape[-2:]) == tuple(size):
        return t
    if mode == "max":
        return F.adaptive_max_pool2d(t, size)
    return F.adaptive_avg_pool2d(t, size)


def make_bgc_loss(variant: str, seg_weight: float = 1.0):
    """loss(out, targets, y) -> (total, {part: value}); targets from ConsensusTargets. The mask loss is the ConvNeXt
    U-Net's (binary cross-entropy + Dice) on the (soft) target; out["cons_seg"], when present, adds the cross-scale
    consistency loss."""
    import torch
    import torch.nn.functional as F

    cfg = parse_variant(variant)

    def loss(out: dict, tg: dict, y):
        cons_logits = out.get("cons_seg")
        parts = {"ce": F.cross_entropy(out["cls"].float(), y)}
        seg = out["seg"].float()
        t = tg["mask"]
        p = torch.sigmoid(seg)
        parts["seg_bce"] = F.binary_cross_entropy_with_logits(seg, t)
        parts["seg_dice"] = soft_dice(p, t)
        total = parts["ce"] + seg_weight * (parts["seg_bce"] + parts["seg_dice"])
        if cfg["sdm"]:
            parts["sdm"] = ((out["sdm"].float() - tg["sdm"]).abs() * tg["weight"]).sum() / tg["weight"].sum()
            parts["bnd"] = edge_loss(out["bnd"].float(), tg["edge"], tg["weight"])
            parts["bdou"] = boundary_dou(p, t)
            total = total + W_SDM * parts["sdm"] + W_BND * parts["bnd"] + W_BDOU * parts["bdou"]
        if cfg["edge"] and "aux_seg" in out:
            aux_s, aux_b = [], []
            for s, b in zip(out["aux_seg"], out["aux_bnd"]):
                size = s.shape[-2:]
                ts, te = _down(t, size, "avg"), _down(tg["edge"], size, "max")
                tw = _down(tg["weight"], size, "avg")
                s = s.float()
                aux_s.append(F.binary_cross_entropy_with_logits(s, ts) + soft_dice(torch.sigmoid(s), ts))
                aux_b.append(edge_loss(b.float(), te, tw))
            parts["aux_seg"] = torch.stack(aux_s).mean()
            parts["aux_bnd"] = torch.stack(aux_b).mean()
            total = total + W_AUX_SEG * parts["aux_seg"] + W_BND * parts["aux_bnd"]
        if cons_logits is not None:
            up = F.interpolate(cons_logits.float(), size=seg.shape[-2:], mode="bilinear", align_corners=False)
            parts["cons"] = F.mse_loss(torch.sigmoid(up), p)
            total = total + W_CONS * parts["cons"]
        return total, {k: float(v.detach()) for k, v in parts.items()}

    return loss


def make_plain_bgc_loss(variant: str, seg_weight: float = 1.0):
    """The nets.make_loss signature (out, mask (B, H, W) long, y): targets from the drawn mask, no teacher (used by
    the pre-flight and by tests)."""
    targets = ConsensusTargets(parse_variant(variant))
    inner = make_bgc_loss(variant, seg_weight)

    def loss(out: dict, mask, y):
        return inner(out, targets((mask > 0).unsqueeze(1).float()), y)

    return loss
