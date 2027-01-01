"""Fragment Query Network for PENGWIN X-ray (Step 80, Analysis/51): one learned "slot" per possible fragment.

Plain-words overview (each part is switchable for the ablations):

1. Encoder + pixel decoder: a ConvNeXt-Tiny U-Net. Its last layer gives, for every pixel at full resolution,
   a 64-number "pixel embedding" (the high-resolution mask branch), 3 bone maps (sacrum, left hip, right hip) and
   one fracture-line map.
2. Slots (queries): 3 bones x 10 slots = 30 learned vectors. A slot's vector is its own embedding plus the
   embedding of its bone (anatomy conditioning).
3. Slot decoder: 3 transformer layers. In each, the slots look at each other (self-attention) and at the encoder
   features of 1/16 and 1/32 resolution (cross-attention). With anatomy-masked attention, the slots of a bone may
   only look at features inside that bone's predicted map.
4. Outputs per slot: a full-resolution mask (the slot's mask vector times every pixel embedding) and a "fragment
   present" score. Masks of different slots are independent, so fragments may overlap, touch or be in pieces.
5. Training: each bone's slots are matched one-to-one to that bone's true fragments by the Hungarian algorithm
   (cheapest total of mask cross-entropy, Dice and score), so fragment numbers need no fixed meaning. Matched
   slots learn the mask (cross-entropy + Dice) and "present"; the others learn "absent". Every decoder layer is
   supervised (deep supervision). The bone maps learn the bone outlines; the fracture-line map learns where two
   fragments of the same bone meet.
6. Inference: keep slots with score >= 0.5 and at least min_area pixels; of two kept slots of a bone whose masks
   overlap by IoU >= 0.7, keep the higher score.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

N_BONES, N_SLOTS = 3, 10


def sine_pos(h: int, w: int, d: int, device) -> torch.Tensor:
    """(h*w, d) 2D sine position code."""
    y, x = torch.meshgrid(torch.linspace(0, 1, h, device=device), torch.linspace(0, 1, w, device=device),
                          indexing="ij")
    k = d // 4
    f = torch.exp(torch.arange(k, device=device) * (-math.log(10000.0) / k)) * 2 * math.pi * 10
    y, x = y.reshape(-1, 1) * f, x.reshape(-1, 1) * f
    return torch.cat([y.sin(), y.cos(), x.sin(), x.cos()], 1)


class SlotLayer(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.heads = heads

    def forward(self, q, qpos, mem, mpos, attn_mask=None):
        # cross-attention first (as in Mask2Former), then self-attention, then the feed-forward block
        m = None if attn_mask is None else attn_mask.repeat_interleave(self.heads, 0)
        q = self.n1(q + self.cross_attn(q + qpos, mem + mpos, mem, attn_mask=m, need_weights=False)[0])
        q = self.n2(q + self.self_attn(q + qpos, q + qpos, q, need_weights=False)[0])
        return self.n3(q + self.ffn(q))


class FragmentQueryNet(nn.Module):
    def __init__(self, encoder: str = "convnext_tiny", pretrained: bool = True, d: int = 256, emb: int = 64,
                 layers: int = 3, heads: int = 8, anatomy_mask: bool = True, anatomy_queries: bool = True):
        super().__init__()
        import segmentation_models_pytorch as smp

        self.unet = smp.Unet(encoder_name=f"tu-{encoder}", encoder_weights="imagenet" if pretrained else None,
                             in_channels=3, classes=emb + N_BONES + 1, decoder_channels=(256, 128, 96, 64, 64))
        ch = self.unet.encoder.out_channels
        self.proj16, self.proj32 = nn.Conv2d(ch[-2], d, 1), nn.Conv2d(ch[-1], d, 1)
        self.level = nn.Embedding(2, d)
        if anatomy_queries:  # 10 slot vectors shared by the bones + one vector per bone
            self.slot_feat, self.slot_pos = nn.Embedding(N_SLOTS, d), nn.Embedding(N_SLOTS, d)
            self.bone_feat, self.bone_pos = nn.Embedding(N_BONES, d), nn.Embedding(N_BONES, d)
        else:  # ablation: 30 independent slot vectors, no shared notion of "bone"
            self.slot_feat, self.slot_pos = nn.Embedding(N_BONES * N_SLOTS, d), nn.Embedding(N_BONES * N_SLOTS, d)
        self.layers = nn.ModuleList(SlotLayer(d, heads) for _ in range(layers))
        self.out_norm = nn.LayerNorm(d)
        self.mask_mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, emb))
        self.score = nn.Linear(d, 1)
        self.emb, self.anatomy_mask, self.anatomy_queries = emb, anatomy_mask, anatomy_queries

    def _queries(self, b: int):
        if self.anatomy_queries:
            feat = self.slot_feat.weight[None] + self.bone_feat.weight[:, None]  # (3, 10, d)
            pos = self.slot_pos.weight[None] + self.bone_pos.weight[:, None]
            feat, pos = feat.flatten(0, 1), pos.flatten(0, 1)
        else:
            feat, pos = self.slot_feat.weight, self.slot_pos.weight
        return feat[None].repeat(b, 1, 1), pos[None].repeat(b, 1, 1)

    def _head(self, q, pix):
        q = self.out_norm(q)
        masks = torch.einsum("bqc,bchw->bqhw", self.mask_mlp(q), pix)
        return masks, self.score(q).squeeze(-1)

    def forward(self, x):
        feats = self.unet.encoder(x)
        out = self.unet.segmentation_head(self.unet.decoder(feats))
        pix, bone, line = out[:, : self.emb], out[:, self.emb: self.emb + N_BONES], out[:, -1]
        f16, f32 = self.proj16(feats[-2]), self.proj32(feats[-1])
        b, d = f16.shape[:2]
        mem = torch.cat([f16.flatten(2), f32.flatten(2)], 2).transpose(1, 2)  # (b, L, d)
        mpos = torch.cat([sine_pos(*f16.shape[-2:], d, x.device) + self.level.weight[0],
                          sine_pos(*f32.shape[-2:], d, x.device) + self.level.weight[1]], 0)[None].to(mem.dtype)
        attn = None
        if self.anatomy_mask:  # slots of a bone look only inside that bone's predicted outline (lenient: max-pooled)
            pb = bone.detach().float().sigmoid()
            a16 = F.adaptive_max_pool2d(pb, f16.shape[-2:]).flatten(2)
            a32 = F.adaptive_max_pool2d(pb, f32.shape[-2:]).flatten(2)
            inside = torch.cat([a16, a32], 2) >= 0.5  # (b, 3, L)
            inside = inside | ~inside.any(2, keepdim=True)  # a bone not found yet: look everywhere
            attn = ~inside.repeat_interleave(N_SLOTS, 1)  # (b, 30, L), True = not allowed
        q, qpos = self._queries(b)
        q, qpos = q.to(mem.dtype), qpos.to(mem.dtype)
        aux = []
        for layer in self.layers:
            q = layer(q, qpos, mem, mpos, attn)
            aux.append(self._head(q, pix))
        masks, scores = aux[-1]
        return {"masks": masks, "scores": scores, "aux": aux[:-1], "bone": bone, "line": line}


# ---------------------------------------------------------------------------------------------- targets
def line_target(frags: torch.Tensor, r: int = 2) -> torch.Tensor:
    """(B, 3, 10, H, W) fragment masks -> (B, H, W): pixels within r of where two fragments of one bone meet."""
    f = frags.float()
    k = 2 * r + 1
    b, nb, ns, h, w = f.shape
    flat = f.view(b * nb, ns, h, w)
    dil = F.max_pool2d(flat, k, 1, r)
    ero = -F.max_pool2d(-flat, k, 1, r)
    edge = flat - ero  # inner rim of each fragment
    others = (dil.sum(1, keepdim=True) - dil).clamp(max=1)  # near any other fragment of the same bone
    line = (edge * others).amax(1).view(b, nb, h, w).amax(1)
    return line


# ---------------------------------------------------------------------------------------------- matching + loss
def _dice_loss(logits, t):
    p = logits.sigmoid().flatten(1)
    t = t.flatten(1)
    return (1 - (2 * (p * t).sum(1) + 1) / (p.sum(1) + t.sum(1) + 1))


@torch.no_grad()
def match(masks, scores, frags, size: int = 112):
    """Hungarian matching per image and bone. Returns a list over images of (slot indices, (bone, fragment) pairs)."""
    b = masks.shape[0]
    lm = F.interpolate(masks.float(), size=(size, size), mode="bilinear", align_corners=False).flatten(2)
    tm = F.adaptive_avg_pool2d(frags.float().flatten(1, 2), (size, size)).flatten(2)  # (B, 30, N) soft targets
    present = frags.flatten(1, 2).flatten(2).any(2)  # (B, 30)
    n = lm.shape[-1]
    res = []
    for i in range(b):
        qi, ti = [], []
        for bone in range(N_BONES):
            sl = slice(bone * N_SLOTS, (bone + 1) * N_SLOTS)
            tids = torch.nonzero(present[i, sl]).flatten()
            if len(tids) == 0:
                continue
            lg, tg = lm[i, sl], tm[i, sl][tids]  # (10, N), (k, N)
            bce = (F.softplus(lg).sum(1, keepdim=True) - lg @ tg.T) / n
            p = lg.sigmoid()
            dice = 1 - (2 * p @ tg.T + 1) / (p.sum(1, keepdim=True) + tg.sum(1)[None] + 1)
            cost = 5 * bce + 5 * dice - 2 * scores[i, sl].float().sigmoid()[:, None]
            r, c = linear_sum_assignment(cost.cpu().numpy())
            qi += [bone * N_SLOTS + int(x) for x in r]
            ti += [bone * N_SLOTS + int(tids[x]) for x in c]
        res.append((qi, ti))
    return res


def _set_loss(masks, scores, frags, matches):
    b = masks.shape[0]
    tgt_score = torch.zeros_like(scores, dtype=torch.float32)
    pm, tm = [], []
    flat = frags.flatten(1, 2)
    for i, (qi, ti) in enumerate(matches):
        if qi:
            tgt_score[i, qi] = 1.0
            pm.append(masks[i, qi])
            tm.append(flat[i, ti])
    l_score = F.binary_cross_entropy_with_logits(scores.float(), tgt_score)
    if not pm:
        z = masks.sum() * 0.0
        return {"score": l_score, "mask_bce": z, "mask_dice": z}
    pm, tm = torch.cat(pm).float(), torch.cat(tm).float()
    return {"score": l_score, "mask_bce": F.binary_cross_entropy_with_logits(pm, tm),
            "mask_dice": _dice_loss(pm, tm).mean(), "n_matched": len(pm) / b}


def query_loss(out, frags, line_weight: float = 0.5, line_head: bool = True):
    """Total loss and its parts. frags: (B, 3, 10, H, W) uint8/float."""
    frags = frags.float()
    parts = {}
    total = 0.0
    for li, (m, s) in enumerate([*out["aux"], (out["masks"], out["scores"])]):
        mt = match(m, s, frags)
        p = _set_loss(m, s, frags, mt)
        total = total + 2 * p["score"] + 5 * p["mask_bce"] + 5 * p["mask_dice"]
        if li == len(out["aux"]):
            parts.update({k: (v.item() if torch.is_tensor(v) else v) for k, v in p.items()})
    bone_t = frags.amax(2)  # (B, 3, H, W)
    bl = out["bone"].float()
    l_bone = F.binary_cross_entropy_with_logits(bl, bone_t) + _dice_loss(bl.flatten(0, 1), bone_t.flatten(0, 1)).mean()
    total = total + l_bone
    parts["bone"] = l_bone.item()
    if line_head:
        lt = line_target(frags)
        ll = out["line"].float()
        l_line = F.binary_cross_entropy_with_logits(ll, lt, pos_weight=torch.tensor(5.0, device=ll.device)) + \
            _dice_loss(ll, lt).mean()
        total = total + line_weight * l_line
        parts["line"] = l_line.item()
    return total, parts


# ---------------------------------------------------------------------------------------------- inference
def candidates(masks: np.ndarray, scores: np.ndarray, thr: float = 0.5) -> dict:
    """Slots with score >= thr, masks kept as packed bits (small enough to hold 500 images in memory)."""
    idx = np.nonzero(scores >= thr)[0]
    return {"idx": idx, "scores": scores[idx], "masks": np.packbits(masks[idx] >= 0.5, axis=-1)}


def fragments_from_candidates(c: dict, shape, min_area: int = 100, dedupe_iou: float = 0.7) -> dict:
    """{bone: [bool masks]}: per bone, by falling score, drop small masks and near-duplicates of a kept one."""
    from .data import BONES

    masks = np.unpackbits(c["masks"], axis=-1, count=shape[-1]).astype(bool) if len(c["idx"]) else None
    out = {b: [] for b in BONES}
    for j in np.argsort(-c["scores"]):
        bone = BONES[int(c["idx"][j]) // N_SLOTS]
        m = masks[j]
        if m.sum() < min_area:
            continue
        if any((m & k).sum() / max((m | k).sum(), 1) >= dedupe_iou for k in out[bone]):
            continue
        out[bone].append(m)
    return out


def fragments_from_slots(masks: np.ndarray, scores: np.ndarray, thr: float = 0.5, min_area: int = 100,
                         dedupe_iou: float = 0.7) -> dict:
    """masks (30, H, W) probabilities, scores (30,) probabilities -> {bone: [bool masks]}."""
    return fragments_from_candidates(candidates(masks, scores, thr), masks.shape[-2:], min_area, dedupe_iou)
