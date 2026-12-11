"""MaskGeo-Net with self-prompted MedSAM refinement (Step 64, Analysis/36; design in Analysis/35 section 4).

In plain words:
  1. MaskGeo-Net (already trained, its fold weights loaded unchanged) draws a first fracture mask.
  2. Self-prompt: a box is drawn around that mask (pixels with probability >= 0.5, plus a 10% margin). No human box.
  3. MedSAM (Ma et al., Nature Communications 2024; weights ``wanglab/medsam-vit-base``, Apache-2.0) refines the
     outline inside the box. Its image encoder and prompt encoder stay frozen; only its small mask decoder (about
     4 M parameters) is fine-tuned on each fold's TRAINING femurs (boxes from the released masks, randomly jittered),
     so it learns the annotators' outline style without seeing the held-out fold or the test set.
  4. MaskGeo-Net's heads read the refined outline (region pooling and geometry, as in the oracle test) and decide.
     The refined outline is also the model's segmentation output (its Dice).
A femur on which MaskGeo-Net draws no region keeps no region (refined mask = 0).

Input: the network input x (B, 3, H, W), ImageNet-normalised (torchdata.normalize). SAM's processor uses the same
normalisation, so x is only resized (longest side 1024) and zero-padded to 1024 x 1024, as SamProcessor does.
"""
from __future__ import annotations

import math

MEDSAM_ID = "wanglab/medsam-vit-base"
SAM_SIZE = 1024            # SAM input side
LOWRES = 256               # SAM mask decoder output side (covers the padded 1024 frame)
BOX_MARGIN = 0.10          # self-prompt: margin around the predicted region, share of the box side
BOX_MIN_PX = 8             # ... at least this many input pixels
PROB_THR = 0.5             # predicted region = MaskGeo-Net probability >= 0.5
FT_EPOCHS = 20             # decoder fine-tuning epochs per fold
FT_LR = 1e-4
FT_WD = 0.01
FT_BATCH = 8
ENC_CHUNK = 4               # images per pass of MedSAM's image encoder at prediction time
JITTER_MARGIN = (0.0, 0.2)  # training boxes: margin drawn uniformly in this range (share of the side) ...
JITTER_SHIFT = 0.05         # ... and each side shifted by up to this share of the side


def build_sam(model_id: str = MEDSAM_ID, tiny: bool = False):
    """MedSAM as a transformers SamModel; frozen except the mask decoder. tiny = random 2-layer encoder (tests)."""
    from transformers import SamConfig, SamModel, SamVisionConfig

    if tiny:
        vc = SamVisionConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, mlp_dim=64,
                             global_attn_indexes=[1], output_channels=256)
        sam = SamModel(SamConfig(vision_config=vc.to_dict()))
    else:
        sam = SamModel.from_pretrained(model_id)
    for p in sam.parameters():
        p.requires_grad_(False)
    for p in sam.mask_decoder.parameters():
        p.requires_grad_(True)
    return sam


def sam_frame(h: int, w: int) -> tuple[float, int, int]:
    """Scale from the network input to SAM's frame, and the resized height and width inside the 1024 square."""
    s = SAM_SIZE / max(h, w)
    return s, int(round(h * s)), int(round(w * s))


def to_sam_pixels(x):
    """(B, 3, H, W) normalised network input -> (B, 3, 1024, 1024) SAM pixel values (resize, zero pad)."""
    import torch.nn.functional as F

    h, w = x.shape[-2:]
    _, rh, rw = sam_frame(h, w)
    z = F.interpolate(x.float(), size=(rh, rw), mode="bilinear", align_corners=False)
    return F.pad(z, (0, SAM_SIZE - rw, 0, SAM_SIZE - rh)).contiguous()


def box_of(mask, margin: float, min_px: int = BOX_MIN_PX, shift: tuple[float, float, float, float] = (0, 0, 0, 0)):
    """Box (x0, y0, x1, y1) in input pixels around a boolean (H, W) numpy mask, or None if it is empty."""
    import numpy as np

    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    h, w = mask.shape
    y0, y1, x0, x1 = float(ys.min()), float(ys.max() + 1), float(xs.min()), float(xs.max() + 1)
    bh, bw = y1 - y0, x1 - x0
    my, mx = max(min_px, margin * bh), max(min_px, margin * bw)
    x0, y0 = x0 - mx + shift[0] * bw, y0 - my + shift[1] * bh
    x1, y1 = x1 + mx + shift[2] * bw, y1 + my + shift[3] * bh
    x0, x1 = min(max(0.0, x0), w - 1.0), min(max(1.0, x1), float(w))
    y0, y1 = min(max(0.0, y0), h - 1.0), min(max(1.0, y1), float(h))
    if x1 - x0 < 1 or y1 - y0 < 1:
        return None
    return (x0, y0, x1, y1)


def decode(sam, emb, boxes_sam):
    """Low-resolution mask logits (B, 1, 256, 256) for one box per image (boxes in SAM's 1024 frame, (B, 4))."""
    out = sam(image_embeddings=emb, input_boxes=boxes_sam[:, None, :], multimask_output=False)
    return out.pred_masks[:, 0]


def lowres_to_input(logits, h: int, w: int):
    """(B, 1, 256, 256) logits over the padded 1024 frame -> (B, 1, H, W) logits at the network input size."""
    import torch.nn.functional as F

    _, rh, rw = sam_frame(h, w)
    z = F.interpolate(logits.float(), size=(SAM_SIZE, SAM_SIZE), mode="bilinear", align_corners=False)
    return F.interpolate(z[..., :rh, :rw], size=(h, w), mode="bilinear", align_corners=False)


def target_lowres(gt, h: int, w: int):
    """(B, 1, H, W) {0, 1} mask at the input size -> (B, 1, 256, 256) target in SAM's padded frame."""
    import torch.nn.functional as F

    _, rh, rw = sam_frame(h, w)
    z = F.interpolate(gt.float(), size=(rh, rw), mode="nearest")
    z = F.pad(z, (0, SAM_SIZE - rw, 0, SAM_SIZE - rh))
    return F.interpolate(z, size=(LOWRES, LOWRES), mode="area")


def refine_masks(sam, x, prob):
    """Self-prompted refinement: prob (B, 1, H, W) MaskGeo-Net probabilities -> refined probabilities (B, 1, H, W).
    Femurs without a predicted region get an empty mask. Returns (refined, number of femurs with a box)."""
    import torch

    h, w = x.shape[-2:]
    s, _, _ = sam_frame(h, w)
    regions = (prob[:, 0] >= PROB_THR).cpu().numpy()
    boxes = [box_of(r, BOX_MARGIN) for r in regions]
    refined = torch.zeros(x.shape[0], 1, h, w, device=x.device, dtype=torch.float32)
    keep = [i for i, b in enumerate(boxes) if b is not None]
    for c in range(0, len(keep), ENC_CHUNK):  # the 1024 x 1024 encoder in small chunks (T4 memory)
        part = keep[c:c + ENC_CHUNK]
        emb = sam.get_image_embeddings(to_sam_pixels(x[part]))
        bx = torch.tensor([boxes[i] for i in part], device=x.device, dtype=torch.float32) * s
        refined[part] = torch.sigmoid(lowres_to_input(decode(sam, emb, bx), h, w))
    return refined, len(keep)


def finetune_decoder(sam, images, masks, dev, normalize, epochs: int = FT_EPOCHS, seed: int = 0, batch: int = FT_BATCH,
                     max_steps: int = 0, log=print) -> dict:
    """Fine-tune MedSAM's mask decoder on training femurs with a released fracture mask.

    images: list of uint8 (H, W) network-input images; masks: matching boolean (H, W) released masks (non-empty).
    Image embeddings are computed once (frozen encoder, no augmentation); each epoch draws new jittered boxes.
    Loss: binary cross-entropy + soft Dice on the 256 x 256 low-resolution mask. Returns a small summary."""
    import time

    import numpy as np
    import torch
    import torch.nn.functional as F

    t0 = time.time()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    sam.to(dev)
    sam.eval()
    n = len(images)
    if n == 0:
        return {"femurs": 0, "epochs": 0, "optimizer_steps": 0, "seconds": 0.0, "curve": []}
    h, w = images[0].shape
    s, _, _ = sam_frame(h, w)
    embs, tgts = [], []
    with torch.no_grad():
        for i in range(0, n, ENC_CHUNK):
            x = normalize(torch.from_numpy(np.stack(images[i:i + ENC_CHUNK]))[:, None], dev)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                embs.append(sam.get_image_embeddings(to_sam_pixels(x)).to(torch.float16))
            g = torch.from_numpy(np.stack(masks[i:i + ENC_CHUNK]).astype(np.float32))[:, None].to(dev)
            tgts.append(target_lowres(g, h, w).to(torch.float16))
    emb_all, tgt_all = torch.cat(embs), torch.cat(tgts)
    params = [p for p in sam.mask_decoder.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=FT_LR, weight_decay=FT_WD)
    steps_per_epoch = math.ceil(n / batch)
    total = epochs * steps_per_epoch if not max_steps else min(max_steps, epochs * steps_per_epoch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 0.5 * (1 + math.cos(math.pi * t / max(1, total))))
    curve, step = [], 0
    sam.mask_decoder.train()
    for ep in range(1, epochs + 1):
        order = rng.permutation(n)
        tot, cnt = 0.0, 0
        for i in range(0, n, batch):
            if max_steps and step >= max_steps:
                break
            idx = order[i:i + batch]
            boxes = []
            for j in idx:
                b = box_of(masks[j], float(rng.uniform(*JITTER_MARGIN)),
                           shift=tuple(float(v) for v in rng.uniform(-JITTER_SHIFT, JITTER_SHIFT, 4)))
                boxes.append(b if b is not None else (0.0, 0.0, float(w), float(h)))
            bx = torch.tensor(boxes, device=dev, dtype=torch.float32) * s
            logit = decode(sam, emb_all[idx].float(), bx).float()
            tgt = tgt_all[idx].float()
            p = torch.sigmoid(logit)
            dice = 1 - (2 * (p * tgt).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + tgt.sum((1, 2, 3)) + 1)
            loss = F.binary_cross_entropy_with_logits(logit, tgt) + dice.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            tot += float(loss.detach()) * len(idx)
            cnt += len(idx)
        curve.append({"epoch": ep, "loss": round(tot / max(cnt, 1), 5)})
        log(f"MedSAM decoder epoch {ep}/{epochs} loss {curve[-1]['loss']}")
        if max_steps and step >= max_steps:
            break
    sam.eval()
    for p in sam.parameters():
        p.requires_grad_(False)
    del emb_all, tgt_all
    return {"femurs": n, "epochs": epochs, "optimizer_steps": step, "lr": FT_LR, "batch": batch,
            "seconds": round(time.time() - t0, 1), "curve": curve}


def build_refined(inner, sam):
    """MaskGeo-Net wrapped so that its heads read the MedSAM-refined outline (see the module docstring).

    forward(x, gt=None, tf_prob=0.0, refine=True):
      gt with tf_prob >= 1 (oracle test): the inner model unchanged (the released mask);
      refine=False: the inner model unchanged (the unrefined MaskGeo-Net, a check in the same run);
      otherwise: refined outline -> heads; out["seg"] = logit of the refined outline (its Dice)."""
    import torch
    import torch.nn as nn

    class RefinedNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.inner, self.sam = inner, sam
            self.boxes_used = 0

        def forward(self, x, gt=None, tf_prob: float = 0.0, refine: bool = True):
            if (gt is not None and tf_prob >= 1) or not refine:
                return self.inner(x, gt=gt, tf_prob=tf_prob)
            out0 = self.inner(x)
            with torch.autocast(device_type=x.device.type, enabled=False):
                prob = torch.sigmoid(out0["seg"].float())
            refined, nb = refine_masks(self.sam, x, prob)
            self.boxes_used += nb
            out = self.inner(x, gt=refined, tf_prob=1.0)
            out["seg"] = torch.logit(refined.clamp(1e-6, 1 - 1e-6))
            return out

    return RefinedNet()
