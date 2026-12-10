"""Self-supervised pre-training of the U-Net on the fold's own training x-rays (Step 59, Analysis/30 section 5).

Masked image modelling, no labels. Each fold starts from the ImageNet ConvNeXt-Tiny weights. Before the normal
supervised training, the U-Net's encoder and decoder learn to redraw hidden parts of that fold's TRAINING femur images:

  1. a random 60 % of the 32 x 32 patches of each image is hidden (set to 0 after ImageNet normalisation, the mean grey);
  2. the encoder reads the masked image; after every encoder stage the hidden positions are emptied again and filled
     with a learned "mask token" of that stage (the dense form of SparK, Tian et al., ICLR 2023, and of ConvNeXt V2's
     masked autoencoder, Woo et al., CVPR 2023), so no stage can pass hidden-patch content through a skip connection;
  3. the U-Net decoder and a temporary 3 x 3 convolution redraw the grey image at full resolution;
  4. the loss is the mean squared error on the hidden patches only, with each patch's pixels normalised by the patch's
     own mean and standard deviation (He et al., CVPR 2022); patches that are pure black padding are left out.

The mask tokens and the drawing convolution are thrown away afterwards; the encoder and decoder keep what they learned,
and the network is then trained exactly as without this stage. The held-out fold and the test set are never seen.
The same function serves MaskGeo-Net (``model.unet``) and the backbone ConvNeXt U-Net (``model.body``).
"""
from __future__ import annotations

import math
import time

import numpy as np

MASK_RATIO = 0.6
PATCH = 32
EPOCHS = 50


def find_unet(model):
    """The smp U-Net inside a MaskGeo-Net (``unet``) or a backbone ConvNeXt U-Net (``body``)."""
    import segmentation_models_pytorch as smp

    for name in ("unet", "body"):
        m = getattr(model, name, None)
        if isinstance(m, smp.Unet):
            return m
    if isinstance(model, smp.Unet):
        return model
    raise ValueError("self-pretraining needs a model with an smp U-Net as .unet (MaskGeo-Net) or .body (ConvNeXt U-Net)")


def random_patch_mask(b: int, h: int, w: int, ratio: float, patch: int, gen, device):
    """(B, 1, h/patch, w/patch) float, 1 = hidden; exactly round(ratio x patches) hidden per image."""
    import torch

    gh, gw = h // patch, w // patch
    n = gh * gw
    k = int(round(ratio * n))
    noise = torch.rand(b, n, generator=gen, device="cpu")
    idx = noise.argsort(dim=1)[:, :k]
    m = torch.zeros(b, n)
    m.scatter_(1, idx, 1.0)
    return m.view(b, 1, gh, gw).to(device)


def make_pretrainer(unet):
    """The temporary parts: one learned mask token per encoder level with channels, and the drawing convolution."""
    import torch
    import torch.nn as nn

    chans = list(unet.encoder.out_channels)
    tokens = nn.ParameterDict({str(i): nn.Parameter(torch.zeros(1, c, 1, 1)) for i, c in enumerate(chans)
                               if i > 0 and c > 0})
    for p in tokens.values():
        nn.init.trunc_normal_(p, std=0.02)
    dec_out = unet.segmentation_head[0].in_channels
    draw = nn.Conv2d(dec_out, 1, 3, padding=1)
    return nn.ModuleDict({"tokens": tokens, "draw": draw})


def mim_forward(unet, extra, x, hidden):
    """x (B, 3, H, W) normalised; hidden (B, 1, H/32, W/32). Returns the redrawn grey image (B, 1, H, W)."""
    import torch.nn.functional as F

    keep_full = 1.0 - F.interpolate(hidden, size=x.shape[-2:], mode="nearest")
    feats = unet.encoder(x * keep_full)
    out = []
    for i, f in enumerate(feats):
        key = str(i)
        if i == 0 or f.shape[1] == 0 or key not in extra["tokens"]:
            out.append(f)
            continue
        keep = 1.0 - F.interpolate(hidden, size=f.shape[-2:], mode="nearest")
        out.append(f * keep + extra["tokens"][key].to(f.dtype) * (1.0 - keep))
    dec = unet.decoder(out)
    return extra["draw"](dec)


def mim_loss(pred, raw, hidden, patch: int = PATCH):
    """pred (B, 1, H, W); raw grey in [0, 1] (B, 1, H, W); per-patch normalised MSE on hidden, non-padding patches."""
    import torch
    import torch.nn.functional as F

    b, _, h, w = raw.shape
    gh, gw = h // patch, w // patch

    def patches(t):  # (B, N, patch*patch)
        return F.unfold(t.float(), kernel_size=patch, stride=patch).transpose(1, 2)

    tp, pp = patches(raw), patches(pred)
    mean, var = tp.mean(-1, keepdim=True), tp.var(-1, keepdim=True)
    target = (tp - mean) / (var + 1e-6).sqrt()
    per_patch = ((pp - target) ** 2).mean(-1)                      # (B, N)
    use = hidden.view(b, gh * gw) * (tp.amax(-1) > 0).float()       # hidden and not pure padding
    return (per_patch * use).sum() / use.sum().clamp_min(1.0), float(use.mean())


def self_pretrain(model, loader, dev, epochs: int = EPOCHS, lr: float = 2e-4, weight_decay: float = 0.05,
                  warmup_epochs: float = 2.0, ratio: float = MASK_RATIO, patch: int = PATCH, accum: int = 1,
                  amp: bool = True, clip: float = 1.0, seed: int = 0, log=print, max_steps: int = 0) -> dict:
    """Masked image modelling of the model's U-Net on ``loader`` (items: uint8 image (1, H, W), mask, class; only the
    image is used). Changes the U-Net's encoder and decoder in place; returns {curve, seconds, ...}."""
    import torch

    from .torchdata import normalize

    unet = find_unet(model)
    extra = make_pretrainer(unet).to(dev)
    params = [p for p in unet.encoder.parameters()] + [p for p in unet.decoder.parameters()] + list(extra.parameters())
    decay = [p for p in params if p.ndim > 1]
    no_decay = [p for p in params if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=lr)
    steps_per_epoch = max(1, len(loader) // accum)
    total = epochs * steps_per_epoch
    warm = max(1, int(round(warmup_epochs * steps_per_epoch)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    gen = torch.Generator()
    gen.manual_seed(seed)
    was_training = model.training
    model.train()
    curve, t0, step = [], time.time(), 0
    for epoch in range(1, epochs + 1):
        te, s_loss, s_use, n = time.time(), 0.0, 0.0, 0
        opt.zero_grad(set_to_none=True)
        for i, batch in enumerate(loader):
            img = batch[0]
            x = normalize(img, dev)
            raw = img.to(dev, non_blocking=True).float().div_(255.0)
            hidden = random_patch_mask(x.shape[0], x.shape[2], x.shape[3], ratio, patch, gen, dev)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                pred = mim_forward(unet, extra, x, hidden)
            loss, use = mim_loss(pred.float(), raw, hidden, patch)
            scaler.scale(loss / accum).backward()
            if (i + 1) % accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, clip)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
            s_loss += float(loss.detach())
            s_use += use
            n += 1
            if max_steps and step >= max_steps:
                break
        row = {"epoch": epoch, "lr": round(opt.param_groups[0]["lr"], 8), "mim_loss": round(s_loss / max(n, 1), 5),
               "hidden_content_share": round(s_use / max(n, 1), 4), "seconds": round(time.time() - te, 1)}
        curve.append(row)
        log(f"self-pretrain epoch {epoch}/{epochs} " + " ".join(f"{a} {b}" for a, b in row.items() if a != "epoch"))
        if not np.isfinite(row["mim_loss"]):
            raise RuntimeError(f"self-pretraining loss is {row['mim_loss']} in epoch {epoch}")
        if max_steps and step >= max_steps:
            break
    model.train(was_training)
    del extra, opt
    return {"curve": curve, "seconds": round(time.time() - t0, 1), "epochs": epochs, "mask_ratio": ratio,
            "patch": patch, "optimizer_steps": step}
