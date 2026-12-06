"""Self-Distilled, Outline-Debiased ConvNeXt U-Net (Analysis/18 sections 5 and 8).

The network is the ConvNeXt U-Net unchanged (nets.build_net "m0": same encoder, decoder, heads, decision rule). Only
the training of the class head changes, aimed at the two weak spots measured in Analysis/18 sections 1-3:

  Module 1, progressive self-distillation (PS-KD, Kim et al., ICCV 2021). The class target of a training femur is
      (1 - a_t) x its one-hot label + a_t x the network's own prediction for that femur in the previous epoch,
      a_t = ALPHA_T x epoch / epochs (0 -> 0.8). Femurs the network keeps disagreeing with get a softer target, so
      the class head stops memorising them (the ConvNeXt U-Net reaches a training class loss of 0.01 by epoch ~20 and
      94 of its 121 out-of-fold errors have probability > .9).
  Module 2, outline-conflict weighting (in the spirit of Just Train Twice, Liu et al., ICML 2021). Within each fold,
      an outline-only grade model (logistic regression on the released mask's height, area, centre height and
      distance from the image centre line; one for the neck, one for the pertrochanteric region; fitted out of fold
      inside the training femurs, grouped by x-ray) predicts each training femur's grade from its outline alone.
      Femurs whose grade the outline gets wrong ("outline-conflicting") get class-loss weight 1 + LAMBDA (= 2); all
      others 1. This pushes the class head to read the fracture itself rather than its size, the cue behind about
      half of the grade errors.

Variants: "full" (both), "sd" (Module 1 only), "ow" (Module 2 only). Spec: ``sdo:<timm model>:<variant>``.
The mask loss (BCE + Dice) and everything at test time are the ConvNeXt U-Net's.
"""
from __future__ import annotations

import numpy as np

VARIANTS = ("full", "sd", "ow")
ALPHA_T = 0.8      # PS-KD's final weight of the past prediction (its default for image classification)
LAMBDA = 1.0       # extra class-loss weight of an outline-conflicting femur (weight 1 + LAMBDA)
INNER_FOLDS = 5    # outline-only grade model: out of fold inside the training femurs, grouped by x-ray
GRADE_PAIRS = ((1, 2), (3, 4))  # (Garden I-II, Garden III-IV), (Evans I-II, Evans III-V)


def parse_variant(variant: str) -> dict:
    if variant not in VARIANTS:
        raise ValueError(f"sdo variant '{variant}': choose from {', '.join(VARIANTS)}")
    return {"self_distill": variant in ("full", "sd"), "outline_weight": variant in ("full", "ow")}


def outline_features(mask: np.ndarray) -> np.ndarray | None:
    """[log height, log area, centre height, |centre x - .5|] of a released mask (fractions of the image); None if empty."""
    m = np.asarray(mask) > 0
    if not m.any():
        return None
    h, w = m.shape
    ys, xs = np.nonzero(m)
    bh = (ys.max() - ys.min() + 1) / h
    area = m.sum() / (h * w)
    return np.array([np.log(bh), np.log(area), ys.mean() / h, abs(xs.mean() / w - 0.5)])


def outline_conflict_weights(masks, cls6, groups, lam: float = LAMBDA, n_inner: int = INNER_FOLDS, seed: int = 0):
    """Class-loss weight per training femur and a summary. masks: iterable of (H, W) arrays (released masks at the
    input size); cls6: (N,) labels; groups: (N,) x-ray ids. Only the training femurs of the fold are passed in."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    cls6 = np.asarray(cls6)
    groups = np.asarray(groups)
    feats = [outline_features(m) for m in masks]
    w = np.ones(len(cls6))
    p_true = np.full(len(cls6), np.nan)
    info = {}
    for lo, hi in GRADE_PAIRS:
        idx = np.array([i for i in range(len(cls6)) if cls6[i] in (lo, hi) and feats[i] is not None])
        if len(idx) < 2 * n_inner or len(set(cls6[idx])) < 2:
            info[f"{lo}{hi}"] = {"n": int(len(idx)), "conflicting": 0, "skipped": True}
            continue
        X = np.stack([feats[i] for i in idx])
        y = (cls6[idx] == hi).astype(int)
        g = groups[idx]
        p = np.zeros(len(idx))
        k = min(n_inner, len(set(g)))
        for tr, te in GroupKFold(n_splits=k).split(X, y, g):
            if len(set(y[tr])) < 2:
                p[te] = 0.5
                continue
            lr = LogisticRegression(class_weight="balanced", max_iter=2000).fit(X[tr], y[tr])
            p[te] = lr.predict_proba(X[te])[:, 1]
        pt = np.where(y == 1, p, 1 - p)
        p_true[idx] = pt
        conflict = pt < 0.5
        w[idx[conflict]] = 1.0 + lam
        info[f"{lo}{hi}"] = {"n": int(len(idx)), "conflicting": int(conflict.sum()),
                             "outline_accuracy": round(float(np.mean(~conflict)), 4)}
    info["weight_mean"] = round(float(w.mean()), 4)
    return w, p_true, info


class SelfDistillState:
    """Per-femur memory of the previous epoch's class probabilities and the class-loss weights (on the device)."""

    def __init__(self, labels, weights, epochs: int, cfg: dict, device, alpha_t: float = ALPHA_T):
        import torch

        labels = torch.as_tensor(np.asarray(labels), dtype=torch.long)
        self.prev = torch.nn.functional.one_hot(labels, 6).float().to(device)
        self.w = torch.as_tensor(np.asarray(weights), dtype=torch.float32).to(device)
        self.epochs, self.cfg = epochs, cfg
        self.alpha_t = alpha_t if cfg["self_distill"] else 0.0
        self.alpha = 0.0

    def set_epoch(self, epoch: int) -> None:
        self.alpha = self.alpha_t * epoch / self.epochs

    def update(self, idx, cls_logits) -> None:
        import torch

        self.prev[idx] = torch.softmax(cls_logits.detach().float(), dim=1)


def make_sdo_loss(seg_weight: float = 1.0):
    """loss(out, mask, y, idx=None, state=None): the ConvNeXt U-Net loss with the class part replaced by the weighted,
    self-distilled cross-entropy. Without idx/state (pre-flight, tests) it is exactly the ConvNeXt U-Net loss."""
    import torch
    import torch.nn.functional as F
    from segmentation_models_pytorch.losses import DiceLoss

    dice = DiceLoss(mode="binary", from_logits=True)

    def loss(out: dict, mask, y, idx=None, state: SelfDistillState | None = None):
        cls = out["cls"].float()
        seg = out["seg"].float()
        target_m = (mask > 0).float().unsqueeze(1)
        parts = {"ce": F.cross_entropy(cls, y), "seg_bce": F.binary_cross_entropy_with_logits(seg, target_m),
                 "seg_dice": dice(seg, target_m)}
        if state is None or idx is None:
            cls_loss = parts["ce"]
        else:
            onehot = F.one_hot(y, 6).float()
            target = (1 - state.alpha) * onehot + state.alpha * state.prev[idx]
            ce_i = -(target * F.log_softmax(cls, dim=1)).sum(dim=1)
            w = state.w[idx]
            cls_loss = (w * ce_i).sum() / w.sum()
            parts["sd_ce"] = cls_loss
            parts["alpha"] = torch.tensor(state.alpha)
            parts["w_mean"] = w.mean()
            state.update(idx, cls)
        total = cls_loss + seg_weight * (parts["seg_bce"] + parts["seg_dice"])
        return total, {k: float(v.detach()) for k, v in parts.items()}

    return loss


class IndexedDataset:
    """Wraps a FemurDataset so each item also carries its position in the fold's training list."""

    def __init__(self, ds):
        self.ds = ds

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i: int):
        return (*self.ds[i], i)
