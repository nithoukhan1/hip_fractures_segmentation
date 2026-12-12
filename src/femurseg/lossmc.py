"""Mask-consistent margin loss (Step 67, Analysis/38 section 5 and Analysis/39). Changes only the loss.

Two parts, both at published defaults and fixed before any run (nothing tuned on our data):

1. Label-distribution-aware margin loss with deferred re-weighting (LDAM-DRW; Cao, Wei, Gaidon, Arechiga and Ma,
   NeurIPS 2019) on the 6-class output. The true-class logit is lowered by a margin m_c proportional to n_c^(-1/4)
   (n_c = femurs of class c in the fold's training part), scaled so that the largest margin is MAX_MARGIN = 0.5, so a
   rare class must be won by a wider margin. In the last quarter of training (epoch > 0.75 x epochs, i.e. epochs 46-60
   of 60) each class is also weighted by the class-balanced weight (1 - beta) / (1 - beta^n_c) with beta = 0.999 (Cui
   et al., CVPR 2019), normalised to sum to 6. Our class output is a plain linear layer, so the logits are used as they
   are (scale s = 1) instead of the paper's normalised-cosine logits with s = 30; this keeps the network and its
   predictions identical in form to the filed models.
2. Mask-class consistency, weight CONS_WEIGHT = 0.1: the fracture probability p_f = 1 - p(no fracture) and the mask's
   "a fracture is drawn" probability q = max over pixels of sigmoid(mask logit) should agree. Two binary cross-entropy
   terms, each with the other side detached: BCE(p_f, q) teaches the class to follow the mask, BCE(q, p_f) teaches the
   mask to stay empty when the class says healthy (and to draw something when it says fracture).

The mask loss (BCE + Dice), the decision rule and the predictions are unchanged.
"""
from __future__ import annotations

MAX_MARGIN = 0.5
BETA = 0.999
DRW_FRACTION = 0.75
CONS_WEIGHT = 0.1


class MarginLoss:
    """LDAM-DRW cross-entropy: call (logits (B, 6), y (B,)) -> scalar. set_epoch() switches the deferred weights on."""

    def __init__(self, counts, epochs: int, max_margin: float = MAX_MARGIN, beta: float = BETA,
                 drw_fraction: float = DRW_FRACTION):
        import numpy as np

        n = np.maximum(np.asarray(counts, dtype=np.float64), 1.0)
        m = n ** -0.25
        self.margins = (m * (max_margin / m.max())).tolist()
        w = (1.0 - beta) / (1.0 - beta ** n)
        self.weights = (w / w.sum() * len(n)).tolist()
        self.counts = [int(c) for c in counts]
        self.epochs, self.beta, self.max_margin, self.drw_fraction = epochs, beta, max_margin, drw_fraction
        self.drw_from = int(drw_fraction * epochs) + 1  # first epoch with the class-balanced weights (46 of 60)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    @property
    def drw(self) -> bool:
        return self.epoch >= self.drw_from

    def __call__(self, logits, y):
        import torch
        import torch.nn.functional as F

        z = logits.float()
        m = torch.tensor(self.margins, dtype=z.dtype, device=z.device)
        z = z - F.one_hot(y, z.shape[1]).to(z.dtype) * m[y][:, None]
        w = torch.tensor(self.weights, dtype=z.dtype, device=z.device) if self.drw else None
        return F.cross_entropy(z, y, weight=w)

    def describe(self) -> dict:
        return {"counts": self.counts, "margins": [round(v, 5) for v in self.margins],
                "drw_weights": [round(v, 5) for v in self.weights], "beta": self.beta, "max_margin": self.max_margin,
                "drw_from_epoch": self.drw_from, "scale": 1.0, "consistency_weight": CONS_WEIGHT}


def consistency(out: dict):
    """The two-way mask-class consistency term of one batch (a scalar tensor)."""
    import torch.nn.functional as F

    p_f = (1.0 - F.softmax(out["cls"].float(), dim=1)[:, 0]).clamp(1e-6, 1.0 - 1e-6)
    q = out["seg"].float().sigmoid().amax(dim=(1, 2, 3)).clamp(1e-6, 1.0 - 1e-6)
    return F.binary_cross_entropy(p_f, q.detach()) + F.binary_cross_entropy(q, p_f.detach())


def wrap_consistency(base_loss, margin: MarginLoss, weight: float = CONS_WEIGHT):
    """base_loss(out, mask, y) -> (total, parts), built with cls_loss=margin. Adds weight x the consistency term."""

    def loss(out: dict, mask, y):
        total, parts = base_loss(out, mask, y)
        c = consistency(out)
        parts = dict(parts)
        parts["cons"] = float(c.detach())
        parts["drw"] = 1.0 if margin.drw else 0.0
        return total + weight * c, parts

    return loss
