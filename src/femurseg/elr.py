"""Early-learning regularisation of the classification output (Step 59, Analysis/30 section 5).

Liu, Niles-Weed, Razavian and Fernandez-Granda, "Early-learning regularization prevents memorization of noisy labels",
NeurIPS 2020. Networks first learn the pattern shared by most labels and only later memorise the wrong or ambiguous
ones. ELR keeps, for every training femur i, a running average t_i of the network's own class probabilities,
    t_i <- beta * t_i + (1 - beta) * p_i          (p_i detached, clipped to [1e-4, 1 - 1e-4] and renormalised),
and adds   lambda * mean_i log(1 - <p_i, t_i>)   to the usual loss. Minimising it pulls p_i towards the early,
averaged prediction t_i, which slows the memorisation of labels that disagree with it. beta = 0.7 and lambda = 3 are the
paper's defaults (CIFAR-10, Clothing1M). The mask loss and everything else are unchanged; predictions are unchanged.
"""
from __future__ import annotations

BETA = 0.7
LAMBDA = 3.0


class ELRState:
    """The running targets t (n, 6) of one fold's training femurs."""

    def __init__(self, n: int, n_classes: int = 6, beta: float = BETA, lam: float = LAMBDA, device="cpu"):
        import torch

        self.t = torch.zeros(n, n_classes, device=device)
        self.beta, self.lam = beta, lam


def wrap_elr_loss(base_loss, state: ELRState):
    """base_loss(out, mask, y) -> (total, parts). Returns loss(out, mask, y, idx) with the ELR term added."""
    import torch
    import torch.nn.functional as F

    def loss(out: dict, mask, y, idx):
        total, parts = base_loss(out, mask, y)
        p = F.softmax(out["cls"].float(), dim=1).clamp(1e-4, 1.0 - 1e-4)
        with torch.no_grad():
            q = p.detach() / p.detach().sum(1, keepdim=True)
            state.t[idx] = state.beta * state.t[idx] + (1.0 - state.beta) * q
        reg = torch.log((1.0 - (state.t[idx] * p).sum(1)).clamp_min(1e-6)).mean()
        parts = dict(parts)
        parts["elr"] = float(reg.detach())
        return total + state.lam * reg, parts

    return loss
