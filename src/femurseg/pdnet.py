"""Peer-Distilled Fracture Network (Analysis/17 sections 5 and 9.3).

Two networks are trained together on the same femurs and each also learns from the other's predictions (mutual
distillation); only the main network is used for the decision:
  main  the ConvNeXt U-Net (nets.build_net "m0") with the encoder named in the spec, DINOv3 weights in the run
        (``convnext_tiny.dinov3_lvd1689m``);
  peer  SegFormer (smp, MiT encoder named in the spec, ImageNet weights) with a one-channel mask head and a 6-class
        head (average pooling, dropout, linear) on the last encoder map.
Loss of each network: cross-entropy (class) + seg_weight x (BCE + Dice) (mask), as in the ConvNeXt U-Net; plus
  kd x T^2 x [ KL(peer's class probabilities || main's) + binary KL of the mask probabilities ]   for the main, and the
same with the roles swapped for the peer; the other network's prediction is detached, the temperature T is 2 and the
weight kd rises from 0 to 1 over the first epochs (train_net passes it as ``kd``; it is 1 - the teacher-forcing
probability, so ``--tf-epochs`` sets the ramp).

Outputs: "seg", "cls" (the main network: the ConvNeXt U-Net's decision rule applies), "seg_peer", "cls_peer";
postprocess adds "p_peer" and "p_pair" (average of the two networks' class probabilities) for the secondary rows.
Spec: ``pdn:<timm model of the main encoder>:<smp MiT encoder of the peer>``.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

TEMPERATURE = 2.0
KD_WEIGHT = 1.0
RAMP_EPOCHS = 10
PEERS = ("mit_b0", "mit_b1", "mit_b2", "mit_b3")


class PDNet(nn.Module):
    def __init__(self, main: nn.Module, peer: nn.Module):
        super().__init__()
        self.main, self.peer = main, peer

    def forward(self, x, kd: float | None = None):
        o = self.main(x)
        seg_p, cls_p = self.peer(x)
        out = {"seg": o["seg"], "cls": o["cls"], "seg_peer": seg_p, "cls_peer": cls_p}
        if kd is not None:
            out["kd"] = float(kd)
        return out


def build_pdnet(main_arch: str, peer_encoder: str, pretrained: bool = True, drop_rate: float = 0.2) -> PDNet:
    import segmentation_models_pytorch as smp

    from .nets import NetSpec, build_net

    if peer_encoder not in PEERS:
        raise ValueError(f"pdn peer '{peer_encoder}': choose from {', '.join(PEERS)}")
    main = build_net(NetSpec("m0", main_arch, ""), pretrained=pretrained, drop_rate=drop_rate)
    peer = smp.Segformer(encoder_name=peer_encoder, encoder_weights="imagenet" if pretrained else None, in_channels=3,
                         classes=1, aux_params={"classes": 6, "dropout": drop_rate, "pooling": "avg"})
    return PDNet(main, peer)


def _kd_class(student, teacher, t: float):
    return F.kl_div(F.log_softmax(student / t, dim=1), F.softmax(teacher.detach() / t, dim=1),
                    reduction="batchmean") * t * t


def _kd_mask(student, teacher, t: float):
    p = torch.sigmoid(teacher.detach() / t)
    q = student / t
    # binary KL(p || sigmoid(q)) per pixel = BCE(q, p) - H(p); H(p) has no gradient, it only makes the value a KL
    ent = -(p * torch.log(p.clamp_min(1e-6)) + (1 - p) * torch.log((1 - p).clamp_min(1e-6)))
    return (F.binary_cross_entropy_with_logits(q, p, reduction="none") - ent).mean() * t * t


def make_pdn_loss(seg_weight: float = 1.0, temperature: float = TEMPERATURE, weight: float = KD_WEIGHT):
    from segmentation_models_pytorch.losses import DiceLoss

    dice = DiceLoss(mode="binary", from_logits=True)

    def own(seg, cls, target, y):
        bce = F.binary_cross_entropy_with_logits(seg, target)
        dl = dice(seg, target)
        return F.cross_entropy(cls, y) + seg_weight * (bce + dl), bce, dl

    def loss(out: dict, mask, y):
        target = (mask > 0).float().unsqueeze(1)
        seg_m, cls_m = out["seg"].float(), out["cls"].float()
        seg_p, cls_p = out["seg_peer"].float(), out["cls_peer"].float()
        l_main, bce_m, dice_m = own(seg_m, cls_m, target, y)
        l_peer, bce_p, dice_p = own(seg_p, cls_p, target, y)
        parts = {"ce": F.cross_entropy(cls_m, y), "seg_bce": bce_m, "seg_dice": dice_m,
                 "peer_ce": F.cross_entropy(cls_p, y), "peer_seg": bce_p + dice_p}
        total = l_main + l_peer
        kd = float(out.get("kd", 0.0)) * weight
        if kd > 0:
            kc = _kd_class(cls_m, cls_p, temperature) + _kd_class(cls_p, cls_m, temperature)
            km = _kd_mask(seg_m, seg_p, temperature) + _kd_mask(seg_p, seg_m, temperature)
            total = total + kd * (kc + km)
            parts.update(kd_cls=kc, kd_mask=km)
        parts["kd_weight"] = torch.tensor(kd)
        return total, {k: float(v.detach()) for k, v in parts.items()}

    return loss


def postprocess_pdn(out: dict) -> dict:
    """The ConvNeXt U-Net's rule on the main network; p_peer and p_pair for the secondary rows."""
    p = torch.softmax(out["cls"].float(), dim=1)
    pp = torch.softmax(out["cls_peer"].float(), dim=1)
    conf = p[:, 1:]
    return {"conf": conf, "score": conf.sum(dim=1), "top_cls6": conf.argmax(dim=1) + 1,
            "fmap": torch.sigmoid(out["seg"].float()[:, 0]), "p_peer": pp, "p_pair": 0.5 * (p + pp)}
