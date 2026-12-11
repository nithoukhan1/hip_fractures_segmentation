"""Checks of MaskGeo-Net on a SegFormer trunk (Step 61, Analysis/33): src/femurseg/slg.py with arch mit_b0 .. mit_b5.

Run with ``python tests/test_segformer_trunk.py`` or pytest. No downloads: every network is built without weights.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from femurseg import nets as N  # noqa: E402
from femurseg.slg import build_slg, make_slg_loss  # noqa: E402

H, W = 128, 96


def test_parse_accepts_segformer_runs():
    for v in ("A1", "A3"):
        s = N.parse_net(f"slg:mit_b2:{v}")
        assert (s.kind, s.arch, s.variant) == ("slg", "mit_b2", v)


def test_trunk_is_segformer_and_heads_have_the_right_width():
    import segmentation_models_pytorch as smp

    a3 = build_slg("mit_b0", "A3", pretrained=False, scales=(32,))
    a1 = build_slg("mit_b0", "A1", pretrained=False, scales=(32,))
    assert isinstance(a3.unet, smp.Segformer) and isinstance(a1.unet, smp.Segformer)
    c = a3.unet.encoder.out_channels[-1]           # 256 for mit_b0, 512 for mit_b2
    assert a3.fc.in_features == c + c + 64         # global context + region (1/32) + geometry embedding
    assert a1.fc.in_features == c                  # plain head: global context only
    assert not hasattr(a1, "region_norm") and not hasattr(a1, "geom_embed")


def test_forward_loss_backward_and_teacher_forcing():
    import torch

    torch.manual_seed(0)
    for v in ("A1", "A3"):
        net = build_slg("mit_b0", v, pretrained=False, scales=(32,))
        x = torch.randn(2, 3, H, W)
        gt = (torch.rand(2, 1, H, W) > 0.9).float()
        out = net(x, gt=gt, tf_prob=0.5)
        assert out["seg"].shape == (2, 1, H, W) and out["cls"].shape == (2, 6)
        assert ("geom" in out) == (v == "A3")
        loss = make_slg_loss(v)
        total, parts = loss(out, gt[:, 0].long(), torch.tensor([0, 3]))
        total.backward()
        assert torch.isfinite(total)
        g = [p.grad for p in net.unet.encoder.parameters() if p.grad is not None]
        assert g and all(torch.isfinite(t).all() for t in g)


def test_oracle_changes_the_a3_decision_only():
    import torch

    torch.manual_seed(0)
    x = torch.randn(1, 3, H, W)
    gt = torch.zeros(1, 1, H, W)
    gt[..., 40:80, 30:60] = 1
    for v, should_change in (("A1", False), ("A3", True)):
        net = build_slg("mit_b0", v, pretrained=False, scales=(32,)).eval()
        with torch.no_grad():
            own, oracle = net(x)["cls"], net(x, gt=gt, tf_prob=1.0)["cls"]
        assert (not torch.allclose(own, oracle)) == should_change, v


def test_convnext_only_parts_are_refused_on_segformer():
    for v in ("A3D", "A3F"):
        try:
            build_slg("mit_b0", v, pretrained=False)
        except ValueError:
            continue
        raise AssertionError(f"{v} on SegFormer should be refused")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
