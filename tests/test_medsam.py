"""Checks of the MedSAM refinement (Step 64, Analysis/36): src/femurseg/medsam.py. Tiny random SAM, no downloads.

Run with ``python tests/test_medsam.py`` or pytest.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from femurseg import medsam as MS  # noqa: E402

H, W = 128, 96


def test_box_of_margin_clip_and_empty():
    import numpy as np

    m = np.zeros((H, W), bool)
    assert MS.box_of(m, 0.1) is None
    m[40:60, 30:50] = True
    x0, y0, x1, y1 = MS.box_of(m, 0.1, min_px=0)
    assert (x0, y0, x1, y1) == (28.0, 38.0, 52.0, 62.0)
    m2 = np.zeros((H, W), bool)
    m2[0:5, 0:5] = True
    b = MS.box_of(m2, 0.5)
    assert b[0] == 0.0 and b[1] == 0.0 and b[2] <= W and b[3] <= H


def test_sam_frame_and_round_trip():
    import torch

    s, rh, rw = MS.sam_frame(768, 512)
    assert (rh, rw) == (1024, 683) and abs(s - 1024 / 768) < 1e-9
    gt = torch.zeros(1, 1, H, W)
    gt[..., 40:80, 20:60] = 1
    low = MS.target_lowres(gt, H, W)
    assert low.shape == (1, 1, 256, 256)
    back = MS.lowres_to_input(torch.logit(low.clamp(1e-4, 1 - 1e-4)), H, W)
    dice = 2 * ((back > 0) & (gt > 0)).sum() / ((back > 0).sum() + (gt > 0).sum())
    assert float(dice) > 0.9


def test_only_the_decoder_trains_and_refinement_shapes():
    import torch

    sam = MS.build_sam(tiny=True)
    train = {n.split(".")[0] for n, p in sam.named_parameters() if p.requires_grad}
    assert train == {"mask_decoder"}
    x = torch.randn(3, 3, H, W)
    prob = torch.zeros(3, 1, H, W)
    prob[0, :, 30:60, 20:40] = 0.9
    prob[2, :, 70:90, 50:70] = 0.8
    with torch.no_grad():
        ref, nb = MS.refine_masks(sam.eval(), x, prob)
    assert ref.shape == (3, 1, H, W) and nb == 2
    assert float(ref[1].abs().max()) == 0.0          # no predicted region -> no refined region


def test_refined_net_routes_oracle_unrefined_and_refined():
    import torch

    from femurseg.slg import build_slg

    torch.manual_seed(0)
    inner = build_slg("convnext_tiny.fb_in22k_ft_in1k", "A3", pretrained=False, scales=(32,)).eval()
    net = MS.build_refined(inner, MS.build_sam(tiny=True).eval()).eval()
    x = torch.randn(2, 3, H, W)
    gt = torch.zeros(2, 1, H, W)
    gt[..., 40:80, 30:60] = 1
    with torch.no_grad():
        a = inner(x)["cls"]
        assert torch.equal(net(x, refine=False)["cls"], a)
        assert torch.equal(net(x, gt=gt, tf_prob=1.0)["cls"], inner(x, gt=gt, tf_prob=1.0)["cls"])
        out = net(x)
    assert out["cls"].shape == (2, 6) and out["seg"].shape == (2, 1, H, W)


def test_decoder_finetune_lowers_the_loss():
    import numpy as np
    import torch

    from femurseg.torchdata import normalize

    rng = np.random.default_rng(0)
    imgs, masks = [], []
    for _ in range(6):
        img = rng.integers(0, 60, (H, W), dtype=np.uint8)
        m = np.zeros((H, W), bool)
        y, x = int(rng.integers(20, 80)), int(rng.integers(10, 50))
        m[y:y + 30, x:x + 25] = True
        img[m] = 220
        imgs.append(img)
        masks.append(m)
    sam = MS.build_sam(tiny=True)
    info = MS.finetune_decoder(sam, imgs, masks, torch.device("cpu"), normalize, epochs=6, seed=0, batch=3,
                               log=lambda t: None)
    assert info["femurs"] == 6 and info["optimizer_steps"] == 12
    assert info["curve"][-1]["loss"] < info["curve"][0]["loss"]
    assert not any(p.requires_grad for p in sam.parameters())


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
