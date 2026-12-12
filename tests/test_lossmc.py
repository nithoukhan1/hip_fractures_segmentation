"""Checks of the mask-consistent margin loss (Analysis/38 section 5, Analysis/39, Step 67): src/femurseg/lossmc.py and
its hook in nets.make_loss / slg.make_slg_loss. Needs torch, timm, smp. No downloads.

Run with ``python tests/test_lossmc.py`` or pytest.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from femurseg import lossmc as LMC  # noqa: E402
from femurseg import nets as N  # noqa: E402

CONVNEXT = "convnext_tiny.fb_in22k_ft_in1k"
COUNTS = [290, 46, 203, 107, 159, 29]  # about one training part of a fold


def test_margins_and_weights_follow_the_paper():
    import numpy as np

    m = LMC.MarginLoss(COUNTS, 60)
    n = np.array(COUNTS, float)
    want_m = n ** -0.25 / (n ** -0.25).max() * 0.5
    assert np.allclose(m.margins, want_m) and abs(max(m.margins) - 0.5) < 1e-12
    assert int(np.argmax(m.margins)) == 5 and int(np.argmin(m.margins)) == 0  # rarest class, widest margin
    w = (1 - 0.999) / (1 - 0.999 ** n)
    assert np.allclose(m.weights, w / w.sum() * 6) and abs(sum(m.weights) - 6) < 1e-9
    assert m.drw_from == 46


def test_margin_loss_value_and_deferred_weights():
    import torch
    import torch.nn.functional as F

    torch.manual_seed(0)
    z = torch.randn(5, 6)
    y = torch.tensor([0, 1, 2, 5, 3])
    m = LMC.MarginLoss(COUNTS, 60)
    shift = torch.zeros(5, 6)
    shift[torch.arange(5), y] = torch.tensor(m.margins)[y]
    m.set_epoch(45)
    assert not m.drw
    assert torch.allclose(m(z, y), F.cross_entropy(z - shift, y))
    m.set_epoch(46)
    assert m.drw
    assert torch.allclose(m(z, y), F.cross_entropy(z - shift, y, weight=torch.tensor(m.weights)))
    assert float(m(z, y)) != float(F.cross_entropy(z, y))


def test_consistency_term():
    import torch
    import torch.nn.functional as F

    cls = torch.zeros(2, 6, requires_grad=True)
    seg = torch.full((2, 1, 8, 8), -6.0, requires_grad=True)
    out = {"cls": cls, "seg": seg}
    c = LMC.consistency(out)
    p_f = 1 - F.softmax(cls.detach(), 1)[:, 0]
    q = seg.detach().sigmoid().amax(dim=(1, 2, 3))
    want = F.binary_cross_entropy(p_f, q) + F.binary_cross_entropy(q, p_f)
    assert torch.allclose(c, want, atol=1e-6)
    c.backward()
    # class says fracture (p_f = 5/6), mask empty: the class is pushed towards "no fracture", the mask towards drawing
    assert cls.grad[:, 0].lt(0).all() and seg.grad.min() < 0
    agree = {"cls": torch.tensor([[-20.0, 20, 0, 0, 0, 0]]), "seg": torch.full((1, 1, 4, 4), 20.0)}
    assert float(LMC.consistency(agree)) < 1e-3


def test_default_loss_unchanged_and_hook_replaces_only_the_class_term():
    import torch

    torch.manual_seed(1)
    out = {"cls": torch.randn(3, 6), "seg": torch.randn(3, 1, 16, 16)}
    mask = torch.zeros(3, 16, 16, dtype=torch.long)
    mask[1, 4:9, 4:9] = 2
    y = torch.tensor([0, 2, 5])
    margin = LMC.MarginLoss(COUNTS, 60)
    for net in (f"m0:{CONVNEXT}", f"slg:{CONVNEXT}:A3"):
        spec = N.parse_net(net)
        t0, p0 = N.make_loss(spec)(out, mask, y)
        t1, p1 = N.make_loss(spec, cls_loss=margin)(out, mask, y)
        assert p0["seg_bce"] == p1["seg_bce"] and p0["seg_dice"] == p1["seg_dice"]
        assert abs((float(t1) - p1["ce"]) - (float(t0) - p0["ce"])) < 1e-5
        assert abs(p1["ce"] - float(margin(out["cls"], y))) < 1e-6 and p1["ce"] != p0["ce"]
        wrapped = LMC.wrap_consistency(N.make_loss(spec, cls_loss=margin), margin)
        t2, p2 = wrapped(out, mask, y)
        assert abs(float(t2) - (float(t1) + 0.1 * p2["cons"])) < 1e-5 and p2["drw"] == 0.0


def test_option_is_off_by_default():
    import train_net as T

    a = T.parse_args(["--net", f"m0:{CONVNEXT}", "--out", "/tmp/x"])
    assert a.lossmc is False


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
