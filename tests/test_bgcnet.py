"""Unit tests of the Boundary-Guided Consensus Network (src/femurseg/bgcnet.py). CPU, no downloads.

    python -m pytest tests/test_bgcnet.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("segmentation_models_pytorch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from femurseg import bgcnet as BG  # noqa: E402
from femurseg.nets import build_net, make_loss, parse_net, postprocess  # noqa: E402


def disc(h=64, w=48, cy=32, cx=24, r=10):
    yy, xx = np.mgrid[:h, :w]
    return ((yy - cy) ** 2 + (xx - cx) ** 2 <= r * r).astype(np.float32)


def test_variants_parse_and_flags():
    assert set(BG.VARIANTS) == {"full", "train", "arch", "nofreq", "noedge", "nocouple"}
    assert BG.parse_variant("full") == dict(freq=True, edge=True, sdm=True, consensus=True, couple=True)
    assert not BG.parse_variant("train")["freq"] and not BG.parse_variant("train")["edge"]
    assert not BG.parse_variant("arch")["consensus"]
    assert parse_net("bgc:convnext_tiny:full").kind == "bgc"
    with pytest.raises(ValueError):
        parse_net("bgc:convnext_tiny:nothing")


def test_signed_distance_close_to_euclidean():
    import cv2

    m = disc()
    sd = BG.signed_distance(torch.from_numpy(m)[None, None], cap=20)[0, 0].numpy()
    inside = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    outside = cv2.distanceTransform((1 - m).astype(np.uint8), cv2.DIST_L2, 5)
    ref = np.where(m > 0, -(inside - 0.5), outside - 0.5)
    near = np.abs(ref) < 15
    assert np.all(np.sign(sd[near]) == np.sign(ref[near]))
    assert np.abs(sd[near] - ref[near]).max() <= 2.0          # octagonal vs Euclidean, within 2 px at 15 px
    assert sd[m > 0].max() < 0 and sd[m == 0].min() > 0
    empty = BG.signed_distance(torch.zeros(1, 1, 16, 16), cap=7)
    assert torch.all(empty == 7)


def test_soft_and_edge_targets():
    sd = BG.signed_distance(torch.from_numpy(disc(r=20))[None, None], cap=32)
    t = BG.soft_target(sd)
    assert float(t.min()) >= 0 and float(t.max()) <= 1
    assert torch.all(t[sd < -BG.BAND] == 1) and torch.all(t[sd > BG.BAND] == 0)
    band = (sd.abs() <= BG.BAND)
    assert float(t[band].min()) > 0 and float(t[band].max()) < 1
    e = BG.edge_target(sd)
    assert e.sum() > 0 and torch.all(e[sd.abs() > BG.EDGE_HALF] == 0)


def test_correction_only_inside_band_and_coupling():
    m = torch.from_numpy(disc(r=14))[None, None]
    full = BG.ConsensusTargets(BG.parse_variant("full"))
    base = full(m)
    assert base["n_changed"] == 0 and torch.all(base["weight"] == 1)
    # a teacher that is sure the whole image is fracture: only background pixels in the band may change
    tp = torch.full_like(m, 0.99)
    cor = full(m, tp, corrected=True)
    sd = BG.signed_distance(m, 32)
    assert cor["n_changed"] > 0
    assert torch.all(cor["mask"][sd > BG.BAND] == 0)                  # outside the band: unchanged
    assert torch.all(cor["mask"][(sd > 0) & (sd <= BG.BAND)] == 1)    # band background -> fracture
    assert not torch.equal(cor["edge"], base["edge"])                # coupling: border of the corrected target
    raw = BG.ConsensusTargets(BG.parse_variant("nocouple"))(m, tp, corrected=True)
    assert torch.equal(raw["edge"], base["edge"]) and torch.all(raw["weight"] == 1)
    unsure = full(m, torch.full_like(m, 0.5), corrected=True)        # an unsure teacher changes nothing
    assert unsure["n_changed"] == 0 and float(unsure["weight"][sd.abs() <= BG.BAND].max()) == 0
    hard = BG.ConsensusTargets(BG.parse_variant("arch"))(m, tp, corrected=True)
    assert set(torch.unique(hard["mask"]).tolist()) <= {0.0, 1.0} and hard["n_changed"] == 0


def test_identity_at_initialisation_and_outputs():
    torch.manual_seed(0)
    for v in ("full", "train"):
        spec = parse_net(f"bgc:convnext_tiny:{v}")
        net = build_net(spec, pretrained=False).eval()
        x = torch.randn(2, 3, 96, 64)
        with torch.no_grad():
            out = net(x)
            seg, cls = net.unet(x)                    # the ConvNeXt U-Net path alone
        assert torch.allclose(out["seg"], seg, atol=1e-5) and torch.allclose(out["cls"], cls, atol=1e-5)
        assert out["sdm"].shape == out["seg"].shape and out["bnd"].shape == out["seg"].shape
        pp = postprocess(spec, out)
        assert pp["fmap"].shape == (2, 96, 64) and pp["conf"].shape == (2, 5)
        assert ("aux_seg" in out) == (v == "full")


def test_training_step_and_teacher():
    torch.manual_seed(0)
    spec = parse_net("bgc:convnext_tiny:full")
    net = build_net(spec, pretrained=False).train()
    teacher = BG.Teacher(net, decay=0.5)
    x = torch.randn(2, 3, 96, 64)
    mask = torch.zeros(2, 96, 64, dtype=torch.long)
    mask[0, 30:60, 20:44] = 2
    y = torch.tensor([2, 0])
    out = net(x)
    assert "cons_seg" in out and out["cons_seg"].shape[-2:] == (72, 48)
    loss, parts = make_loss(spec)(out, mask, y)
    assert torch.isfinite(loss) and {"ce", "seg_bce", "seg_dice", "sdm", "bnd", "bdou", "aux_seg", "aux_bnd",
                                     "cons"} <= set(parts)
    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    loss.backward()
    opt.step()
    before = [p.clone() for p in teacher.model.parameters()]
    teacher.update(net)
    after = list(teacher.model.parameters())
    student = list(net.parameters())
    i = next(j for j, (a, b) in enumerate(zip(before, student)) if not torch.equal(a, b))
    assert torch.allclose(after[i], 0.5 * before[i] + 0.5 * student[i])
    net.cons_active = False
    assert "cons_seg" not in net(x)


def test_boundary_dou_perfect_and_wrong():
    t = torch.from_numpy(disc())[None, None]
    assert float(BG.boundary_dou(t, t)) < 1e-6
    assert float(BG.boundary_dou(torch.zeros_like(t), t)) > 0.9
