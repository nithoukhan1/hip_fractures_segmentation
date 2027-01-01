"""PENGWIN X-ray helpers (Step 78): label decoding, primary + secondary encoding and the headroom metrics."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pengwin import data as D  # noqa: E402
from pengwin import metrics as PM  # noqa: E402

H = W = 128
yy, xx = np.mgrid[:H, :W]


def disc(cy, cx, r):
    return (yy - cy) ** 2 + (xx - cx) ** 2 < r * r


def label(parts):
    seg = np.zeros((H, W), np.uint32)
    for m, cat, frag in parts:
        seg |= m.astype(np.uint32) << np.uint32(D.bit(cat, frag))
    return seg


def test_bits_and_decoding():
    assert D.bit(1, 1) == 1 and D.bit(2, 1) == 11 and D.bit(3, 10) == 30
    seg = label([(disc(40, 40, 20), 1, 1), (disc(40, 90, 20), 2, 1), (disc(50, 95, 8), 2, 2)])
    gt = D.decode_label(seg)
    assert [f for f, _ in gt["SA"]] == [1] and [f for f, _ in gt["LI"]] == [1, 2] and gt["RI"] == []
    assert D.overlap_map(seg).sum() == (disc(40, 90, 20) & disc(50, 95, 8)).sum()


def test_perfect_prediction_scores_one():
    seg = label([(disc(40, 40, 20), 1, 1), (disc(40, 90, 20), 2, 1), (disc(50, 95, 8), 2, 2)])
    gt = D.decode_label(seg)
    pr = {b: [m for _, m in gt[b]] for b in gt}
    s = PM.summarise([PM.image_metrics(gt, pr, D.overlap_map(seg))])
    assert s["fragment_iou_image_mean"] == 1.0
    assert s["false_fragments_per_image"] == 0 and s["fused_fragments_per_image"] == 0
    assert s["recall_in_overlap"] == 1.0


def test_encoding_fuses_touching_secondaries_and_counts_false():
    # two secondary fragments of the left hip that touch: connected components cannot separate them
    seg = label([(disc(64, 64, 40), 2, 1), (disc(64, 20, 12), 2, 2), (disc(64, 40, 12), 2, 3)])
    gt = D.decode_label(seg)
    t = D.targets_from_label(gt, seg.shape)
    pr = PM.fragments_from_channels(t.astype(np.float32), min_area=0)
    assert len(pr["LI"]) == 2  # primary + one fused secondary
    rec = PM.image_metrics(gt, pr, D.overlap_map(seg))
    assert rec["fused"] == 1 and rec["false"] == 0
    extra = {b: [m for _, m in gt[b]] for b in gt}
    extra["SA"].append(disc(10, 10, 6))
    assert PM.image_metrics(gt, extra, D.overlap_map(seg))["false"] == 1


def test_targets_primary_is_largest():
    seg = label([(disc(64, 64, 10), 3, 1), (disc(64, 64, 30), 3, 2)])
    t = D.targets_from_label(D.decode_label(seg), seg.shape)
    assert t[4].sum() == disc(64, 64, 30).sum()  # right hip primary channel holds fragment 2, the largest


def test_epoch_sampler_full_pass_and_repeatable():
    s1, s2 = D.EpochSampler(10, 0, 5), D.EpochSampler(10, 0, 5)
    e1a, e1b = list(s1), list(s1)
    assert sorted(i % 10 for i in e1a) == list(range(10))  # every view once
    assert all(i // 10 == 1 for i in e1b) and [i % 10 for i in e1a] != [i % 10 for i in e1b]  # new order each epoch
    assert list(s2) == e1a and list(s2) == e1b  # same seed, same order
    assert len(list(D.EpochSampler(10, 4, 5))) == 4
