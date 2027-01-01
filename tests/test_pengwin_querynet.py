"""Fragment Query Network (Step 80): targets, matching, loss, inference, augmentation."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pengwin import data as D  # noqa: E402
from pengwin import querynet as Q  # noqa: E402

H = W = 64
yy, xx = np.mgrid[:H, :W]


def disc(cy, cx, r):
    return ((yy - cy) ** 2 + (xx - cx) ** 2 < r * r).astype(np.uint8)


def frags_example():
    f = np.zeros((1, 3, 10, H, W), np.uint8)
    f[0, 1, 0] = disc(32, 32, 16)  # left hip, fragment 1
    f[0, 1, 1] = disc(32, 52, 6)   # left hip, fragment 2, touching fragment 1
    f[0, 0, 0] = disc(10, 10, 6)   # sacrum, fragment 1
    return torch.from_numpy(f)


def test_fragment_stack_matches_decoder():
    seg = np.zeros((H, W), np.uint32)
    seg |= disc(20, 20, 8).astype(np.uint32) << np.uint32(D.bit(2, 3))
    st = D.fragment_stack(seg)
    assert st.shape == (3, 10, H, W) and st[1, 2].sum() == disc(20, 20, 8).sum() and st.sum() == st[1, 2].sum()


def test_line_target_is_at_the_contact_only():
    line = Q.line_target(frags_example())[0].numpy()
    assert line.sum() > 0
    assert line[32, 46:50].any() and line[10, 10] == 0 and line[32, 20] == 0


def test_matching_recovers_permuted_slots_and_perfect_loss_is_small():
    f = frags_example().float()
    masks = torch.full((1, 30, H, W), -10.0)
    scores = torch.full((1, 30), -10.0)
    masks[0, 17] = f[0, 1, 0] * 20 - 10  # left-hip slot 7 holds fragment 1
    masks[0, 12] = f[0, 1, 1] * 20 - 10  # left-hip slot 2 holds fragment 2
    masks[0, 4] = f[0, 0, 0] * 20 - 10   # sacrum slot 4 holds its fragment
    scores[0, [17, 12, 4]] = 10.0
    qi, ti = Q.match(masks, scores, f)[0]
    assert dict(zip(qi, ti)) == {17: 10, 12: 11, 4: 0}
    p = Q._set_loss(masks, scores, f, [(qi, ti)])
    assert float(p["mask_dice"]) < 0.01 and float(p["score"]) < 0.01


def test_model_forward_and_loss_backward():
    torch.manual_seed(0)
    m = Q.FragmentQueryNet(pretrained=False)
    out = m(torch.zeros(1, 3, H, W))
    assert out["masks"].shape == (1, 30, H, W) and out["scores"].shape == (1, 30) and len(out["aux"]) == 2
    loss, parts = Q.query_loss(out, frags_example())
    loss.backward()
    assert np.isfinite(float(loss)) and "line" in parts and "bone" in parts
    for flags in ((False, True), (True, False)):
        out = Q.FragmentQueryNet(pretrained=False, anatomy_mask=flags[0], anatomy_queries=flags[1])(torch.zeros(1, 3, H, W))
        assert out["masks"].shape == (1, 30, H, W)


def test_inference_keeps_overlapping_fragments_and_drops_duplicates():
    f = frags_example()[0].numpy().reshape(30, H, W).astype(np.float32)
    masks = np.zeros((30, H, W), np.float32)
    scores = np.zeros(30, np.float32)
    masks[10], masks[11], masks[12] = f[10], f[11], f[10]  # slot 12 duplicates slot 10
    scores[[10, 11, 12]] = [0.9, 0.8, 0.7]
    fr = Q.fragments_from_slots(masks, scores, min_area=0)
    assert len(fr["LI"]) == 2 and fr["SA"] == [] and fr["RI"] == []


def test_gpu_augment_flip_swaps_hips_for_fragment_stacks():
    import pengwin_headroom as P

    g = torch.Generator().manual_seed(0)
    while True:  # find a seed whose first draw flips
        s = int(torch.randint(0, 10**6, (1,), generator=g))
        if torch.rand(1, generator=torch.Generator().manual_seed(s)) < 0.5:
            break
    t = frags_example().float()
    x = torch.zeros(1, 1, H, W)
    _, t2 = P.gpu_augment(x, t.clone(), torch.Generator().manual_seed(s))
    assert t2.shape == t.shape and t2[0, 2].sum() > 0 and t2[0, 1].sum() == 0  # left-hip fragments now right hip
