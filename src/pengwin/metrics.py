"""Fragment metrics for PENGWIN X-ray, in the spirit of the challenge (Sang et al., IEEE TMI 2026), plus the
headroom breakdowns of Analysis/48 section 5.

Per image and per bone, ground-truth fragments are matched one-to-one to predicted fragments by maximum total IoU
(Hungarian assignment). An unmatched ground-truth fragment scores IoU 0; an unmatched prediction is a false
fragment. Fragment IoU of an image = mean over its ground-truth fragments; the dataset value = mean over images.
Anatomy IoU = IoU of the union of a bone's fragments, mean over the bones present in either.
The challenge also reports HD95 and ASSD; they are not needed for the headroom decision and are not computed here.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from .data import BONES

SIZE_BINS = ((0, 1500, "small (<1,500 px)"), (1500, 10000, "medium (1,500-10,000 px)"),
             (10000, 10 ** 9, "large (>10,000 px)"))
EIGHT = np.ones((3, 3), dtype=bool)


def fragments_from_channels(prob_or_mask: np.ndarray, thr: float = 0.5, min_area: int = 100) -> dict:
    """(6, H, W) probabilities or masks -> {bone: [bool mask, ...]}: the largest component of the primary channel
    plus every component of the secondary channel (8-connectivity) with at least min_area pixels."""
    out = {}
    for i, b in enumerate(BONES):
        frs = []
        prim = prob_or_mask[2 * i] > thr
        if prim.any():
            lab, n = ndimage.label(prim, structure=EIGHT)
            sizes = ndimage.sum(prim, lab, range(1, n + 1))
            j = int(np.argmax(sizes)) + 1
            if sizes[j - 1] >= min_area:
                frs.append(lab == j)
        sec = prob_or_mask[2 * i + 1] > thr
        if sec.any():
            lab, n = ndimage.label(sec, structure=EIGHT)
            sizes = ndimage.sum(sec, lab, range(1, n + 1))
            for j in range(1, n + 1):
                if sizes[j - 1] >= min_area:
                    frs.append(lab == j)
        out[b] = frs
    return out


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def match(gt: list[np.ndarray], pr: list[np.ndarray]):
    """Hungarian matching on IoU. Returns (iou per gt fragment, index of matched prediction or -1, n false)."""
    if not gt:
        return [], [], len(pr)
    if not pr:
        return [0.0] * len(gt), [-1] * len(gt), 0
    m = np.array([[_iou(g, p) for p in pr] for g in gt])
    r, c = linear_sum_assignment(-m)
    ious, idx = [0.0] * len(gt), [-1] * len(gt)
    used = set()
    for i, j in zip(r, c):
        if m[i, j] > 0:
            ious[i], idx[i] = float(m[i, j]), int(j)
            used.add(int(j))
    return ious, idx, len(pr) - len(used)


def image_metrics(gt_frags: dict, pr_frags: dict, overlap: np.ndarray) -> dict:
    """gt_frags: {bone: [(id, mask)]} from data.decode_label; pr_frags: {bone: [mask]}."""
    rec = {"frag_ious": [], "frag_areas": [], "false": 0, "fused": 0, "anat_ious": [],
           "ov_hit": 0, "ov_tot": 0, "nov_hit": 0, "nov_tot": 0, "n_gt": 0}
    for b in BONES:
        gt = [m for _, m in gt_frags.get(b, [])]
        pr = pr_frags.get(b, [])
        ious, idx, nfalse = match(gt, pr)
        rec["frag_ious"] += ious
        rec["frag_areas"] += [int(g.sum()) for g in gt]
        rec["false"] += nfalse
        rec["n_gt"] += len(gt)
        for g, j in zip(gt, idx):
            p = pr[j] if j >= 0 else np.zeros_like(g)
            rec["ov_hit"] += int((p & g & overlap).sum())
            rec["ov_tot"] += int((g & overlap).sum())
            rec["nov_hit"] += int((p & g & ~overlap).sum())
            rec["nov_tot"] += int((g & ~overlap).sum())
        # A prediction fused fragments when, besides the fragment it is matched to, it also holds at least half of
        # another fragment's pixels that lie OUTSIDE its matched fragment (legitimate overlap is not fusion).
        owner = {j: i for i, j in enumerate(idx) if j >= 0}
        for j, p in enumerate(pr):
            g0 = gt[owner[j]] if j in owner else np.zeros_like(p)
            for i, g in enumerate(gt):
                if j in owner and owner[j] == i:
                    continue
                rest = g & ~g0
                if rest.sum() and (p & rest).sum() >= 0.5 * rest.sum():
                    rec["fused"] += 1
                    break
        gu = np.logical_or.reduce(gt) if gt else None
        pu = np.logical_or.reduce(pr) if pr else None
        if gu is not None or pu is not None:
            shape = overlap.shape
            rec["anat_ious"].append(_iou(gu if gu is not None else np.zeros(shape, bool),
                                         pu if pu is not None else np.zeros(shape, bool)))
    return rec


def summarise(recs: list[dict]) -> dict:
    img_f = [np.mean(r["frag_ious"]) for r in recs if r["frag_ious"]]
    all_i = np.array([i for r in recs for i in r["frag_ious"]])
    all_a = np.array([a for r in recs for a in r["frag_areas"]])
    out = {
        "images": len(recs),
        "gt_fragments": int(sum(r["n_gt"] for r in recs)),
        "fragment_iou_image_mean": float(np.mean(img_f)) if img_f else None,
        "fragment_iou_pooled": float(all_i.mean()) if all_i.size else None,
        "anatomy_iou": float(np.mean([a for r in recs for a in r["anat_ious"]])) if recs else None,
        "false_fragments_per_image": float(np.mean([r["false"] for r in recs])) if recs else None,
        "fused_fragments_per_image": float(np.mean([r["fused"] for r in recs])) if recs else None,
        "recall_in_overlap": (sum(r["ov_hit"] for r in recs) / max(sum(r["ov_tot"] for r in recs), 1)),
        "recall_outside_overlap": (sum(r["nov_hit"] for r in recs) / max(sum(r["nov_tot"] for r in recs), 1)),
        "share_of_fragment_pixels_in_overlap": (sum(r["ov_tot"] for r in recs)
                                                / max(sum(r["ov_tot"] + r["nov_tot"] for r in recs), 1)),
        "fragment_iou_by_size": {},
    }
    for lo, hi, name in SIZE_BINS:
        sel = (all_a >= lo) & (all_a < hi)
        out["fragment_iou_by_size"][name] = {"n": int(sel.sum()),
                                             "iou": float(all_i[sel].mean()) if sel.any() else None}
    return out
