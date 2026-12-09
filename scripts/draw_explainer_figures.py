"""Explanatory diagrams of MaskGeo-Net for Analysis/25 and as drafts of the paper's method figures.

Draws (PNG, 200 dpi) into figures/explainer/:
  1_architecture.png        the whole network, new parts in orange
  2_region_pooling.png      module 1
  3_region_geometry.png     module 2 (the eight measurements on a soft outline)
  4_classification_head.png module 3
  5_training.png            teacher forcing schedule and end-to-end gradient flow
  6_cross_validation.png    five-fold cross-validation and the released test set
  7_deletion_test.png       the region-deletion test and its result
  8_outline_size_shift.png  why test Dice is capped (training vs test outline size)
  9_forest_macro_f1.png     paired macro-F1 differences against the ten baselines, three seeds (out of fold)

Numbers in the charts come from filed analyses (cited in each caption of Analysis/25); the schematic
pictures (outlines, bone) are drawings, labelled as such. Usage: python scripts/draw_explainer_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parents[1] / "figures" / "explainer"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00a888", "#8a8a8a"
INK, INK2, SURF = "#191919", "#666666", "#ffffff"
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})


def box(ax, x, y, w, h, text, color, fill=0.12, size=9.5, bold=False, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=matplotlib.colors.to_rgba(color, fill), ec=color, lw=1.6, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, p, q, color=INK2, ls="-", lw=1.4, rad=0.0, text=None, tpos=0.5, toff=(0, 0.12)):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        x = p[0] + (q[0] - p[0]) * tpos + toff[0]
        y = p[1] + (q[1] - p[1]) * tpos + toff[1]
        ax.text(x, y, text, ha="center", va="bottom", fontsize=8.2, color=INK2)


def canvas(w, h, xlim, ylim):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)


def legend_keys(ax, x, y, items):
    for i, (c, lab, ls) in enumerate(items):
        ax.add_patch(FancyBboxPatch((x, y - i * 0.42), 0.35, 0.25, boxstyle="round,pad=0.01",
                                    fc=matplotlib.colors.to_rgba(c, 0.12), ec=c, lw=1.6, ls=ls))
        ax.text(x + 0.5, y - i * 0.42 + 0.12, lab, va="center", fontsize=8.8, color=INK)


def fig_architecture():
    fig, ax = canvas(16, 7.8, (0, 16), (0, 7.8))
    ax.text(0.1, 7.7, "MaskGeo-Net: the whole network (one hip x-ray in, outline and class out)",
            fontsize=13, fontweight="bold", color=INK, va="top")
    # top row: the ConvNeXt U-Net
    box(ax, 0.2, 5.5, 1.8, 1.5, "INPUT\none hip crop\n512 × 768 px", GREY)
    box(ax, 2.5, 5.5, 2.6, 1.5, "ENCODER\nConvNeXt-Tiny (pretrained)\nimage → features\nat 4 sizes", BLUE)
    box(ax, 5.9, 5.5, 2.6, 1.5, "DECODER\nU-Net: rebuilds a\nfull-size map from\nthe 4 feature sizes", BLUE)
    box(ax, 9.3, 5.5, 2.8, 1.5, "OUTPUT 1\nfracture probability map m\n(mask = pixels with m ≥ 0.5)", BLUE)
    arrow(ax, (2.0, 6.25), (2.5, 6.25)); arrow(ax, (5.1, 6.25), (5.9, 6.25)); arrow(ax, (8.5, 6.25), (9.3, 6.25))
    # middle row: the three summaries
    box(ax, 2.5, 3.0, 2.6, 1.8, "GLOBAL CONTEXT c\naverage of ALL deepest\nfeatures\n(768 numbers)", BLUE)
    box(ax, 5.9, 3.0, 2.8, 1.8, "MODULE 1\nREGION POOLING r\naverage of the deepest\nfeatures INSIDE the mask,\n× confidence (768 numbers)", ORANGE, size=9)
    box(ax, 9.3, 3.0, 2.8, 1.8, "MODULE 2\nREGION GEOMETRY e_g\n8 measurements of the mask\n→ small layer\n(64 numbers)", ORANGE, size=9)
    arrow(ax, (3.8, 5.5), (3.8, 4.8), text="deepest (1/32)", toff=(0.75, -0.08))
    arrow(ax, (4.9, 5.5), (6.4, 4.8), text="deepest (1/32)", tpos=0.55, toff=(0.55, 0.0))
    arrow(ax, (9.8, 5.5), (8.3, 4.8), color=ORANGE, text="mask", tpos=0.5, toff=(0.05, 0.02))
    arrow(ax, (10.7, 5.5), (10.7, 4.8), color=ORANGE, text="mask", toff=(0.4, -0.08))
    # bottom row: the head and output 2
    box(ax, 5.9, 0.5, 6.2, 1.7, "MODULE 3   CLASSIFICATION HEAD\njoins [c, r, e_g] side by side (1,600 numbers)\n→ one linear layer → 6 class probabilities", ORANGE)
    box(ax, 12.8, 0.5, 3.0, 1.7, "OUTPUT 2\n6 class probabilities;\nfracture probability\n= 1 − P(no fracture)", ORANGE, fill=0.04)
    arrow(ax, (3.8, 3.0), (5.9, 1.35), rad=0.25)
    arrow(ax, (7.3, 3.0), (7.3, 2.2), color=ORANGE)
    arrow(ax, (10.7, 3.0), (10.7, 2.2), color=ORANGE)
    arrow(ax, (12.1, 1.35), (12.8, 1.35), color=ORANGE)
    # legend and training note
    legend_keys(ax, 12.85, 4.55, [(BLUE, "from the ConvNeXt U-Net (backbone)", "-"),
                                  (ORANGE, "new in MaskGeo-Net", "-")])
    ax.text(12.85, 3.35, "Training only (no boxes):\n• teacher forcing: early on, the\n  modules sometimes get the\n  TRUE outline\n• end to end: the class error\n  also trains decoder and encoder",
            fontsize=8.6, color=INK2, va="center")
    ax.text(0.2, 1.35, "Read it top to bottom:\n1. outline the fracture\n2. summarise the image,\n   the region, and its shape\n3. decide the class",
            fontsize=9, color=INK2, va="center")
    save(fig, "1_architecture.png")


def soft_blob(h=24, w=16, cy=9.0, cx=8.5, sy=3.2, sx=2.0, rho=0.45):
    yy, xx = np.mgrid[0:h, 0:w] + 0.5
    dy, dx = (yy - cy) / sy, (xx - cx) / sx
    z = (dy**2 - 2 * rho * dy * dx + dx**2) / (1 - rho**2)
    return np.clip(1.25 * np.exp(-0.5 * z) - 0.1, 0, 1)


def fig_region_pooling():
    fig, axes = plt.subplots(1, 4, figsize=(15, 5.0), gridspec_kw={"width_ratios": [1, 1, 1.25, 1.1]})
    fig.suptitle("Module 1 — Region pooling: \"look only where the fracture is\"", fontsize=13,
                 fontweight="bold", x=0.01, ha="left", color=INK)
    rng = np.random.default_rng(3)
    feat = rng.normal(size=(24, 16))
    m = soft_blob()
    ax = axes[0]
    ax.imshow(feat, cmap="Greys", interpolation="nearest")
    ax.set_title("a) deepest features: a 24 × 16 grid\n(each cell = 768 numbers)", fontsize=9.5, color=INK)
    ax.set_xticks([]); ax.set_yticks([])
    ax = axes[1]
    ax.imshow(m, cmap="Oranges", vmin=0, vmax=1, interpolation="nearest")
    ax.set_title("b) the network's own outline m,\naveraged to the same grid", fontsize=9.5, color=INK)
    ax.set_xticks([]); ax.set_yticks([])
    ax = axes[2]
    ax.imshow(feat, cmap="Greys", interpolation="nearest")
    ax.imshow(np.ma.masked_less(m, 0.02), cmap="Oranges", alpha=0.75, vmin=0, vmax=1, interpolation="nearest")
    ax.set_title("c) weight each cell by m and average:\nonly cells inside the outline count", fontsize=9.5, color=INK)
    ax.set_xticks([]); ax.set_yticks([])
    ax = axes[3]
    ax.axis("off")
    ax.text(0.0, 0.92, "How it is computed", fontsize=11, fontweight="bold", color=INK, va="top")
    ax.text(0.0, 0.80,
            "1. r̃ = Σ m(cell) × feature(cell) / Σ m(cell)\n"
            "     (a weighted average, 768 numbers)\n\n"
            "2. normalise r̃ (LayerNorm)\n\n"
            "3. multiply by the confidence q\n"
            "     q = mean of the 500 highest pixel\n"
            "     probabilities of m\n\n"
            "→ r (768 numbers) goes to the head\n\n"
            "No outline (healthy hip): q ≈ 0, so r ≈ 0:\n"
            "the head knows there is nothing to look at.\n\n"
            "Adds no learned weights.",
            fontsize=9.5, color=INK, va="top", family="DejaVu Sans")
    save(fig, "2_region_pooling.png")


def fig_region_geometry():
    fig = plt.figure(figsize=(15, 5.6))
    fig.suptitle("Module 2 — Region geometry: \"measure the fracture\" (8 numbers from the soft outline)",
                 fontsize=13, fontweight="bold", x=0.01, ha="left", color=INK)
    ax = fig.add_axes([0.02, 0.05, 0.3, 0.82])
    h, w = 120, 80
    m = soft_blob(h, w, cy=48, cx=40, sy=15, sx=9, rho=0.45)
    ax.imshow(np.full((h, w), 0.07), cmap="Greys", vmin=0, vmax=1)
    ax.imshow(np.ma.masked_less(m, 0.02), cmap="Oranges", alpha=0.85, vmin=0, vmax=1)
    yy, xx = np.mgrid[0:h, 0:w] + 0.5
    s = m.sum(); cy = (m * yy).sum() / s; cx = (m * xx).sum() / s
    sy = np.sqrt((m * (yy - cy) ** 2).sum() / s); sx = np.sqrt((m * (xx - cx) ** 2).sum() / s)
    rho = (m * (yy - cy) * (xx - cx)).sum() / s / (sy * sx)
    ax.plot(cx, cy, "o", color=INK, ms=6)
    ax.annotate("", (cx + 26, cy - 2 * sy), (cx + 26, cy + 2 * sy),
                arrowprops=dict(arrowstyle="<->", color=BLUE, lw=1.8))
    ax.text(cx + 28, cy, "height\n(4 × spread\nup-down)", color=BLUE, fontsize=8.5, va="center")
    ax.annotate("", (cx - 2 * sx, cy + 2 * sy + 9), (cx + 2 * sx, cy + 2 * sy + 9),
                arrowprops=dict(arrowstyle="<->", color=AQUA, lw=1.8))
    ax.text(cx, cy + 2 * sy + 13, "width (4 × spread left-right)", color=AQUA, fontsize=8.5, ha="center", va="top")
    ang = np.arctan2(rho * sy, sx)
    ax.plot([cx - 30 * np.cos(ang), cx + 30 * np.cos(ang)], [cy - 30 * np.sin(ang), cy + 30 * np.sin(ang)],
            "--", color=INK2, lw=1.2)
    ax.text(cx - 31, cy - 18, "orientation", fontsize=8.5, color=INK2)
    ax.text(cx + 3, cy - 4, "centroid", fontsize=8.5, color=INK)
    ax.set_title("A drawing of a predicted outline (soft map m)", fontsize=9.5, color=INK2)
    ax.set_xticks([]); ax.set_yticks([])
    ax2 = fig.add_axes([0.33, 0.05, 0.47, 0.82])
    ax2.axis("off")
    rows = [("1", "confidence q", "mean of top-500 probabilities", "is there a fracture at all?"),
            ("2", "mean probability", "how sure the outline is inside", "clear or faint fracture"),
            ("3", "area (log)", "summed probability / image size", "Evans grade: unstable = larger"),
            ("4", "centroid height", "weighted mean row", "location: neck high, subtroch. low"),
            ("5", "centroid side", "weighted mean column", "left or right part of the femur"),
            ("6", "height", "4 × weighted SD of rows", "Garden grade: displaced = taller"),
            ("7", "width", "4 × weighted SD of columns", "spread across the bone"),
            ("8", "orientation", "weighted row–column correlation", "direction of the fracture")]
    ax2.text(0, 0.97, "#   measurement        how (from m, smooth formulas)      what it tells",
             fontsize=8.6, fontweight="bold", color=INK, va="top", family="DejaVu Sans Mono")
    for i, (n, a, b, c) in enumerate(rows):
        ax2.text(0, 0.87 - i * 0.105, f"{n:<3} {a:<18} {b:<34} {c}", fontsize=8.2, color=INK, va="top",
                 family="DejaVu Sans Mono")
    ax3 = fig.add_axes([0.84, 0.05, 0.15, 0.82])
    ax3.set_xlim(0, 1); ax3.set_ylim(0, 1); ax3.axis("off")
    box(ax3, 0.05, 0.62, 0.9, 0.22, "8 numbers", ORANGE)
    box(ax3, 0.05, 0.33, 0.9, 0.2, "linear 8 → 64\n+ GELU", ORANGE)
    box(ax3, 0.05, 0.05, 0.9, 0.2, "e_g (64 numbers)\n→ classification head", ORANGE)
    arrow(ax3, (0.5, 0.62), (0.5, 0.53)); arrow(ax3, (0.5, 0.33), (0.5, 0.25))
    ax3.text(0.5, 0.92, "about 600 learned weights", ha="center", fontsize=8.5, color=INK2)
    save(fig, "3_region_geometry.png")


def fig_head():
    fig, ax = canvas(15, 5.2, (0, 15), (0, 5.2))
    ax.text(0.1, 5.0, "Module 3 — Classification head: reads the whole image, the fracture region and its measurements together",
            fontsize=12.5, fontweight="bold", color=INK, va="top")
    ax.add_patch(Rectangle((0.5, 3.2), 3.0, 0.45, fc=matplotlib.colors.to_rgba(BLUE, 0.25), ec=BLUE))
    ax.add_patch(Rectangle((3.5, 3.2), 3.0, 0.45, fc=matplotlib.colors.to_rgba(ORANGE, 0.25), ec=ORANGE))
    ax.add_patch(Rectangle((6.5, 3.2), 0.35, 0.45, fc=matplotlib.colors.to_rgba(ORANGE, 0.45), ec=ORANGE))
    ax.text(2.0, 3.85, "c: whole image (768)", ha="center", fontsize=9, color=INK)
    ax.text(5.0, 3.85, "r: inside the outline (768)", ha="center", fontsize=9, color=INK)
    ax.text(6.7, 3.85, "e_g (64)", ha="center", fontsize=9, color=INK)
    ax.text(3.7, 2.85, "joined side by side: 1,600 numbers", ha="center", fontsize=9, color=INK2)
    box(ax, 7.8, 2.95, 2.1, 0.95, "dropout 0.2 (training)\none linear layer\n1,600 → 6", ORANGE)
    arrow(ax, (6.9, 3.42), (7.8, 3.42))
    classes = ["No fracture", "Neck Garden I-II", "Neck Garden III-IV", "Pertroch. Evans I-II",
               "Pertroch. Evans III-V", "Subtrochanteric"]
    probs = [0.03, 0.08, 0.81, 0.04, 0.03, 0.01]
    for i, (c, p) in enumerate(zip(classes, probs)):
        y = 4.2 - i * 0.42
        ax.add_patch(Rectangle((12.2, y), 2.0 * p, 0.3, fc=ORANGE if i == 2 else matplotlib.colors.to_rgba(ORANGE, 0.35)))
        ax.text(12.15, y + 0.15, c, ha="right", va="center", fontsize=8.5, color=INK)
        ax.text(12.25 + 2.0 * p, y + 0.15, f"{p:.2f}", va="center", fontsize=8.5, color=INK)
    arrow(ax, (9.9, 3.42), (10.4, 3.42))
    ax.text(13.0, 4.6, "softmax → 6 probabilities (example)", ha="center", fontsize=9, color=INK2)
    ax.text(0.5, 1.6, "Decision (same rule for every model in the study):", fontsize=10, fontweight="bold", color=INK)
    ax.text(0.5, 1.15, "1. fracture probability = 1 − P(no fracture) = 0.97 in this example", fontsize=9.5, color=INK)
    ax.text(0.5, 0.75, "2. fracture if it is at or above the threshold chosen on the out-of-fold predictions (Youden's index)", fontsize=9.5, color=INK)
    ax.text(0.5, 0.35, "3. if fracture: the class is the most probable of the five fracture classes → here Neck Garden III-IV", fontsize=9.5, color=INK)
    save(fig, "4_classification_head.png")


def fig_training():
    fig = plt.figure(figsize=(15, 5.4))
    fig.suptitle("Training only — teacher forcing and end-to-end training", fontsize=13, fontweight="bold",
                 x=0.01, ha="left", color=INK)
    ax = fig.add_axes([0.05, 0.13, 0.34, 0.68])
    ep = np.arange(0, 61)
    p = np.clip(1 - ep / 30, 0, 1)
    ax.plot(ep, p, color=AQUA, lw=2)
    ax.fill_between(ep, 0, p, color=AQUA, alpha=0.12)
    ax.set_xlabel("epoch (60 in all)")
    ax.set_ylabel("chance the modules get the TRUE outline")
    ax.set_xlim(0, 60); ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.text(31, 0.55, "after epoch 30 the modules only\never see the network's own outline,\nexactly as at prediction time",
            fontsize=8.8, color=INK2)
    ax.set_title("a) Teacher forcing: training wheels removed over 30 epochs", fontsize=10, color=INK, loc="left")
    ax2 = fig.add_axes([0.45, 0.05, 0.54, 0.8])
    ax2.set_xlim(0, 10); ax2.set_ylim(0, 5); ax2.axis("off")
    ax2.set_title("b) End to end: the class error also teaches the outline", fontsize=10, color=INK, loc="left")
    box(ax2, 0.1, 2.0, 1.6, 1.0, "encoder", BLUE)
    box(ax2, 2.3, 3.3, 1.7, 1.0, "decoder →\noutline m", BLUE)
    box(ax2, 4.6, 2.0, 2.0, 1.0, "region pooling r\n+ geometry e_g", ORANGE)
    box(ax2, 7.2, 2.0, 1.4, 1.0, "head →\nclass", ORANGE)
    box(ax2, 7.0, 3.6, 2.8, 0.9, "losses: outline (BCE + Dice)\n+ class (cross-entropy)", GREY)
    arrow(ax2, (1.7, 2.6), (2.3, 3.6)); arrow(ax2, (4.0, 3.6), (4.8, 3.0)); arrow(ax2, (6.6, 2.5), (7.2, 2.5))
    arrow(ax2, (1.7, 2.3), (4.6, 2.3))
    arrow(ax2, (8.2, 3.0), (8.4, 3.6))
    arrow(ax2, (7.0, 4.05), (6.1, 3.0), color=ORANGE, ls="--", rad=0.25)
    arrow(ax2, (4.6, 2.9), (4.0, 3.5), color=ORANGE, ls="--", rad=-0.3)
    arrow(ax2, (2.3, 3.5), (1.4, 3.0), color=ORANGE, ls="--", rad=0.3)
    ax2.text(5.0, 0.7, "dashed: the class error flows back from the loss through r and e_g\ninto the decoder and encoder, so the outline learns to cover\nwhat matters for the class (not blocked = \"end to end\")",
             fontsize=8.8, color=INK2, ha="center")
    save(fig, "5_training.png")


def fig_cv():
    fig, ax = canvas(14, 6.0, (0, 14), (0, 6.0))
    ax.text(0.1, 5.85, "Five-fold cross-validation on the 1,043 training femurs, plus the released test set",
            fontsize=13, fontweight="bold", color=INK, va="top")
    for k in range(5):
        y = 4.6 - k * 0.8
        ax.text(0.3, y + 0.25, f"Model {k + 1}", fontsize=9.5, va="center", color=INK)
        for j in range(5):
            held = j == k
            ax.add_patch(Rectangle((1.4 + j * 1.25, y), 1.15, 0.5, fc=ORANGE if held else matplotlib.colors.to_rgba(BLUE, 0.25),
                                   ec=ORANGE if held else BLUE))
            ax.text(1.4 + j * 1.25 + 0.575, y + 0.25, "predict" if held else "train", ha="center", va="center",
                    fontsize=8.5, color=INK)
    for j in range(5):
        ax.text(1.4 + j * 1.25 + 0.575, 5.25, f"fold {j + 1}\n≈209 femurs", ha="center", fontsize=8, color=INK2)
    ax.text(4.5, 0.75, "Folds: grouped by x-ray (both femurs of one radiograph together), stratified by class,\nmade once (seed 2026) and used by every model",
            ha="center", fontsize=8.8, color=INK2)
    box(ax, 8.1, 3.3, 2.6, 1.7, "Out-of-fold predictions\nevery one of the 1,043 femurs\npredicted once by a model\nthat never saw it", ORANGE)
    arrow(ax, (7.65, 4.1), (8.1, 4.1))
    box(ax, 11.2, 3.3, 2.6, 1.7, "used to\n• choose the threshold\n• compute the main metrics\n• compare models (paired)", ORANGE, fill=0.05)
    arrow(ax, (10.7, 4.1), (11.2, 4.1))
    box(ax, 8.1, 0.6, 2.6, 1.8, "Released test set\n210 femurs, 146 x-rays\nnever used for any choice", GREY)
    box(ax, 11.2, 0.6, 2.6, 1.8, "each of the 5 models predicts it\n• \"one model\" = mean of\n   the 5 models' results\n• \"ensemble\" = their\n   probabilities averaged", GREY, fill=0.05, size=9)
    arrow(ax, (10.7, 1.5), (11.2, 1.5))
    save(fig, "6_cross_validation.png")


def bone(ax):
    ax.set_xlim(0, 10); ax.set_ylim(0, 15); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 10, 15, fc="#1f1f1f"))
    ax.add_patch(Ellipse((4.2, 11.6), 3.6, 3.6, fc="#bdbdbd"))
    ax.add_patch(Rectangle((4.2, 1.0), 2.4, 8.5, angle=8, fc="#bdbdbd"))
    ax.add_patch(Rectangle((3.6, 8.6), 3.6, 2.2, angle=-35, fc="#bdbdbd"))


def fig_deletion():
    fig = plt.figure(figsize=(15, 5.6))
    fig.suptitle("The region-deletion test: does the decision really depend on the predicted fracture region?",
                 fontsize=13, fontweight="bold", x=0.01, ha="left", color=INK)
    titles = ["a) original image\n(orange: predicted fracture region)", "b) DELETION: region replaced\nby a strongly blurred copy",
              "c) CONTROL: same shape blurred\nelsewhere on bone"]
    for i in range(3):
        ax = fig.add_axes([0.01 + i * 0.145, 0.1, 0.12, 0.72])
        bone(ax)
        if i == 0:
            ax.add_patch(Ellipse((5.0, 9.6), 2.2, 1.3, angle=-30, fc="none", ec=ORANGE, lw=2))
            ax.plot([4.2, 5.8], [9.9, 9.2], color="#111111", lw=1.6)
        if i == 1:
            ax.add_patch(Ellipse((5.0, 9.6), 2.2, 1.3, angle=-30, fc="#a9a9a9", ec="none"))
        if i == 2:
            ax.plot([4.2, 5.8], [9.9, 9.2], color="#111111", lw=1.6)
            ax.add_patch(Ellipse((5.3, 4.5), 2.2, 1.3, angle=-30, fc="#a9a9a9", ec="none"))
            ax.add_patch(Ellipse((5.3, 4.5), 2.2, 1.3, angle=-30, fc="none", ec=GREY, lw=1.5, ls="--"))
        ax.set_title(titles[i], fontsize=8.8, color=INK)
    ax = fig.add_axes([0.49, 0.15, 0.49, 0.66])
    groups = ["MaskGeo-Net\nseed 3026", "MaskGeo-Net\nseed 4026", "ConvNeXt U-Net (backbone,\ntraining set up for this test)"]
    dele = [70.9, 76.2, 48.8]
    ctrl = [0.9, 1.1, 1.4]
    x = np.arange(3)
    b1 = ax.bar(x - 0.19, dele, 0.36, color=ORANGE, label="fracture region blurred (deletion)")
    b2 = ax.bar(x + 0.19, ctrl, 0.36, color=GREY, label="same-sized region blurred elsewhere (control)")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}%", ha="center",
                    fontsize=9, color=INK)
    ax.set_xticks(x, groups)
    ax.set_ylabel("correct fracture decisions lost (%)")
    ax.set_ylim(0, 90)
    ax.grid(axis="y", alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8.8, loc="upper right")
    ax.set_title("Out of fold (1,043 femurs). Paired on femurs both got right: MaskGeo-Net loses\n"
                 "21.5 points (seed 3026) and 27.0 points (seed 4026) more than the backbone, p < .001",
                 fontsize=9.2, color=INK2, loc="left")
    fig.text(0.01, 0.02, "Panels a–c are drawings, not patient images. Bars: results/analysis/P_interp_s3026 and P_interp_s4026.",
             fontsize=8, color=INK2)
    save(fig, "7_deletion_test.png")


def fig_shift():
    fig, ax = plt.subplots(figsize=(10, 4.6))
    cls = ["Neck\nGarden I-II", "Neck\nGarden III-IV", "Pertroch.\nEvans I-II", "Pertroch.\nEvans III-V", "Subtroch."]
    train = [2.9, 4.8, 5.4, 8.6, 8.0]
    test = [1.9, 2.9, 5.7, 7.6, 9.5]
    x = np.arange(5)
    b1 = ax.bar(x - 0.19, train, 0.36, color=BLUE, label="training outlines (two radiologists)")
    b2 = ax.bar(x + 0.19, test, 0.36, color=ORANGE, label="test outlines (reviewed by a committee)")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15, f"{b.get_height():.1f}", ha="center",
                    fontsize=9, color=INK)
    ax.set_xticks(x, cls)
    ax.set_ylabel("median outline area (% of the crop)")
    ax.set_ylim(0, 11)
    ax.grid(axis="y", alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("Why no model reaches the article's test Dice: neck outlines are 35–40% smaller in the test set",
                 fontsize=11, fontweight="bold", color=INK, loc="left")
    fig.text(0.01, -0.02, "Source: Analysis/01 section 2.4 (released masks). Models trained on training-style outlines draw "
             "neck outlines about 1.8–2 times the test size.", fontsize=8, color=INK2)
    save(fig, "8_outline_size_shift.png")


BASELINES = [("S01_yolov8s_seg_1024", "YOLOv8s-seg 1024 (article's method)"), ("S02_yolov8s_seg_640", "YOLOv8s-seg 640"),
             ("S03_yolo11s_seg_1024", "YOLO11s-seg 1024"), ("S04_densenet121", "DenseNet-121 classifier"),
             ("S05_efficientnet_b4", "EfficientNet-B4 classifier"), ("S06_convnext_tiny", "ConvNeXt-Tiny classifier"),
             ("S07_unet_r34", "ResNet-34 U-Net"), ("S08_deeplabv3p_r34", "ResNet-34 DeepLabV3+"),
             ("S09_segformer_b2", "SegFormer-B2"), ("S10_m0_convnext_unet", "ConvNeXt U-Net (backbone)")]
SEEDS = [("A3_geometry", "P_A3_geometry_vs_baselines", "seed 2026"),
         ("A3_geometry_s3026", "P_A3_geometry_s3026_vs_baselines", "seed 3026"),
         ("A3_geometry_s4026", "P_A3_geometry_s4026_vs_baselines", "seed 4026")]


def fig_forest():
    import json
    root = Path(__file__).resolve().parents[1] / "results" / "analysis"
    fig, ax = plt.subplots(figsize=(11, 6.6))
    shades = [ORANGE, "#c4541c", "#f9a878"]
    offs = [-0.22, 0.0, 0.22]
    for si, (run, folder, label) in enumerate(SEEDS):
        comps = json.load(open(root / folder / "stats.json"))["comparisons"]
        for bi, (key, _) in enumerate(BASELINES):
            m = comps[f"{run} vs {key}"]["oof"]["macro_f1"]
            y = len(BASELINES) - 1 - bi + offs[si]
            sig = m["p_holm_family"] < 0.05
            ax.plot([m["diff_lo"], m["diff_hi"]], [y, y], color=shades[si], lw=2, solid_capstyle="round")
            ax.plot(m["diff"], y, "o", ms=7, mec=shades[si], mfc=shades[si] if sig else SURF, mew=1.6,
                    label=label if bi == 0 else None)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(range(len(BASELINES)), [n for _, n in BASELINES][::-1])
    ax.set_xlabel("macro-F1 of MaskGeo-Net minus macro-F1 of the baseline (out of fold, 1,043 femurs)")
    ax.grid(axis="x", alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="lower right", title="MaskGeo-Net training", title_fontsize=9)
    ax.set_title("Paired differences against the ten baselines, three seeds", fontsize=12, fontweight="bold",
                 color=INK, loc="left")
    fig.text(0.01, -0.03, "Line = 95% interval (cluster bootstrap over x-rays, 2,000 resamples). Filled dot = significant "
             "after Holm correction across the ten baselines (randomisation test, 5,000 swaps); open dot = not significant.\n"
             "Right of zero = MaskGeo-Net better. Source: results/analysis/P_A3_geometry*_vs_baselines/stats.json.",
             fontsize=8, color=INK2)
    save(fig, "9_forest_macro_f1.png")


def main():
    fig_architecture(); fig_region_pooling(); fig_region_geometry(); fig_head()
    fig_training(); fig_cv(); fig_deletion(); fig_shift(); fig_forest()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
