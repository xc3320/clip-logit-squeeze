#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fig. 1 - clean overview of SCG.
Design rules (per user feedback):
  * NO equations in the figure -- formulas live in the manuscript text.
  * Short labels only (<= 2 lines per box).
  * Generous spacing; every text is centered inside its own box.
  * Top-to-bottom flow: image -> encoder -> two logit branches -> calibration
    + gate -> fused logits -> identity routing -> prediction.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
import numpy as np

# ---------- palette ----------
BLUE, LBLUE     = "#2563EB", "#DBEAFE"   # base / text stream
ORANGE, LORANGE = "#D97706", "#FEF3C7"   # novel / visual stream
TEAL, LTEAL     = "#0D9488", "#CCFBF1"   # calibration / routing
PURPLE, LPURPLE = "#7C3AED", "#EDE9FE"   # fused / output
RED, LRED       = "#DC2626", "#FEE2E2"   # the squeeze problem
DARK, GREY      = "#1F2937", "#9CA3AF"

fig, ax = plt.subplots(figsize=(16, 13), dpi=200)
ax.set_xlim(0, 16)
ax.set_ylim(0, 13)
ax.axis("off")


def box(x, y, w, h, text, fc, ec, fs=11, bold=True, lw=1.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=DARK,
            fontweight="bold" if bold else "normal", zorder=3)


def arrow(x1, y1, x2, y2, color=GREY, rad=0.0, ms=13, lw=1.7):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                 arrowstyle="-|>", mutation_scale=ms,
                                 color=color, linewidth=lw,
                                 connectionstyle=f"arc3,rad={rad}", zorder=1))


def neural_net(x, y, w, h):
    """Small neural-net glyph: 3 fully connected layers."""
    layers = [4, 5, 4]
    xs = np.linspace(x + 0.25, x + w - 0.25, 3)
    pts = []
    for cx, n in zip(xs, layers):
        ys = np.linspace(y + 0.12, y + h - 0.12, n)
        pts.append([(cx, float(t)) for t in ys])
    for a, b in zip(pts[:-1], pts[1:]):
        for (x1, y1) in a:
            for (x2, y2) in b:
                ax.plot([x1, x2], [y1, y2], color="#B8C4D2", lw=0.5, zorder=1)
    for li, layer in enumerate(pts):
        c = "#93C5FD" if li < 2 else BLUE
        for (cx, cy) in layer:
            ax.add_patch(Circle((cx, cy), 0.075, facecolor=c,
                                edgecolor=BLUE, linewidth=0.7, zorder=3))


def image_pixels(x, y, cell=0.30):
    """4x4 pixelated input-image glyph."""
    rng = np.random.default_rng(7)
    for r in range(4):
        for c in range(4):
            v = rng.uniform(0.25, 0.9)
            ax.add_patch(Rectangle((x + c * cell, y + r * cell), cell, cell,
                                   facecolor=(0.15, 0.35 + 0.5 * v, 0.55 + 0.4 * v),
                                   edgecolor="white", linewidth=0.8, zorder=3))


# ---------- title ----------
ax.text(8, 12.55, "SCG: Scale-Calibrated Gating with Decoupled Inference",
        fontsize=15.5, fontweight="bold", ha="center", color=DARK)

# =====================================================================
# Row A : image -> frozen CLIP encoder -> feature f
# =====================================================================
box(0.55, 10.55, 2.05, 1.55, "", LBLUE, BLUE)          # image frame
image_pixels(0.85, 10.83)
ax.text(1.58, 10.42, "Input image", fontsize=10.5, ha="center",
        fontweight="bold", color=DARK)

box(3.35, 10.50, 3.85, 1.65, "", LTEAL, TEAL)          # encoder frame
neural_net(3.55, 10.68, 3.45, 0.92)
ax.text(5.28, 11.82, "Frozen CLIP image encoder", fontsize=10.5,
        ha="center", fontweight="bold", color=DARK)

box(8.05, 10.88, 1.75, 0.90, "Feature f", LPURPLE, PURPLE, fs=11)

arrow(2.60, 11.32, 3.35, 11.32, color=GREY)
arrow(7.20, 11.32, 8.05, 11.32, color=GREY)

# Problem box (right)
box(10.35, 10.50, 5.10, 1.65,
    "Problem: novel logits are squeezed\nby the lifted base logits   (\u2717)",
    LRED, RED, fs=10.5)

# =====================================================================
# Row B : two logit branches
# =====================================================================
ax.text(0.55, 9.95, "(a)  Scale-calibrated gating", fontsize=11.5,
        fontweight="bold", color=DARK, ha="left")

box(1.35, 8.45, 6.15, 1.25,
    "Text logits\n(base + novel classes)", LBLUE, BLUE, fs=11)
box(8.50, 8.45, 6.15, 1.25,
    "Visual logits\n(base support only)", LORANGE, ORANGE, fs=11)

arrow(8.35, 10.88, 4.42, 9.70, color=BLUE, rad=-0.10)
arrow(9.50, 10.88, 11.57, 9.70, color=ORANGE, rad=0.10)

# =====================================================================
# Row C : calibration + reliability gate -> fused logits
# =====================================================================
box(5.00, 6.35, 6.00, 1.30,
    "Per-sample calibration\n+ reliability gate", LTEAL, TEAL, fs=11)

arrow(4.42, 8.45, 6.75, 7.65, color=BLUE, rad=0.10)
arrow(11.57, 8.45, 9.25, 7.65, color=ORANGE, rad=-0.10)

box(6.15, 4.75, 3.70, 0.95, "Fused logits", LPURPLE, PURPLE, fs=11.5)
arrow(8.00, 6.35, 8.00, 5.70, color=PURPLE)

# =====================================================================
# Row D : decoupled inference
# =====================================================================
ax.text(0.55, 4.25, "(b)  Decoupled inference", fontsize=11.5,
        fontweight="bold", color=DARK, ha="left")

box(0.60, 2.35, 2.30, 1.10, "Identity\nrouter", LTEAL, TEAL, fs=11)
box(3.70, 2.60, 4.10, 0.90, "base  \u2192  fused logits", LBLUE, BLUE, fs=10.5)
box(3.70, 1.35, 4.10, 0.90, "novel  \u2192  text logits (= CLIP0)",
    LORANGE, ORANGE, fs=10.2)
box(9.20, 1.95, 4.85, 1.35,
    "Base \u2191     Novel intact     HM \u2191", LPURPLE, PURPLE, fs=11.5)

arrow(2.90, 2.90, 3.70, 3.05, color=BLUE)
arrow(2.90, 2.75, 3.70, 1.80, color=ORANGE)
arrow(7.80, 3.05, 9.20, 2.85, color=BLUE)
arrow(7.80, 1.80, 9.20, 2.40, color=ORANGE)

# ---------- legend ----------
ax.add_patch(Rectangle((0.75, 0.45), 0.30, 0.30, facecolor=LTEAL,
                       edgecolor=TEAL, linewidth=1.2))
ax.text(1.15, 0.60, "Frozen / fixed", fontsize=9.5, va="center", color=DARK)
ax.add_patch(Rectangle((3.55, 0.45), 0.30, 0.30, facecolor=LORANGE,
                       edgecolor=ORANGE, linewidth=1.2))
ax.text(3.95, 0.60, "Learned on base support", fontsize=9.5,
        va="center", color=DARK)

plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
plt.savefig("figures/fig1_combined.png", dpi=300, bbox_inches="tight",
            facecolor="white")
print("saved figures/fig1_combined.png")
