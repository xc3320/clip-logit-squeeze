#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fig. 1 v4 - rebuilt from the user's Fig1_overview_v3_simplified.png layout.

Fixes applied vs v3 (plan section 6H):
  1. (b) title: 'oracle identity or label-free routing' (was: route by identity)
     + router box explicitly separates oracle (split identity) from deployable
       (label-free, direction-specific) decision.
  2. Feature f recoloured neutral grey (was purple = fused-output colour).
  3. Visual logits box now states 'novel rows = 0'.
  4. Router trigger marked 'direction-specific: fusion->base AND text->novel'.
  5. PROBLEM text softened: 'can be misclassified' (was 'is').
  6. ALL arrows are orthogonal (right-angle) polylines.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np

BLUE, LBLUE      = "#2563EB", "#DBEAFE"
ORANGE, LORANGE  = "#EA580C", "#FFEDD5"
TEAL, LTEAL      = "#0D9488", "#CCFBF1"
PURPLE, LPURPLE  = "#7C3AED", "#EDE9FE"
RED, LRED        = "#DC2626", "#FEE2E2"
GREY, DARK       = "#64748B", "#1E293B"
LINE, PALE       = "#94A3B8", "#F4F7FB"

fig, ax = plt.subplots(figsize=(17.0, 12.0), dpi=200)
fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
ax.set_xlim(0, 24)
ax.set_ylim(0, 17)
ax.axis("off")


def box(x, y, w, h, fc, ec, lw=1.6, rad=0.12, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle="round,pad=0.02,rounding_size=%s" % rad,
                 facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=2))


def label(x, y, s, fs=10.5, bold=False, color=DARK, ha="center", va="center"):
    ax.text(x, y, s, ha=ha, va=va, fontsize=fs, color=color,
            fontweight="bold" if bold else "normal", zorder=4)


def badge(x, y, w, h, s, fc, ec, fs=8.5, tc="white", rad=0.06):
    box(x, y, w, h, fc, ec, lw=0.8, rad=rad)
    label(x + w / 2, y + h / 2, s, fs=fs, bold=True, color=tc)


def ortho(points, color=GREY, lw=1.8, ms=13):
    """Right-angle polyline; arrow head only on the final segment.
    zorder=3 keeps arrows visible above the opaque section backgrounds (z=2).
    """
    xs = [p[0] for p in points[:-1]]
    ys = [p[1] for p in points[:-1]]
    if len(xs) >= 2:
        ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="round", zorder=3)
    (x0, y0), (x1, y1) = points[-2], points[-1]
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                mutation_scale=ms, shrinkA=0, shrinkB=0),
                zorder=3)


def bars(x, y, heights, colors, w=0.22, gap=0.10):
    for i, (h, c) in enumerate(zip(heights, colors)):
        ax.add_patch(Rectangle((x + i * (w + gap), y), w, h,
                               facecolor=c, edgecolor="none", zorder=3))


# ============================ TOP: PROBLEM ============================
box(0.55, 14.42, 22.65, 1.88, "#FFF5F3", "#FECACA", lw=1.2, rad=0.18)
badge(1.05, 15.05, 1.80, 0.65, "PROBLEM", RED, "#B91C1C", fs=9)

bars(3.20, 15.00, [0.62, 0.52, 0.42, 0.30, 0.22],
     [BLUE, BLUE, BLUE, ORANGE, ORANGE])
label(4.05, 15.92, "novel test image", fs=9.5, color=DARK)
ortho([(4.85, 15.30), (5.55, 15.30)], color=GREY)

bars(6.40, 15.00, [0.72, 0.62, 0.52, 0.28, 0.18],
     [BLUE, BLUE, BLUE, ORANGE, ORANGE])
label(7.25, 15.92, "after fusion", fs=9.5, color=DARK)

label(8.55, 15.35,
      "Novel logits are squeezed by the lifted base logits (\u2717) \u2014 "
      "a novel image can be misclassified as a base class.",
      fs=10.5, color="#B91C1C", ha="left")

# ============================ (a) GATING ============================
box(0.55, 6.40, 22.65, 7.60, PALE, "#D7E0EA", lw=1.2, rad=0.14)
badge(1.05, 13.15, 0.55, 0.55, "a", DARK, "#0F172A", fs=12, rad=0.10)
label(1.85, 13.43,
      "Scale-calibrated gating \u2014 make both branches commensurable before fusion",
      fs=12.5, bold=True, ha="left")
ax.plot([0.70, 23.50], [12.90, 12.90], color="#D7E0EA", lw=1.0, zorder=1)

# --- left column: image -> encoder -> feature ---
box(1.80, 10.20, 2.95, 2.35, "#F8FAFC", LINE, lw=1.6, rad=0.14)
rng = np.random.default_rng(7)
for r in range(4):
    for c in range(4):
        v = rng.uniform(0.25, 0.9)
        ax.add_patch(Rectangle((2.10 + c * 0.34, 11.02 + r * 0.34), 0.32, 0.32,
                     facecolor=(0.20, 0.40 + 0.45 * v, 0.50 + 0.40 * v),
                     edgecolor="white", linewidth=0.9, zorder=3))
label(3.275, 10.52, "Input image", fs=10.5, bold=True)

ortho([(3.275, 10.20), (3.275, 9.60)], color=GREY)

box(1.80, 8.25, 2.95, 1.35, "#EFF6FF", BLUE, lw=1.6, rad=0.12)
badge(2.05, 9.05, 0.90, 0.32, "FROZEN", GREY, LINE, fs=7.5, tc="white", rad=0.05)
label(3.275, 8.66, "CLIP image encoder", fs=10.5, bold=True)

ortho([(3.275, 8.25), (3.275, 7.65)], color=GREY)

box(1.80, 6.90, 2.95, 0.75, "#F1F5F9", GREY, lw=1.6, rad=0.11)   # FIX 2: neutral
label(3.275, 7.275, "Feature f", fs=10.5, bold=True)

# --- middle column: two logit branches ---
box(5.80, 10.05, 5.35, 1.70, LBLUE, BLUE, lw=1.8, rad=0.14)
badge(6.05, 11.22, 0.90, 0.32, "FROZEN", GREY, LINE, fs=7.5, rad=0.05)
label(8.475, 10.92, "Text logits", fs=11.5, bold=True)
label(8.475, 10.42, "base + novel classes \u00b7 bounded", fs=10, color="#475569")

box(5.80, 7.90, 5.35, 1.70, LORANGE, ORANGE, lw=1.8, rad=0.14)
badge(6.05, 9.07, 0.95, 0.32, "LEARNED", TEAL, TEAL, fs=7.5, rad=0.05)
label(8.475, 8.78, "Visual logits", fs=11.5, bold=True)
label(8.475, 8.35, "base support only \u00b7 novel rows = 0", fs=10, color="#475569")  # FIX 3
label(8.475, 8.08, "unbounded", fs=10, color="#475569")

# --- right column: calibration+gate, fused, still-squeezed note ---
box(12.20, 8.15, 5.10, 3.60, LTEAL, TEAL, lw=1.8, rad=0.14)
label(14.75, 11.25, "Per-sample calibration + gate", fs=11, bold=True)
box(12.45, 9.95, 2.20, 0.90, "white", TEAL, lw=1.1, rad=0.09)
label(13.55, 10.40, "z-score both\nbranches", fs=9.3)
box(14.85, 9.95, 2.20, 0.90, "white", TEAL, lw=1.1, rad=0.09)
label(15.95, 10.40, "gate by\nreliability", fs=9.3)
box(12.45, 8.42, 4.60, 1.20, "white", TEAL, lw=1.1, rad=0.09)
label(14.75, 9.02, "base: text + visual\nnovel: text only (g = 1)", fs=9.6)

box(18.10, 10.00, 3.90, 1.25, LPURPLE, PURPLE, lw=1.8, rad=0.13)
label(20.05, 10.75, "Fused logits", fs=11.5, bold=True)
label(20.05, 10.35, "commensurable", fs=9.8, color="#475569")

box(18.10, 8.15, 3.90, 1.55, LRED, RED, lw=1.3, rad=0.10, ls="--")
label(20.05, 8.93,
      "Still squeezed on novel \u2014 fusion can't fix\n"
      "who receives visual evidence. \u2192 (b)", fs=8.8, color="#B91C1C")

# --- orthogonal connections in (a) ---
# Feature f -> split -> two logits (right-angle)
ax.plot([4.75, 5.20], [7.275, 7.275], color=GREY, lw=1.8, zorder=3)
ortho([(5.20, 7.275), (5.20, 10.90), (5.80, 10.90)], color=BLUE)
ortho([(5.20, 7.275), (5.20, 8.75), (5.80, 8.75)], color=ORANGE)
# logits -> gate
ortho([(11.15, 10.90), (11.70, 10.90), (11.70, 10.45), (12.20, 10.45)], color=BLUE)
ortho([(11.15, 8.75), (11.70, 8.75), (11.70, 9.30), (12.20, 9.30)], color=ORANGE)
# gate -> fused
ortho([(17.30, 9.90), (17.70, 9.90), (17.70, 10.625), (18.10, 10.625)], color=PURPLE)

# ============================ (b) DECOUPLED ============================
box(0.55, 1.00, 22.65, 5.00, PALE, "#D7E0EA", lw=1.2, rad=0.14)
badge(1.05, 5.15, 0.55, 0.55, "b", DARK, "#0F172A", fs=12, rad=0.10)
label(1.85, 5.43,
      "Decoupled inference \u2014 oracle identity or label-free routing",  # FIX 1
      fs=12.5, bold=True, ha="left")
ax.plot([0.70, 23.50], [4.90, 4.90], color="#D7E0EA", lw=1.0, zorder=1)

box(1.10, 2.80, 3.80, 1.60, "#F8FAFC", LINE, lw=1.6, rad=0.13)
label(3.00, 3.75, "Test sample", fs=11, bold=True)
label(3.00, 3.25, "base or novel \u2014 split identity at eval", fs=9.5, color="#475569")

ortho([(4.90, 3.60), (5.60, 3.60)], color=GREY)

box(5.60, 2.60, 5.00, 2.00, LTEAL, TEAL, lw=1.8, rad=0.13)
label(8.10, 4.15, "Routing decision", fs=10.8, bold=True)
label(8.10, 3.68, "oracle = identity from benchmark split", fs=9.2, color="#475569")
label(8.10, 3.28, "deployable = label-free, direction-specific", fs=9.2, color="#475569")  # FIX 4
label(8.10, 2.88, "trigger: fusion\u2192base AND text\u2192novel", fs=9.2, color="#475569")

ax.plot([10.60, 11.00], [3.60, 3.60], color=GREY, lw=1.8, zorder=3)
ortho([(11.00, 3.60), (11.00, 4.05), (11.30, 4.05)], color=BLUE)
ortho([(11.00, 3.60), (11.00, 2.55), (11.30, 2.55)], color=ORANGE)

box(11.30, 3.40, 5.40, 1.30, LBLUE, BLUE, lw=1.8, rad=0.13)
badge(11.55, 4.15, 0.70, 0.36, "base", BLUE, BLUE, fs=8)
label(14.00, 4.10, "Fused logits", fs=11, bold=True)
label(14.00, 3.65, "keeps the visual gain", fs=9.6, color="#475569")

box(11.30, 1.90, 5.40, 1.30, LORANGE, ORANGE, lw=1.8, rad=0.13)
badge(11.55, 2.65, 0.70, 0.36, "novel", ORANGE, ORANGE, fs=8)
label(14.00, 2.60, "Text logits (= CLIP0)", fs=11, bold=True)
label(14.00, 2.15, "squeeze removed, novel intact", fs=9.6, color="#475569")

ortho([(16.70, 4.05), (17.30, 4.05), (17.30, 3.60), (17.90, 3.60)], color=BLUE)
ortho([(16.70, 2.55), (17.30, 2.55), (17.30, 3.18), (17.90, 3.18)], color=ORANGE)

box(17.90, 2.30, 4.90, 2.10, "#F8FAFC", GREY, lw=1.8, rad=0.13)
label(20.35, 4.00, "Prediction", fs=11, bold=True)
for x, sym, word, col in [(18.15, "\u2191", "Base", BLUE),
                          (19.70, "=", "Novel", ORANGE),
                          (21.25, "\u2191", "HM", TEAL)]:
    box(x, 2.55, 1.30, 1.05, "white", LINE, lw=1.1, rad=0.10)
    label(x + 0.65, 3.22, sym, fs=14, bold=True, color=col)
    label(x + 0.65, 2.80, word, fs=9.6, bold=True)

# ============================ LEGEND ============================
legend = [(1.00, BLUE, "base classes (16-shot)"),
          (6.60, ORANGE, "novel classes (no visual evidence)"),
          (14.30, TEAL, "calibration / routing (ours)"),
          (20.00, PURPLE, "fused output")]
for x, c, txt in legend:
    ax.add_patch(Rectangle((x, 0.24), 0.30, 0.30, facecolor=c,
                           edgecolor=c, linewidth=1.0, zorder=3))
    label(x + 0.40, 0.39, txt, fs=9.2, ha="left")

ax.savefig if False else None
plt.savefig("figures/fig1_v4.png", dpi=200, facecolor="white")
print("saved figures/fig1_v4.png")
