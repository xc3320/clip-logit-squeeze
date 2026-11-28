#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fig. 1 v5 - textured cards, decorated labels, tighter layout.
Based on v4 (all five scientific fixes + orthogonal arrows retained).
Changes:
  * Cards: soft drop shadow + top highlight strip + left accent bar.
  * Labels: title + subtitle + small icon markers + colour-highlighted keywords.
  * Sections compressed; cards enlarged to fill space (less empty area).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
import numpy as np

BLUE, LBLUE      = "#2563EB", "#DBEAFE"
ORANGE, LORANGE  = "#EA580C", "#FFEDD5"
TEAL, LTEAL      = "#0D9488", "#CCFBF1"
PURPLE, LPURPLE  = "#7C3AED", "#EDE9FE"
RED, LRED        = "#DC2626", "#FEE2E2"
GREY, DARK       = "#64748B", "#1E293B"
LINE, PALE, MUTED = "#94A3B8", "#F4F7FB", "#475569"

fig, ax = plt.subplots(figsize=(17.6, 11.9), dpi=200)
fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
ax.set_xlim(0, 24)
ax.set_ylim(0, 14.5)
ax.axis("off")


def section(x, y, w, h):
    """Section background at the very bottom layer."""
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle="round,pad=0.02,rounding_size=0.16",
                 facecolor=PALE, edgecolor="#D7E0EA", linewidth=1.2, zorder=0))


def card(x, y, w, h, fc, ec, lw=1.8, rad=0.15, accent=True, shadow=True):
    """Textured card: shadow -> face -> highlight strip -> accent bar."""
    if shadow:
        ax.add_patch(FancyBboxPatch((x + 0.05, y - 0.09), w, h,
                     boxstyle="round,pad=0.02,rounding_size=%s" % rad,
                     facecolor="#0F172A", alpha=0.13, edgecolor="none", zorder=1))
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle="round,pad=0.02,rounding_size=%s" % rad,
                 facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2))
    ax.add_patch(FancyBboxPatch((x + 0.14, y + h - 0.17), w - 0.28, 0.07,
                 boxstyle="round,pad=0,rounding_size=0.03",
                 facecolor="white", alpha=0.62, edgecolor="none", zorder=2.2))
    if accent:
        ax.add_patch(Rectangle((x + 0.08, y + 0.20), 0.07, h - 0.40,
                     facecolor=ec, edgecolor="none", zorder=2.4))


def badge(x, y, w, h, s, fc, ec=None, fs=8, tc="white"):
    ax.add_patch(FancyBboxPatch((x + 0.03, y - 0.05), w, h,
                 boxstyle="round,pad=0.01,rounding_size=0.06",
                 facecolor="#0F172A", alpha=0.16, edgecolor="none", zorder=2))
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle="round,pad=0.01,rounding_size=0.06",
                 facecolor=fc, edgecolor=ec or fc, linewidth=0.8, zorder=3))
    ax.text(x + w / 2, y + h / 2, s, ha="center", va="center", fontsize=fs,
            fontweight="bold", color=tc, zorder=4)


def txt(x, y, s, fs=10, bold=False, color=DARK, ha="center", va="center"):
    ax.text(x, y, s, ha=ha, va=va, fontsize=fs, color=color,
            fontweight="bold" if bold else "normal", zorder=4)


def ortho(points, color=GREY, lw=1.9, ms=14):
    """Right-angle polyline; arrow head on final segment; above backgrounds."""
    xs = [p[0] for p in points[:-1]]
    ys = [p[1] for p in points[:-1]]
    if len(xs) >= 2:
        ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="round", zorder=3)
    (x0, y0), (x1, y1) = points[-2], points[-1]
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                mutation_scale=ms, shrinkA=0, shrinkB=0),
                zorder=3)


def bars(x, y, heights, colors, w=0.24, gap=0.11):
    for i, (h, c) in enumerate(zip(heights, colors)):
        ax.add_patch(Rectangle((x + i * (w + gap), y), w, h,
                     facecolor=c, edgecolor="white", linewidth=0.6, zorder=4))


def mini_stripes(x, y, color, n=4, w=0.16, h=0.10, gap=0.05):
    for i in range(n):
        ax.add_patch(Rectangle((x + i * (w + gap), y), w, h,
                     facecolor=color, alpha=0.35 + 0.65 * i / max(n - 1, 1),
                     edgecolor="none", zorder=4))


# ===================== TOP: PROBLEM =====================
section(0.60, 12.10, 22.80, 2.00)
ax.add_patch(FancyBboxPatch((0.60, 12.10), 22.80, 2.00,
             boxstyle="round,pad=0.02,rounding_size=0.16",
             facecolor="#FFF5F3", edgecolor="#FECACA", linewidth=1.2, zorder=0.5))
badge(1.10, 12.78, 1.90, 0.62, "PROBLEM", RED, "#B91C1C", fs=9.5)
txt(2.05, 12.40, "failure mode", fs=8.2, color="#B91C1C")

bars(3.30, 12.62, [0.62, 0.52, 0.42, 0.30, 0.22],
     [BLUE, BLUE, BLUE, ORANGE, ORANGE])
txt(4.12, 13.55, "novel test image", fs=9.2, color=MUTED)
ortho([(4.85, 13.02), (5.55, 13.02)], color=GREY)

bars(5.90, 12.62, [0.72, 0.62, 0.52, 0.28, 0.18],
     [BLUE, BLUE, BLUE, ORANGE, ORANGE])
txt(6.72, 13.55, "after fusion", fs=9.2, color=MUTED)

txt(7.90, 13.10,
    "Novel logits squeezed by lifted base logits (\u2717) \u2014 "
    "a novel image can be misclassified as a base class.",
    fs=10.4, color="#B91C1C", ha="left")

# ===================== (a) GATING =====================
section(0.60, 5.90, 22.80, 5.90)
badge(1.10, 10.95, 0.62, 0.55, "a", DARK, "#0F172A", fs=12)
txt(1.95, 11.23,
    "Scale-calibrated gating \u2014 make both branches commensurable before fusion",
    fs=12.5, bold=True, ha="left")
ax.plot([0.75, 23.25], [10.82, 10.82], color="#D7E0EA", lw=1.0, zorder=1)

# --- left column ---
card(1.10, 8.70, 3.10, 1.80, "white", LINE, lw=1.6, rad=0.15, accent=False)
rng = np.random.default_rng(7)
for r in range(4):
    for c in range(4):
        v = rng.uniform(0.25, 0.9)
        ax.add_patch(Rectangle((1.32 + c * 0.22, 9.24 + r * 0.22), 0.20, 0.20,
                     facecolor=(0.20, 0.40 + 0.45 * v, 0.50 + 0.40 * v),
                     edgecolor="white", linewidth=0.7, zorder=4))
txt(3.15, 9.72, "Input image", fs=10.6, bold=True)
txt(3.15, 9.32, "test sample \u00b7 4\u00d74 grid", fs=9, color=MUTED)
ortho([(2.65, 8.70), (2.65, 8.30)], color=GREY)

card(1.10, 7.10, 3.10, 1.20, "#EFF6FF", BLUE, lw=1.6, rad=0.13, accent=False)
badge(1.30, 7.82, 0.84, 0.30, "FROZEN", GREY, LINE, fs=7.2)
txt(2.85, 7.48, "CLIP image", fs=10.0, bold=True)
txt(2.85, 7.22, "encoder \u00b7 frozen", fs=8.6, color=MUTED)
ortho([(2.65, 7.10), (2.65, 6.85)], color=GREY)

card(1.10, 6.25, 3.10, 0.60, "#F1F5F9", GREY, lw=1.5, rad=0.11, accent=False)
txt(2.30, 6.55, "Feature f", fs=10.4, bold=True)
mini_stripes(3.15, 6.51, GREY, n=4, w=0.13, h=0.09, gap=0.04)

# --- middle column ---
card(5.20, 8.70, 5.60, 1.80, LBLUE, BLUE, lw=1.9, rad=0.15)
badge(5.45, 10.00, 0.92, 0.32, "FROZEN", GREY, LINE, fs=7.5)
txt(8.00, 9.88, "Text logits", fs=11.5, bold=True)
txt(8.00, 9.40, "base + novel classes \u00b7 bounded", fs=10, color=MUTED)
mini_stripes(8.00, 9.02, BLUE, n=5, w=0.20, h=0.11, gap=0.07)

card(5.20, 6.50, 5.60, 1.80, LORANGE, ORANGE, lw=1.9, rad=0.15)
badge(5.45, 7.80, 1.00, 0.32, "LEARNED", TEAL, TEAL, fs=7.5)
txt(8.00, 7.68, "Visual logits", fs=11.5, bold=True)
txt(8.00, 7.20, "base support only \u00b7 novel rows = 0", fs=10, color=MUTED)
mini_stripes(8.00, 6.82, ORANGE, n=5, w=0.20, h=0.11, gap=0.07)

# --- right column ---
card(11.80, 6.50, 5.40, 4.00, LTEAL, TEAL, lw=1.9, rad=0.15)
txt(14.50, 10.18, "Per-sample calibration + gate", fs=11, bold=True)
ax.plot([12.10, 16.90], [9.88, 9.88], color="#5EEAD4", lw=1.0, zorder=3)
card(12.10, 8.90, 2.20, 0.82, "white", TEAL, lw=1.1, rad=0.09, shadow=False)
txt(13.20, 9.32, "\u2460 z-score both", fs=9.3, bold=True, color=TEAL)
txt(13.20, 9.06, "branches", fs=9.3, color=MUTED)
card(14.70, 8.90, 2.20, 0.82, "white", TEAL, lw=1.1, rad=0.09, shadow=False)
txt(15.80, 9.32, "\u2461 gate by", fs=9.3, bold=True, color=TEAL)
txt(15.80, 9.06, "reliability", fs=9.3, color=MUTED)
card(12.10, 7.14, 4.80, 1.52, "white", TEAL, lw=1.1, rad=0.09, shadow=False)
txt(14.50, 8.22, "base: text + visual", fs=10, bold=True, color=BLUE)
txt(14.50, 7.62, "novel: text only (g = 1)", fs=10, bold=True, color=ORANGE)

card(18.20, 8.70, 4.60, 1.80, LPURPLE, PURPLE, lw=1.9, rad=0.15)
txt(20.50, 9.88, "Fused logits", fs=11.5, bold=True)
txt(20.50, 9.40, "commensurable", fs=10, color=MUTED)
mini_stripes(20.50, 9.02, PURPLE, n=5, w=0.20, h=0.11, gap=0.07)

card(18.20, 6.50, 4.60, 1.80, LRED, RED, lw=1.4, rad=0.14, shadow=False)
ax.add_patch(FancyBboxPatch((18.20, 6.50), 4.60, 1.80,
             boxstyle="round,pad=0.02,rounding_size=0.14",
             facecolor="none", edgecolor=RED, linewidth=1.2,
             linestyle="--", zorder=3))
txt(20.50, 7.68, "Still squeezed on novel", fs=10, bold=True, color="#B91C1C")
txt(20.50, 7.22, "fusion can't fix who receives", fs=9.2, color="#B91C1C")
txt(20.50, 6.92, "visual evidence \u2192 (b)", fs=9.2, color="#B91C1C")

# --- orthogonal connections (a) ---
ax.plot([4.20, 4.70], [6.55, 6.55], color=GREY, lw=1.9, zorder=3)
ortho([(4.70, 6.55), (4.70, 9.60), (5.20, 9.60)], color=BLUE)
ortho([(4.70, 6.55), (4.70, 7.40), (5.20, 7.40)], color=ORANGE)
ortho([(10.80, 9.60), (11.30, 9.60), (11.30, 9.20), (11.80, 9.20)], color=BLUE)
ortho([(10.80, 7.40), (11.30, 7.40), (11.30, 8.00), (11.80, 8.00)], color=ORANGE)
ortho([(17.20, 9.60), (18.20, 9.60)], color=PURPLE)

# ===================== (b) DECOUPLED =====================
section(0.60, 0.90, 22.80, 4.70)
badge(1.10, 4.95, 0.62, 0.55, "b", DARK, "#0F172A", fs=12)
txt(1.95, 5.23, "Decoupled inference \u2014 oracle identity or label-free routing",
    fs=12.5, bold=True, ha="left")
ax.plot([0.75, 23.25], [4.82, 4.82], color="#D7E0EA", lw=1.0, zorder=1)

card(1.10, 2.00, 3.80, 2.40, "white", LINE, lw=1.6, rad=0.15)
badge(1.35, 3.92, 0.95, 0.32, "QUERY", GREY, LINE, fs=7.5)
txt(3.00, 3.42, "Test sample", fs=11, bold=True)
txt(3.00, 2.92, "base or novel", fs=9.8, color=MUTED)
txt(3.00, 2.52, "split identity at eval", fs=9, color=MUTED)
ortho([(4.90, 3.20), (5.50, 3.20)], color=GREY)

card(5.50, 1.90, 5.20, 2.60, LTEAL, TEAL, lw=1.9, rad=0.15)
txt(8.10, 4.18, "Routing decision", fs=11, bold=True)
ax.plot([5.80, 12.40], [3.92, 3.92], color="#5EEAD4", lw=1.0, zorder=3)
for y, c, s in [(3.55, BLUE, "oracle = split identity"),
                (3.10, TEAL, "deployable = label-free, directional"),
                (2.65, ORANGE, "trigger: fusion\u2192base & text\u2192novel")]:
    ax.add_patch(Circle((5.90, y), 0.075, facecolor=c, edgecolor="none", zorder=4))
    txt(6.10, y, s, fs=8.9, color=MUTED, ha="left")

ax.plot([10.70, 11.10], [3.20, 3.20], color=GREY, lw=1.9, zorder=3)
ortho([(11.10, 3.20), (11.10, 3.70), (11.60, 3.70)], color=BLUE)
ortho([(11.10, 3.20), (11.10, 2.00), (11.60, 2.00)], color=ORANGE)

card(11.60, 3.00, 5.40, 1.40, LBLUE, BLUE, lw=1.8, rad=0.13)
badge(11.86, 3.86, 0.70, 0.34, "base", BLUE, BLUE, fs=8)
txt(14.30, 3.76, "Fused logits", fs=10.8, bold=True)
txt(14.30, 3.32, "keeps the visual gain", fs=9.5, color=MUTED)
mini_stripes(15.95, 3.13, BLUE, n=4, w=0.14, h=0.09, gap=0.05)

card(11.60, 1.30, 5.40, 1.40, LORANGE, ORANGE, lw=1.8, rad=0.13)
badge(11.86, 2.16, 0.70, 0.34, "novel", ORANGE, ORANGE, fs=8)
txt(14.30, 2.06, "Text logits (= CLIP0)", fs=10.8, bold=True)
txt(14.30, 1.62, "squeeze removed, novel intact", fs=9.5, color=MUTED)
mini_stripes(15.95, 1.43, ORANGE, n=4, w=0.14, h=0.09, gap=0.05)

ortho([(17.00, 3.70), (17.40, 3.70), (17.40, 3.00), (17.80, 3.00)], color=BLUE)
ortho([(17.00, 2.00), (17.40, 2.00), (17.40, 2.50), (17.80, 2.50)], color=ORANGE)

card(17.80, 1.90, 5.00, 2.40, "white", GREY, lw=1.6, rad=0.15, accent=False)
txt(20.30, 3.95, "Prediction", fs=11, bold=True)
for x, sym, word, col in [(18.15, "\u2191", "Base", BLUE),
                          (19.70, "=", "Novel", ORANGE),
                          (21.25, "\u2191", "HM", TEAL)]:
    card(x, 2.30, 1.30, 1.02, "white", LINE, lw=1.1, rad=0.10,
         accent=False, shadow=False)
    txt(x + 0.65, 2.94, sym, fs=14, bold=True, color=col)
    txt(x + 0.65, 2.56, word, fs=9.6, bold=True)

# ===================== LEGEND =====================
for x, c, s in [(1.00, BLUE, "base classes (16-shot)"),
                (6.60, ORANGE, "novel classes (no visual evidence)"),
                (14.30, TEAL, "calibration / routing (ours)"),
                (20.00, PURPLE, "fused output")]:
    ax.add_patch(Rectangle((x, 0.28), 0.32, 0.32, facecolor=c,
                           edgecolor="white", linewidth=0.8, zorder=4))
    txt(x + 0.42, 0.44, s, fs=9.2, ha="left")

plt.savefig("figures/fig1_v5.png", dpi=200, facecolor="white")
print("saved figures/fig1_v5.png")
