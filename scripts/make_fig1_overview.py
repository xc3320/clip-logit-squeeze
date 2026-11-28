#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fig. 1 具象化总览图：从一张图像出发，经 CLIP 编码器（神经网络式分层）
到双流校准、可靠性门控、解耦路由与预测。输出 figures/fig1_overview_new.png。
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

BLUE, LBLUE, DARKBLUE = "#4C78A8", "#DCE8F5", "#2F5D8A"
ORANGE, LORANGE, DARKORANGE = "#E68743", "#FBE6D4", "#B4632A"
GREEN, LGREEN, DARKGREEN = "#59A14F", "#DCEFD7", "#3D7A36"
GREY, LGREY, DARK = "#6B7280", "#EEF1F4", "#1F2937"


def box(ax, x, y, w, h, text, fc, ec, fs=10, bold=True, lw=1.3, text_dy=0.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.03,rounding_size=0.08",
                                facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3))
    ax.text(x + w / 2, y + h / 2 + text_dy, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color=DARK, zorder=4)


def arrow(ax, x1, y1, x2, y2, color=GREY, lw=1.7, rad=0.0, ms=15):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=ms, color=color, linewidth=lw,
                                 connectionstyle=f"arc3,rad={rad}", zorder=2))


def matrix(ax, x, y, cols, rows, color, cw=0.17, ch=0.17, gap=0.035):
    for r in range(rows):
        for c in range(cols):
            ax.add_patch(Rectangle((x + c * (cw + gap), y + r * (ch + gap)), cw, ch,
                                   facecolor=color, edgecolor="white", linewidth=0.6,
                                   alpha=0.92, zorder=4))


def vector(ax, x, y, n, color, bw=0.13, bh=0.46, gap=0.05):
    for i in range(n):
        ax.add_patch(Rectangle((x + i * (bw + gap), y), bw, bh, facecolor=color,
                               edgecolor="white", linewidth=0.6, zorder=4))


def neural_layers(ax, x, y, w, h):
    layers = [3, 4, 4, 3]
    centers = []
    for li, n in enumerate(layers):
        lx = x + 0.28 + li * (w - 0.56) / (len(layers) - 1)
        centers.append((lx, [y + 0.16 + (i + 0.5) * (h - 0.32) / n for i in range(n)]))
    for li in range(len(layers) - 1):
        x1, ys1 = centers[li]
        x2, ys2 = centers[li + 1]
        for y1 in ys1:
            for y2 in ys2:
                ax.plot([x1 + 0.07, x2 - 0.07], [y1, y2], color="#C3CEDA", lw=0.45, zorder=1)
    for li, (lx, ys) in enumerate(centers):
        col = LBLUE if li != len(layers) - 1 else BLUE
        for ly in ys:
            ax.add_patch(Circle((lx, ly), 0.07, facecolor=col, edgecolor=DARKBLUE,
                                linewidth=0.8, zorder=4))
    return centers[-1][0]


def main():
    fig, ax = plt.subplots(figsize=(15.5, 9.0))
    ax.set_xlim(0, 15.5)
    ax.set_ylim(0, 9.0)
    ax.axis("off")

    # ---------- 顶部：图像 → 冻结 CLIP 编码器（神经网络分层）→ 特征 f ----------
    ax.add_patch(FancyBboxPatch((0.25, 7.45), 15.0, 1.35,
                                boxstyle="round,pad=0.04,rounding_size=0.10",
                                facecolor="#F8FAFC", edgecolor="#C8D0D8", linewidth=1.2, zorder=0))
    ax.text(0.45, 8.52, "Input image  x", fontsize=11.5, fontweight="bold", color=DARK)
    # 具象化小图像：4x4 色块模拟照片
    palette = ["#8FC6E8", "#B8D9EF", "#6FA9D6", "#A7CFEA",
               "#9BCB8D", "#C6E0B8", "#7BB06A", "#D6E8CC",
               "#B0A8A0", "#D8D2C8", "#9E948C", "#E4DED6",
               "#7C8FA0", "#AAB8C4", "#6E8294", "#C4D0D8"]
    for i in range(16):
        r, c = divmod(i, 4)
        ax.add_patch(Rectangle((0.45 + c * 0.19, 7.62 + (3 - r) * 0.19), 0.19, 0.19,
                               facecolor=palette[i], edgecolor="white", linewidth=0.7, zorder=4))
    arrow(ax, 1.25, 7.95, 2.05, 7.95, color=GREY)

    ax.add_patch(FancyBboxPatch((2.05, 7.62), 6.3, 0.95,
                                boxstyle="round,pad=0.03,rounding_size=0.08",
                                facecolor=LBLUE, edgecolor=DARKBLUE, linewidth=1.3, zorder=3))
    ax.text(5.2, 8.32, "Frozen CLIP image encoder", fontsize=11.0,
            fontweight="bold", ha="center", color=DARK, zorder=4)
    neural_layers(ax, 2.35, 7.68, 5.7, 0.56)
    arrow(ax, 8.35, 8.10, 8.95, 8.10, color=GREY)
    box(ax, 8.95, 7.75, 1.05, 0.72, "feature\n$f$", "#FFFFFF", "#9CA3AF", fs=10.5)
    # f 分两路向下进入 (a) 的两个 logits 计算块；避开 (a) 标题行
    arrow(ax, 9.30, 7.75, 5.6, 6.18, color="#9CA3AF", lw=1.3, rad=0.04, ms=12)
    arrow(ax, 9.75, 7.75, 5.6, 4.55, color="#9CA3AF", lw=1.3, rad=-0.04, ms=12)

    # ---------- (a) 尺度校准门控 ----------
    ax.add_patch(FancyBboxPatch((0.25, 3.85), 15.0, 3.4,
                                boxstyle="round,pad=0.04,rounding_size=0.10",
                                facecolor="#FAFBFC", edgecolor="#C8D0D8", linewidth=1.2, zorder=0))
    ax.text(0.45, 6.98, "(a) Scale-calibrated gating (SCG): dual stream, per-sample calibration, reliability gate",
            fontsize=12.0, fontweight="bold", color=DARK)

    box(ax, 0.6, 5.65, 2.55, 1.05, "Frozen class embeddings\n$W_{text}$", LBLUE, DARKBLUE, fs=10.2, text_dy=0.22)
    matrix(ax, 0.9, 5.75, 5, 2, "#8DB4D8", cw=0.16, ch=0.13, gap=0.03)
    box(ax, 3.65, 5.65, 3.05, 1.05, "Text logits\n$\\ell_{text}=s\\,f^{\\top}W_{text}$", LBLUE, DARKBLUE, fs=10.5, text_dy=0.22)
    vector(ax, 3.95, 5.75, 8, BLUE, bw=0.11, bh=0.20, gap=0.045)
    arrow(ax, 3.15, 6.12, 3.65, 6.12, color=DARKBLUE)

    box(ax, 0.6, 4.05, 2.55, 1.05, "Linear visual probe\n$W_{vis}$ (base support)", LORANGE, DARKORANGE, fs=10.0, text_dy=0.22)
    matrix(ax, 0.9, 4.15, 5, 2, "#E8A474", cw=0.16, ch=0.13, gap=0.03)
    box(ax, 3.65, 4.05, 3.05, 1.05, "Visual logits (unbounded)\n$\\ell_{vis}=f^{\\top}W_{vis}$", LORANGE, DARKORANGE, fs=10.2, text_dy=0.22)
    vector(ax, 3.95, 4.15, 8, ORANGE, bw=0.11, bh=0.20, gap=0.045)
    arrow(ax, 3.15, 4.55, 3.65, 4.55, color=DARKORANGE)

    box(ax, 7.25, 4.85, 2.35, 1.35, "Per-sample\n$z$-score\ncalibration", LGREEN, DARKGREEN, fs=10.2)
    arrow(ax, 6.70, 6.12, 7.25, 5.78, color=GREEN)
    arrow(ax, 6.70, 4.55, 7.25, 5.28, color=GREEN)
    box(ax, 10.05, 4.85, 2.0, 1.35, "Reliability\ngate $g_i$", LGREEN, DARKGREEN, fs=10.5)
    arrow(ax, 9.60, 5.52, 10.05, 5.52, color=DARKGREEN)
    box(ax, 12.5, 4.85, 2.35, 1.35, "Fused logits\n$\\ell_{fused}$", "#FFFFFF", "#9CA3AF", fs=11.0)
    vector(ax, 12.85, 5.22, 8, GREEN, bw=0.11, bh=0.30, gap=0.045)
    arrow(ax, 12.05, 5.52, 12.5, 5.52, color=DARKGREEN)

    # ---------- (b) 解耦推理 ----------
    ax.add_patch(FancyBboxPatch((0.25, 0.3), 15.0, 3.35,
                                boxstyle="round,pad=0.04,rounding_size=0.10",
                                facecolor="#F7FAFD", edgecolor="#B9CCE0", linewidth=1.2, zorder=0))
    ax.text(0.45, 3.38, "(b) Decoupled inference: switch logits by test-time identity (the fix for novel logit squeeze)",
            fontsize=12.0, fontweight="bold", color=DARK)

    box(ax, 0.6, 1.15, 2.5, 1.25, "Test sample\n(base / novel)", LGREY, "#9CA3AF", fs=10.5)
    box(ax, 3.65, 1.15, 3.1, 1.25, "Identity routing\nbase $\\rightarrow$ fused\nnovel $\\rightarrow$ text", LGREEN, DARKGREEN, fs=10.2)
    arrow(ax, 3.10, 1.78, 3.65, 1.78, color=GREY)
    box(ax, 7.35, 2.0, 3.0, 0.85, "base: $\\ell_{fused}$ (keeps the gain)", LBLUE, DARKBLUE, fs=10.0)
    box(ax, 7.35, 0.7, 3.0, 0.85, "novel: $\\ell_{text}$ (= CLIP0, no squeeze)", LORANGE, DARKORANGE, fs=9.2)
    arrow(ax, 6.75, 1.78, 7.35, 2.42, color=DARKBLUE)
    arrow(ax, 6.75, 1.78, 7.35, 1.12, color=DARKORANGE)
    box(ax, 11.05, 1.1, 3.8, 1.35, "Prediction\nBase $\\uparrow$   Novel intact   HM $\\uparrow$", "#FFFFFF", "#9CA3AF", fs=11.0)
    arrow(ax, 10.35, 2.42, 11.05, 1.95, color=DARKBLUE)
    arrow(ax, 10.35, 1.12, 11.05, 1.55, color=DARKORANGE)

    out = os.path.join(FIG, "fig1_overview_new.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
