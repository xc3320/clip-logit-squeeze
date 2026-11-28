#!/usr/bin/env python3
"""Generate data figures as HTML/CSS/SVG, to be rendered by headless Chromium.

Figures:
  fig2_main.html  -- (a) HM grouped bars; (b) delta-base / delta-novel plane
  fig3_dose.html  -- dose-response curves (squeeze rate, novel accuracy)

All numbers are read from results/*.json. No hard-coded conclusions.
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "html")
os.makedirs(OUT, exist_ok=True)

# ---------- semantic palette (color-blind friendly) ----------
BLUE = "#0077BB"      # base / CLIP0 视觉基准
ORANGE = "#E8760C"    # novel / 新类
GREEN = "#009988"     # calibration / SCG 融合
PURPLE = "#7E57C2"    # fusion / router 解耦
RED = "#C0392B"       # 第 5 数据集
SLATE = "#7A8B99"     # 基线灰
GRID = "#E7EBEF"
TXT = "#374151"
MUTED = "#6B7280"
PANEL = "#FFFFFF"

DATASETS = [
    ("caltech101", "Caltech101", "Caltech"),
    ("oxfordpets", "OxfordPets", "Pets"),
    ("flowers102", "Flowers102", "Flowers"),
    ("dtd", "DTD", "DTD"),
    ("eurosat", "EuroSAT", "EuroSAT"),
    ("imagenet", "ImageNet", "ImageNet"),
]
DEC_FILE = {
    "caltech101": "decouple_p0_decouple_verify.json",
    "oxfordpets": "decouple_v1.json",
    "flowers102": "decouple_v1.json",
    "dtd": "decouple_v1.json",
    "eurosat": "decouple_v1.json",
    "imagenet": "decouple_v1.json",
}


def fnum(x, n=2):
    return f"{x:.{n}f}"


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def load_decouple():
    out = {}
    for key, label, short in DATASETS:
        d = json.load(open(os.path.join(ROOT, "results", key, DEC_FILE[key]), encoding="utf-8"))
        s = d["summary"]
        out[key] = {
            "label": label,
            "short": short,
            "clip0": {m: s["clip0"][m]["mean"] for m in ("base_acc", "novel_acc", "hm")},
            "scg": {m: s["gate_calibrated"][m]["mean"] for m in ("base_acc", "novel_acc", "hm")},
            "router": {m: s["decouple_auto_b2n"][m]["mean"] for m in ("base_acc", "novel_acc", "hm")},
        }
    return out


def arrow_triangle(x1, y1, x2, y2, head=8.0, half=3.6):
    """Manual triangle: no SVG marker auto-orientation (can skew)."""
    dx, dy = x2 - x1, y2 - y1
    L = math.hypot(dx, dy) or 1.0
    ux, uy = dx / L, dy / L
    px, py = -uy, ux
    bx, by = x2 - head * ux, y2 - head * uy
    p1 = (x2, y2)
    p2 = (bx + half * px, by + half * py)
    p3 = (bx - half * px, by - half * py)
    return " ".join(f"{a:.1f},{b:.1f}" for a, b in (p1, p2, p3))


# =====================================================================
# FIGURE 2
# =====================================================================
def build_fig2(data):
    W, H = 1200, 440
    # panel A geometry
    ax0, ax1, ay0, ay1 = 54, 588, 52, 374          # plot area (y0 top, y1 bottom)
    a_top, a_bottom = 52, 374
    # panel B geometry
    bx0, bx1, by0, by1 = 690, 1168, 52, 374
    xmin, xmax = -2.0, 22.0
    ymin, ymax = -6.0, 5.0

    def X(v):
        return bx0 + (v - xmin) / (xmax - xmin) * (bx1 - bx0)

    def Y(v):
        return by1 - (v - ymin) / (ymax - ymin) * (by1 - by0)

    parts = []
    parts.append(f'''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Fig. 2</title><style>
*{{box-sizing:border-box;margin:0;padding:0}}
html,body{{width:{W}px;height:{H}px;background:#fff;overflow:hidden}}
body{{font-family:'Source Sans 3','Segoe UI',Arial,sans-serif;color:{TXT}}}
.canvas{{position:relative;width:{W}px;height:{H}px;background:#fff}}
.panel{{position:absolute;top:0;height:{H}px;background:{PANEL}}}
#pa{{left:0;width:625px}} #pb{{left:625px;width:575px}}
.tag{{position:absolute;top:8px;left:14px;font-size:15px;font-weight:700;color:#1F2937}}
svg{{position:absolute;top:0;left:0;overflow:visible}}
.lg{{position:absolute;display:flex;align-items:center;gap:7px;font-size:11px;color:#374151;white-space:nowrap}}
.sw{{width:15px;height:10px;border-radius:2px;display:inline-block;border:1px solid rgba(0,0,0,.08)}}
.dot{{width:11px;height:11px;border-radius:50%;display:inline-block;border:1.5px solid #fff;box-shadow:0 0 0 .6px rgba(0,0,0,.12)}}
.dia{{width:10px;height:10px;transform:rotate(45deg);display:inline-block;border:1.5px solid #fff;box-shadow:0 0 0 .6px rgba(0,0,0,.12)}}
</style></head><body><div class="canvas">''')

    # ---------------- panel A: grouped bars ----------------
    parts.append(f'<div class="panel" id="pa"><div class="tag">(a)</div>')
    # legend
    parts.append(f'''<div class="lg" style="right:18px;top:14px">
      <span class="sw" style="background:{SLATE}"></span>CLIP0
      <span class="sw" style="background:{GREEN};margin-left:12px"></span>Fused SCG
      <span class="sw" style="background:{PURPLE};margin-left:12px"></span>Router</div>''')
    s = [f'<svg width="625" height="{H}" viewBox="0 0 625 {H}">']
    s.append(f'<defs><linearGradient id="gb" x1="0" y1="0" x2="0" y2="1">'
             f'<stop offset="0" stop-color="#9AA9B5"/><stop offset="1" stop-color="{SLATE}"/></linearGradient>'
             f'<linearGradient id="gg" x1="0" y1="0" x2="0" y2="1">'
             f'<stop offset="0" stop-color="#5FC3B4"/><stop offset="1" stop-color="{GREEN}"/></linearGradient>'
             f'<linearGradient id="gp" x1="0" y1="0" x2="0" y2="1">'
             f'<stop offset="0" stop-color="#A78BE0"/><stop offset="1" stop-color="{PURPLE}"/></linearGradient></defs>')
    # grid + y ticks
    for v in range(0, 101, 20):
        yy = ay1 - v / 100.0 * (ay1 - ay0)
        s.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'<text x="{ax0-9}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="{MUTED}">{v}</text>')
    s.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay1}" stroke="#9CA3AF" stroke-width="1.2"/>')
    s.append(f'<line x1="{ax0}" y1="{ay1}" x2="{ax1}" y2="{ay1}" stroke="#9CA3AF" stroke-width="1.2"/>')
    s.append(f'<text transform="translate(15,{(ay0+ay1)/2:.1f}) rotate(-90)" text-anchor="middle" font-size="12" fill="{TXT}">HM (%)</text>')
    # bars
    n = len(DATASETS)
    step = (ax1 - ax0) / n
    bw, gap = 21, 4
    for i, (key, label, short) in enumerate(DATASETS):
        cx = ax0 + step * (i + 0.5)
        vals = [data[key][m]["hm"] * 100 for m in ("clip0", "scg", "router")]
        starts = [cx - (bw * 3 + gap * 2) / 2 + j * (bw + gap) for j in range(3)]
        for j, (v, xx) in enumerate(zip(vals, starts)):
            yy = ay1 - v / 100.0 * (ay1 - ay0)
            grad = ("gb", "gg", "gp")[j]
            s.append(f'<rect x="{xx:.1f}" y="{yy:.1f}" width="{bw}" height="{ay1-yy:.1f}" rx="3" '
                     f'fill="url(#{grad})" stroke="#fff" stroke-width=".8"/>')
            s.append(f'<text x="{xx+bw/2:.1f}" y="{yy-5:.1f}" text-anchor="middle" font-size="10" '
                     f'fill="#4B5563">{fnum(v,1)}</text>')
        # rotated x label
        s.append(f'<text transform="translate({cx:.1f},{ay1+13}) rotate(-32)" text-anchor="end" '
                 f'font-size="11" fill="{TXT}">{esc(label)}</text>')
    s.append('</svg></div>')
    parts.append("".join(s))

    # ---------------- panel B: delta plane ----------------
    parts.append(f'<div class="panel" id="pb"><div class="tag">(b)</div>')
    parts.append(f'''<div class="lg" style="right:16px;top:14px">
      <span class="dot" style="background:{GREEN}"></span>Fused SCG
      <span class="dia" style="background:{PURPLE};margin-left:13px"></span>Router</div>''')
    s = [f'<svg width="575" height="{H}" viewBox="625 0 575 {H}">']
    # quadrant shading
    s.append(f'<rect x="{X(0):.1f}" y="{by0}" width="{X(xmax)-X(0):.1f}" height="{Y(0)-by0:.1f}" fill="#F1FAF7"/>')
    s.append(f'<rect x="{X(0):.1f}" y="{Y(0):.1f}" width="{X(xmax)-X(0):.1f}" height="{by1-Y(0):.1f}" fill="#FFF6EF"/>')
    # grid
    for v in [0, 5, 10, 15, 20]:
        xx = X(v)
        s.append(f'<line x1="{xx:.1f}" y1="{by0}" x2="{xx:.1f}" y2="{by1}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'<text x="{xx:.1f}" y="{by1+17}" text-anchor="middle" font-size="11" fill="{MUTED}">{v}</text>')
    for v in [-6, -4, -2, 0, 2, 4]:
        yy = Y(v)
        s.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'<text x="{bx0-9}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="{MUTED}">{v:+d}</text>')
    s.append(f'<line x1="{X(0):.1f}" y1="{by0}" x2="{X(0):.1f}" y2="{by1}" stroke="#6B7280" stroke-width="1.4"/>')
    s.append(f'<line x1="{bx0}" y1="{Y(0):.1f}" x2="{bx1}" y2="{Y(0):.1f}" stroke="#6B7280" stroke-width="1.4"/>')
    s.append(f'<text x="{(bx0+bx1)/2:.1f}" y="{by1+38}" text-anchor="middle" font-size="12" fill="{TXT}">ΔBase (pp) vs CLIP0</text>')
    s.append(f'<text transform="translate({bx0-40},{(by0+by1)/2:.1f}) rotate(-90)" text-anchor="middle" '
             f'font-size="12" fill="{TXT}">ΔNovel (pp) vs CLIP0</text>')
    # points
    # Label only the Router (deployable) endpoint; the connector shows the
    # movement from fused SCG to Router, so no duplicate dataset names.
    rlabels = {
        "caltech101": (-2, -11),
        "oxfordpets": (-2, -11),
        "flowers102": (0, 15),
        "dtd": (-4, 15),
        "eurosat": (0, 15),
        "imagenet": (7, 14),
    }
    for key, label, short in DATASETS:
        c = data[key]["clip0"]
        g = data[key]["scg"]
        r = data[key]["router"]
        db_g, dn_g = (g["base_acc"] - c["base_acc"]) * 100, (g["novel_acc"] - c["novel_acc"]) * 100
        db_r, dn_r = (r["base_acc"] - c["base_acc"]) * 100, (r["novel_acc"] - c["novel_acc"]) * 100
        gx, gy = X(db_g), Y(dn_g)
        rx, ry = X(db_r), Y(dn_r)
        # connector SCG -> Router with manual triangle
        s.append(f'<line x1="{gx:.1f}" y1="{gy:.1f}" x2="{rx:.1f}" y2="{ry:.1f}" '
                 f'stroke="#B6C0C9" stroke-width="1.1"/>')
        tri = arrow_triangle(gx, gy, rx, ry, head=9, half=4)
        s.append(f'<polygon points="{tri}" fill="#B6C0C9"/>')
        # SCG circle (green), Router diamond (purple)
        s.append(f'<circle cx="{gx:.1f}" cy="{gy:.1f}" r="6.2" fill="{GREEN}" stroke="#fff" stroke-width="1.6"/>')
        s.append(f'<rect x="{rx-5:.1f}" y="{ry-5:.1f}" width="10" height="10" transform="rotate(45 {rx:.1f} {ry:.1f})" '
                 f'fill="{PURPLE}" stroke="#fff" stroke-width="1.6"/>')
        dx, dy = rlabels[key]
        s.append(f'<text x="{rx+dx:.1f}" y="{ry+dy:.1f}" text-anchor="middle" font-size="9.5" '
                 f'fill="#4B5563">{esc(short)}</text>')
    s.append('</svg></div>')
    parts.append("".join(s))

    parts.append('</div></body></html>')
    path = os.path.join(OUT, "fig2_main.html")
    open(path, "w", encoding="utf-8").write("".join(parts))
    print("wrote", path)


# =====================================================================
# FIGURE 3
# =====================================================================
def build_fig3():
    W, H = 1000, 460
    scales = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    names = ["Caltech101", "OxfordPets", "Flowers102", "DTD", "EuroSAT"]
    keys = ["caltech101", "oxfordpets", "flowers102", "dtd", "eurosat"]
    colors = [BLUE, ORANGE, GREEN, PURPLE, RED]
    # JSON keys are str(v): 0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0
    series = {}
    for key in keys:
        d = json.load(open(os.path.join(ROOT, "results", key, "intervention_v1.json"), encoding="utf-8"))
        s = d["summary"]
        series[key] = {
            "rho": [s[str(v)]["squeeze_rate"] * 100 for v in scales],
            "nov": [s[str(v)]["novel_acc"] * 100 for v in scales],
        }

    parts = [f'''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Fig. 3</title><style>
*{{box-sizing:border-box;margin:0;padding:0}}
html,body{{width:{W}px;height:{H}px;background:#fff;overflow:hidden}}
body{{font-family:'Source Sans 3','Segoe UI',Arial,sans-serif;color:{TXT}}}
.canvas{{position:relative;width:{W}px;height:{H}px;background:#fff}}
.panel{{position:absolute;top:0;height:430px}}
#pa{{left:0;width:490px}} #pb{{left:530px;width:470px}}
.tag{{position:absolute;top:10px;left:52px;font-size:15px;font-weight:700;color:#1F2937}}
svg{{position:absolute;top:0;left:0;overflow:visible}}
.lg{{position:absolute;left:120px;bottom:2px;display:flex;gap:20px;align-items:center;font-size:11px;color:{TXT};white-space:nowrap}}
.lg span{{display:flex;align-items:center;gap:6px}}
.li{{width:16px;height:3px;border-radius:2px;display:inline-block}}
</style></head><body><div class="canvas">''']
    legends = "".join(f'<span><i class="li" style="background:{colors[i]}"></i>{esc(names[i])}</span>'
                      for i in range(5))
    parts.append(f'<div class="lg">{legends}</div>')

    panels = [
        ("pa", "rho", "Squeeze rate (%)", 0, 100, 490),
        ("pb", "nov", "Novel accuracy (%)", 0, 100, 470),
    ]
    for pid, field, ylab, vmin, vmax, pw in panels:
        left = 54
        right = pw - 18
        top, bottom = 46, 356
        s = [f'<div class="panel" id="{pid}"><div class="tag">{"(a)" if pid=="pa" else "(b)"}</div>']
        s.append(f'<svg width="{pw}" height="430" viewBox="0 0 {pw} 430">')
        # grid & y ticks (0,20,...100)
        for v in range(0, 101, 20):
            yy = bottom - (v - vmin) / (vmax - vmin) * (bottom - top)
            s.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{right}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
            s.append(f'<text x="{left-9}" y="{yy+4:.1f}" text-anchor="end" font-size="10.5" fill="{MUTED}">{v}</text>')
        s.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#9CA3AF" stroke-width="1.2"/>')
        s.append(f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#9CA3AF" stroke-width="1.2"/>')
        s.append(f'<text transform="translate(15,{(top+bottom)/2:.1f}) rotate(-90)" text-anchor="middle" '
                 f'font-size="11.5" fill="{TXT}">{ylab}</text>')
        # x positions (categorical equidistant)
        xs = [left + (right - left) * i / (len(scales) - 1) for i in range(len(scales))]
        for i, (xx, v) in enumerate(zip(xs, scales)):
            lab = "0" if v == 0 else f"{v:g}"
            s.append(f'<text x="{xx:.1f}" y="{bottom+18}" text-anchor="middle" font-size="10.5" fill="{MUTED}">{lab}</text>')
        s.append(f'<text x="{(left+right)/2:.1f}" y="{bottom+43}" text-anchor="middle" font-size="11.5" '
                 f'fill="{TXT}">visual logit scale s</text>')
        # curves
        for i, (key, name, col) in enumerate(zip(keys, names, colors)):
            pts = " ".join(f"{x:.1f},{bottom-(v-vmin)/(vmax-vmin)*(bottom-top):.1f}" for x, v in zip(xs, series[key][field]))
            s.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.1" '
                     f'stroke-linejoin="round" stroke-linecap="round"/>')
            for x, v in zip(xs, series[key][field]):
                yy = bottom - (v - vmin) / (vmax - vmin) * (bottom - top)
                s.append(f'<circle cx="{x:.1f}" cy="{yy:.1f}" r="3.6" fill="{col}" stroke="#fff" stroke-width="1.1"/>')
        s.append('</svg></div>')
        parts.append("".join(s))

    parts.append('</div></body></html>')
    path = os.path.join(OUT, "fig3_dose.html")
    open(path, "w", encoding="utf-8").write("".join(parts))
    print("wrote", path)


if __name__ == "__main__":
    d = load_decouple()
    build_fig2(d)
    build_fig3()
