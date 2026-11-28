#!/usr/bin/env python3
"""Render HTML/CSS/SVG figures with headless Chromium (Edge) at 2x scale."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
HTML = os.path.join(HERE, "html")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

JOBS = [
    ("fig2_main.html", 1200, 440, "fig2_main_v2.png"),
    ("fig3_dose.html", 1000, 460, "fig3_dose_v2.png"),
]


def render(html_name, w, h, out_name):
    src = os.path.join(HTML, html_name)
    dst = os.path.join(FIG, out_name)
    url = "file:///" + src.replace("\\", "/")
    cmd = [
        EDGE,
        "--headless",
        "--disable-gpu",
        "--no-sandbox",
        "--disable-extensions",
        "--user-data-dir=C:/WorkBuddyTmp/edge-fig-profile",
        "--hide-scrollbars",
        "--no-first-run",
        "--no-default-browser-check",
        "--force-device-scale-factor=2",
        f"--window-size={w},{h}",
        f"--screenshot={dst}",
        url,
    ]
    print("running:", " ".join(cmd))
    subprocess.run(cmd, check=True, timeout=120)
    print("saved", dst)


if __name__ == "__main__":
    for job in JOBS:
        render(*job)
