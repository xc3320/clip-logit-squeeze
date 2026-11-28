#!/usr/bin/env python3
"""PIL-based pixel verification for the HTML-rendered figures."""
import os
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, "figures")


def near(c, target, tol=28):
    return all(abs(a - b) <= tol for a, b in zip(c[:3], target))


def check_fig2():
    im = Image.open(os.path.join(FIG, "fig2_main_v2.png")).convert("RGB")
    assert im.size == (2400, 880), im.size
    # bars use vertical gradients (lighter top -> saturated bottom), so check hue family
    def slate(c):  return c[0] < c[2] and c[2] <= c[1] + 20 and 90 < c[2] < 200
    def green(c):  return c[1] > c[0] + 25 and c[1] > c[2] + 5
    def purple(c): return c[2] > c[1] + 35 and c[0] > c[1] + 10
    samples = [(147, 500, slate, "CLIP0 bar"),
               (197, 500, green, "SCG bar"),
               (247, 500, purple, "Router bar")]
    for x, y, pred, name in samples:
        got = im.getpixel((x, y))
        print(f"  {name}: pixel{x,y}={got}")
        assert pred(got), f"{name} colour mismatch"
    # arrow tips in panel (b): router endpoints -> sampled around the diamond
    # diamond centres (image coords) for Caltech/Pets/Flowers/DTD/EuroSAT/ImageNet
    tips = [(1664, 394), (1598, 389), (1773, 345), (1687, 282), (1784, 258), (1480, 333)]
    for x, y in tips:
        px = im.getpixel((x, y))
        # the diamond/point must be non-white
        assert not near(px, (255, 255, 255), 6), f"missing point at {x,y}: {px}"
    print("  panel(b) 6 router points present")
    # image border must be clean white (no overflow past canvas)
    for x in (0, 2399):
        for y in (0, 879):
            assert near(im.getpixel((x, y)), (255, 255, 255), 3)
    print("  canvas border clean")


def check_fig3():
    im = Image.open(os.path.join(FIG, "fig3_dose_v2.png")).convert("RGB")
    assert im.size == (2000, 920), im.size
    # curve colours sampled at s=0 left edge of panel (a): x≈110, y varies
    expected = [(0, 119, 187), (232, 118, 12), (0, 153, 136), (126, 87, 194), (192, 57, 43)]
    seen = set()
    pix = im.load()
    for y in range(60, 760, 2):
        for x in range(90, 1950, 2):
            px = pix[x, y]
            for i, col in enumerate(expected):
                if near(px, col, 20):
                    seen.add(i)
    print("  fig3 curve colours found:", sorted(i for i in seen))
    assert len(seen) == 5, "some dataset curves missing"
    for x in (0, 1999):
        for y in (0, 919):
            assert near(im.getpixel((x, y)), (255, 255, 255), 3)
    print("  canvas border clean")


if __name__ == "__main__":
    print("Fig.2 pixel checks:")
    check_fig2()
    print("Fig.3 pixel checks:")
    check_fig3()
    print("ALL PIXEL CHECKS PASSED")
