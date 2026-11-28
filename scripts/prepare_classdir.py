#!/usr/bin/env python3
"""通用 prepare：从"<root>/<class_name>/*.jpg"目录结构生成 annotations.csv。

用于补齐原仓库缺失的数据集 prepare 脚本（caltech101 / eurosat 等）。
只扫描真实图片文件，不生成任何合成样本。

用法:
  python scripts/prepare_classdir.py --dataset caltech101 \
      --src data/caltech101/caltech-101/img/101_ObjectCategories \
      --exclude BACKGROUND_Google
"""
import argparse
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--src", required=True, help="类别子目录所在的根目录")
    ap.add_argument("--exclude", nargs="*", default=[], help="要排除的目录名（如 BACKGROUND_Google）")
    args = ap.parse_args()

    if not os.path.isdir(args.src):
        print(f"[停止] 找不到图片根目录: {args.src}")
        return 1

    cats = sorted(d for d in os.listdir(args.src)
                  if os.path.isdir(os.path.join(args.src, d)) and d not in args.exclude)
    rows = []
    for c in cats:
        folder = os.path.join(args.src, c)
        for f in sorted(os.listdir(folder)):
            if f.lower().endswith(IMG_EXT):
                rows.append({
                    "image_path": os.path.join(folder, f).replace("\\", "/"),
                    "class_name": c,
                })
    if not rows:
        print("[停止] 没有扫描到任何图片")
        return 1

    df = pd.DataFrame(rows)
    out = os.path.join(ROOT, "data", args.dataset, "annotations.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)
    sizes = df.groupby("class_name").size()
    print(f"[完成] {args.dataset}: 类别={len(cats)} 图片={len(df)} "
          f"每类 {sizes.min()}~{sizes.max()} 张")
    print(f"  写入 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
