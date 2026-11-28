#!/usr/bin/env python3
"""把 HF parquet 数据集自适应转换为本项目的 annotations.csv（image_path,class_name）。

适配第二批数据集（StanfordCars / Food101 / SUN397 / OxfordPets-HF），它们都是
HF datasets 的 parquet 格式，列结构不统一。本脚本自动探测：
  - 图片列：bytes（JPEG/PNG 字节）/ dict{bytes,path}/ str(相对路径)
  - 标签列：int（配 class name 映射）/ str（直接是类名）/ ClassLabel

只读取真实数据，不生成合成样本。图片统一落盘到 data/<dataset>/images/<class>/<idx>.jpg。

用法:
  python scripts/prepare_parquet.py --dataset food101 --parquet data/food101/train.parquet
  python scripts/prepare_parquet.py --dataset stanfordcars --parquet data/stanfordcars/train.parquet \
      --names-json data/stanfordcars/names.json        # 可选：int 标签->类名映射
"""
import argparse
import io
import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
IMG_EXTS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}


def detect_image_col(df):
    if not len(df):
        return None
    for col in df.columns:
        v = df[col].iloc[0]
        if isinstance(v, (bytes, bytearray)):
            return col
        if isinstance(v, dict):
            if any(k in v for k in ("bytes", "image", "path")):
                return col
        if isinstance(v, str) and v.lower().endswith(tuple(IMG_EXTS)):
            return col
    return None


def detect_label_col(df, img_col):
    # 优先用语义明确的标签列名
    for col in df.columns:
        if col.lower() in ("label", "-class", "category", "target", "class"):
            return col
    # 否则回退：挑取值基数最小的整数列（排除 id 类列）
    for col in df.columns:
        if col == img_col:
            continue
        v = df[col].iloc[0]
        low = col.lower()
        if isinstance(v, (int,)) and not isinstance(v, bool):
            if "id" in low or "_id" in low:
                continue
            return col
    return None


def extract_image_bytes(cell):
    if isinstance(cell, (bytes, bytearray)):
        return bytes(cell), None
    if isinstance(cell, dict):
        if cell.get("bytes"):
            return bytes(cell["bytes"]), cell.get("path")
        for k in ("image", "img", "data"):
            if isinstance(cell.get(k), (bytes, bytearray)):
                return bytes(cell[k]), cell.get("path")
        if cell.get("path"):
            return None, cell["path"]
    return None, None


def guess_ext(data_bytes, path_hint):
    if path_hint and Path(path_hint).suffix.lower() in IMG_EXTS:
        return Path(path_hint).suffix.lower()
    if data_bytes and data_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    return ".jpg"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--names-json", default=None, help="{标签值:类名} 映射，用于 int 标签")
    ap.add_argument("--limit-classes", type=int, default=0, help="调试用：只保留前 N 类")
    args = ap.parse_args()

    pq_path = ROOT / args.parquet if not os.path.isabs(args.parquet) else Path(args.parquet)
    if not pq_path.exists():
        print(f"[停止] 找不到 {pq_path}")
        return 1

    df = pd.read_parquet(pq_path)
    print(f"[读取] {pq_path.name}: {len(df)} 行, 列={list(df.columns)}")

    img_col = detect_image_col(df)
    lab_col = detect_label_col(df, img_col)
    if not img_col or not lab_col:
        print(f"[停止] 无法探测图片/标签列。img_col={img_col}, lab_col={lab_col}")
        print("  前1行样例:", {c: str(df[c].iloc[0])[:80] for c in df.columns})
        return 1
    print(f"[探测] 图片列={img_col}, 标签列={lab_col}")

    # 标签 -> 类名
    name_map = {}
    if args.names_json:
        name_map = json.load(open(args.names_json, encoding="utf-8"))
    raw_labels = df[lab_col].tolist()
    first_lab = raw_labels[0]
    is_int_label = isinstance(first_lab, (int,)) and not isinstance(first_lab, bool)

    out_root = ROOT / "data" / args.dataset / "images"
    out_root.mkdir(parents=True, exist_ok=True)
    rows, skipped = [], []
    seen_per_class = {}

    for i, (cell, lab) in enumerate(zip(df[img_col].tolist(), raw_labels)):
        if is_int_label:
            cls = name_map.get(str(lab), name_map.get(lab, f"class_{int(lab):03d}"))
        else:
            cls = str(lab).strip().replace(" ", "_").replace("/", "_")
        if args.limit_classes:
            seen_classes = set(seen_per_class.keys())
            if cls not in seen_classes and len(seen_classes) >= args.limit_classes:
                continue
        data_bytes, path_hint = extract_image_bytes(cell)
        if data_bytes:
            ext = guess_ext(data_bytes, path_hint)
            seen_per_class[cls] = seen_per_class.get(cls, 0) + 1
            fname = f"{cls}_{seen_per_class[cls]:06d}{ext}"
            cdir = out_root / cls
            cdir.mkdir(parents=True, exist_ok=True)
            fpath = cdir / fname
            with open(fpath, "wb") as f:
                f.write(data_bytes)
        elif path_hint:
            p = ROOT / path_hint if not os.path.isabs(path_hint) else Path(path_hint)
            if not p.exists():
                skipped.append((i, path_hint))
                continue
            fpath = p
        else:
            skipped.append((i, str(cell)[:60]))
            continue
        rows.append({"image_path": str(fpath).replace("\\", "/"), "class_name": cls})

    if not rows:
        print("[停止] 没有产出任何样本")
        return 1

    out_csv = ROOT / "data" / args.dataset / "annotations.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    cats = sorted(set(r["class_name"] for r in rows))
    sizes = pd.DataFrame(rows).groupby("class_name").size()
    print(f"[完成] {args.dataset}: 类别={len(cats)}, 图片={len(rows)}, 跳过={len(skipped)}")
    print(f"  每类图片数: {sizes.min()} ~ {sizes.max()}")
    print(f"  类名示例: {', '.join(cats[:8])} ...")
    print(f"  标注: {out_csv}")
    if skipped:
        print(f"  跳过样例: {skipped[:3]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
