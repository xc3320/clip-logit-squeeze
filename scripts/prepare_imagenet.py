#!/usr/bin/env python3
"""把 ImageNet val parquet（mrm8488/ImageNet1K-val，14 shard，50k 张）转换为
本项目的 annotations.csv（image_path,class_name），类名用文本名（tench/goldfish...）
而非 wnid（n01440764），否则 CLIP 文本分支会用 "a photo of a n01440764" 而失效。

关键点：
  - 只处理验证集 50k 张（每类 50 张）。base-to-novel 标准协议就用它：
    500 base 类每类 16 训练 + 34 测试，500 novel 类全测试。
  - wnid -> 文本名映射来自 data/imagenet/wnid_to_name.json（从 README 提取）。
  - 图片落盘到 data/imagenet/images/<文本名>/<wnid>_<idx>.jpg。

用法:
  python scripts/prepare_imagenet.py
  python scripts/prepare_imagenet.py --limit-classes 20   # 调试
"""
import argparse
import io
import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = ROOT / "data" / "imagenet" / "images"
PQ_DIR = ROOT / "data" / "imagenet"
MAP_JSON = PQ_DIR / "wnid_to_name.json"
IMG_EXTS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-classes", type=int, default=0)
    args = ap.parse_args()

    if not MAP_JSON.exists():
        print(f"[停止] 缺少类名映射 {MAP_JSON}")
        return 1
    name_map = json.load(open(MAP_JSON, encoding="utf-8"))

    shards = sorted(PQ_DIR.glob("train-*.parquet"))
    if not shards:
        print(f"[停止] 找不到 parquet shard: {PQ_DIR}/train-*.parquet")
        return 1
    print(f"[读取] {len(shards)} 个 shard")

    IMG_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    seen_per_class = {}
    skipped = 0
    img_col = lab_col = None

    for si, pq in enumerate(shards):
        try:
            df = pd.read_parquet(pq)
        except Exception as e:
            print(f"[跳过] {pq.name} 读取失败: {str(e)[:80]}")
            continue
        if img_col is None:
            img_col = next((c for c in df.columns
                            if isinstance(df[c].iloc[0], (bytes, bytearray, dict))), None)
            lab_col = next((c for c in df.columns
                            if c.lower() in ("label", "class", "category", "target")), None)
            print(f"[探测] 图片列={img_col}, 标签列={lab_col}, 首行键={list(df.columns)}")
            if not img_col or not lab_col:
                print("[停止] 无法探测图片/标签列")
                return 1

        for cell, lab in zip(df[img_col].tolist(), df[lab_col].tolist()):
            # 标签可能是 wnid 字符串、int 索引、或类名
            if isinstance(lab, str) and lab.startswith("n") and lab in name_map:
                cls = name_map[lab]
                wnid = lab
            elif isinstance(lab, (int,)) and not isinstance(lab, bool):
                # int 标签：按排序后的 wnid 列表索引
                wnids = sorted(name_map.keys())
                wnid = wnids[lab] if lab < len(wnids) else f"class_{lab:03d}"
                cls = name_map.get(wnid, f"class_{lab:03d}")
            else:
                cls = str(lab).strip().replace(" ", "_")
                wnid = str(lab)

            if args.limit_classes and len(seen_per_class) >= args.limit_classes and cls not in seen_per_class:
                continue

            data_bytes, path_hint = extract_image_bytes(cell)
            if not data_bytes:
                skipped += 1
                continue
            seen_per_class[cls] = seen_per_class.get(cls, 0) + 1
            idx = seen_per_class[cls]
            cdir = IMG_DIR / cls
            cdir.mkdir(parents=True, exist_ok=True)
            fname = f"{wnid}_{idx:03d}.jpg"
            fpath = cdir / fname
            with open(fpath, "wb") as f:
                f.write(data_bytes)
            rows.append({"image_path": str(fpath).replace("\\", "/"), "class_name": cls})

        print(f"  shard {pq.name}: 累计 {len(rows)} 张, {len(seen_per_class)} 类")

    if not rows:
        print("[停止] 没有产出样本")
        return 1

    out_csv = PQ_DIR / "annotations.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    sizes = pd.DataFrame(rows).groupby("class_name").size()
    print(f"[完成] imagenet: 类别={len(seen_per_class)}, 图片={len(rows)}, 跳过={skipped}")
    print(f"  每类图片数: {sizes.min()} ~ {sizes.max()}")
    print(f"  类名示例: {', '.join(sorted(seen_per_class)[:8])} ...")
    print(f"  标注: {out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
