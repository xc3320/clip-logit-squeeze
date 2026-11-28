#!/usr/bin/env python3
"""生成 base-to-novel few-shot 划分 data/splits/<dataset>_seed<s>.csv。

这是本仓库发布快照中缺失的关键脚本：run_full.py:49、train.py:63、eval.py:45、
run_scg.py:66、run_decouple.py:79、run_bridge.py:73、scale_direction.py:40 都读
data/splits/<dataset>_seed<s>.csv，但原仓库从未提交本脚本。本文件按论文协议重建。

协议（来自 docs/实验设计_RAA逐类可靠性自适应锚定.md:122 与 paper_prl_en_v2.md:87）：
  - 类别按类名字典序对半：前一半 base，后一半 novel；
  - 每个 base 类随机抽 K=16 张作为 base_train（由 seed 控制）；
  - 每个 base 类剩余图片作为 base_test；
  - 每个 novel 类全部图片作为 novel_test；
  - 图片来自 data/<dataset>/annotations.csv（列 image_path,class_name），只读取真实图片。

用法:
  python scripts/build_split.py --check
  python scripts/build_split.py --dataset dtd --shot 16 --seeds 0 1 2 3 4
  python scripts/build_split.py --all --shot 16 --seeds 0 1 2 3 4
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
SPLITS = os.path.join(DATA, "splits")
SUPPORTED = ["dtd", "oxfordpets", "flowers102", "fgvcaircraft", "cifar100",
             "caltech101", "eurosat", "stanfordcars", "food101", "sun397",
             "ucf101", "imagenet"]


def check_one(ds):
    ann = os.path.join(DATA, ds, "annotations.csv")
    if not os.path.exists(ann):
        return False, f"缺少 {ann}"
    try:
        df = pd.read_csv(ann)
    except Exception as e:
        return False, f"读取失败 {ann}: {e}"
    if not {"image_path", "class_name"}.issubset(df.columns):
        return False, f"列不符 {ann}: {list(df.columns)}"
    if df.empty:
        return False, f"空清单 {ann}"
    # 抽样检查图片是否真实存在（最多 5 张）
    miss = 0
    for p in df["image_path"].head(5).tolist():
        fp = p if os.path.isabs(p) else os.path.join(ROOT, p)
        if not os.path.exists(fp):
            miss += 1
    if miss:
        return False, f"前 5 张图片有 {miss} 张不存在（路径基准：工程根）"
    return True, f"OK 类别={df['class_name'].nunique()} 图片={len(df)}"


def build_one(ds, shot, seeds):
    ann = os.path.join(DATA, ds, "annotations.csv")
    ok, msg = check_one(ds)
    if not ok:
        print(f"[停止] {ds}: {msg}")
        return False
    print(f"[数据] {ds}: {msg}")
    df = pd.read_csv(ann)
    classes = sorted(df["class_name"].unique().tolist())
    n_base = len(classes) // 2
    base_classes, novel_classes = classes[:n_base], classes[n_base:]
    print(f"        base 类={len(base_classes)} novel 类={len(novel_classes)} shot={shot}")

    os.makedirs(SPLITS, exist_ok=True)
    rng_global = np.random.RandomState(0)  # 仅用于固定图片顺序，不参与抽样
    grouped = {c: g.reset_index(drop=True) for c, g in df.groupby("class_name")}

    for seed in seeds:
        rng = np.random.RandomState(seed)
        rows = []
        for c in base_classes:
            g = grouped[c]
            idx = np.arange(len(g))
            rng.shuffle(idx)
            n_take = min(shot, len(g))
            train_idx = set(idx[:n_take].tolist())
            for j, r in g.iterrows():
                split = "base_train" if j in train_idx else "base_test"
                rows.append({"image_path": r["image_path"],
                             "class_name": r["class_name"], "split": split})
        for c in novel_classes:
            g = grouped[c]
            for _, r in g.iterrows():
                rows.append({"image_path": r["image_path"],
                             "class_name": r["class_name"], "split": "novel_test"})
        out_df = pd.DataFrame(rows)
        out_fp = os.path.join(SPLITS, f"{ds}_seed{seed}.csv")
        out_df.to_csv(out_fp, index=False)
        cnt = out_df["split"].value_counts().to_dict()
        print(f"        seed{seed} -> {out_fp}  {cnt}")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只检查各数据集标注是否齐备")
    ap.add_argument("--dataset", choices=SUPPORTED, help="单个数据集名")
    ap.add_argument("--all", action="store_true", help="处理所有已就位的数据集")
    ap.add_argument("--shot", type=int, default=16)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()

    if args.check:
        all_ok = True
        for ds in SUPPORTED:
            ok, msg = check_one(ds)
            print(f"{ds:<14}: {'OK' if ok else 'MISSING'}  {msg}")
            all_ok = all_ok and ok
        return 0 if all_ok else 1

    targets = []
    if args.all:
        for ds in SUPPORTED:
            if check_one(ds)[0]:
                targets.append(ds)
    elif args.dataset:
        targets = [args.dataset]
    else:
        ap.error("需指定 --dataset、--all 或 --check")

    failed = [ds for ds in targets if not build_one(ds, args.shot, args.seeds)]
    if failed:
        print(f"[完成但有失败] {failed}")
        return 1
    print(f"[全部完成] {targets}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
