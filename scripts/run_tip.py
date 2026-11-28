#!/usr/bin/env python3
"""Tip-Adapter cache 作为视觉分支，检验 SCG 修复在更强分支上是否仍成立。

对照方法（同一 split、同一 backbone、同一 5 seeds）：
  clip0       : 纯 CLIP 文本零样本
  tip_raw     : 标准 Tip-Adapter  logits = alpha*cache_l + text_l（novel 仅 text）
  tip_cal     : 逐样本 z-score 校准 cache_l 后残差融合
  scg_vis     : 原 SCG（线性探针视觉分支）作对照
  tip_scg     : SCG 门控+校准，视觉分支换成 cache_l（novel 强制 g=1 纯文本）
  tip_scg_dec : tip_scg + decoupled inference（novel 走纯文本，等价 tip_scg）

记录 squeeze rate（被误判为 base 的 novel 比例）、alpha/beta 选择、机制中间量。
所有数字来自真实数据，缺数据即停。

用法:
  python scripts/run_tip.py --dataset dtd --seeds 0 1 2 3 4
  python scripts/run_tip.py --dataset caltech101 --seeds 0 1 2 3 4
"""
import argparse
import json
import os
import sys
import time

try:
    import torch
    import torch.nn.functional as F
    import open_clip
    import yaml
    import pandas as pd
    from PIL import Image
except ImportError as e:
    print(f"[停止] 缺少依赖: {e}")
    sys.exit(1)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import models_scg as S   # noqa: E402
import models_tip as T   # noqa: E402

METHODS = ["clip0", "tip_raw", "tip_raw_a1", "tip_cal", "scg_vis", "tip_scg"]


def load_cfg(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def encode_images(df, cfg, model, preprocess, device, dtype, split_filter=None):
    if split_filter is not None:
        df = df[df["split"].isin(split_filter)]
    feats = []
    bs = int(cfg.get("eval_batch", 64))
    for i in range(0, len(df), bs):
        chunk = df["image_path"].tolist()[i:i + bs]
        x = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in chunk]).to(device)
        with torch.no_grad():
            f = F.normalize(model.encode_image(x).to(dtype), dim=-1)
        feats.append(f)
    return torch.cat(feats) if feats else torch.empty(0, device=device, dtype=dtype)


def run_seed(dataset, seed, cfg, model, preprocess, tokenizer, device, dtype):
    split_fp = os.path.join(ROOT, "data", "splits", f"{dataset}_seed{seed}.csv")
    if not os.path.exists(split_fp):
        print(f"[停止] 缺少 {split_fp}")
        return None
    df = pd.read_csv(split_fp)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    train_df = df[df["split"] == "base_train"]
    base_classes = sorted(train_df["class_name"].unique())
    all_classes = sorted(df["class_name"].unique())
    c_base, c_all = len(base_classes), len(all_classes)
    base_idx = [all_classes.index(c) for c in base_classes]
    c2i = {c: i for i, c in enumerate(base_classes)}

    tr_feat = encode_images(df, cfg, model, preprocess, device, dtype, ["base_train"])
    tr_lab = torch.tensor([c2i[c] for c in train_df["class_name"].tolist()], device=device)
    test_df = df[df["split"].isin(["base_test", "novel_test"])].reset_index(drop=True)
    te_feat = encode_images(df, cfg, model, preprocess, device, dtype,
                            ["base_test", "novel_test"])

    w_text = S.encode_text_all(model, tokenizer, all_classes, device).to(dtype)
    scale = float(model.logit_scale.exp().detach())
    text_l = S.text_logits(te_feat, w_text, scale)
    text_l_base = text_l[:, base_idx]                       # [B, C_base]
    text_support = S.text_logits(tr_feat, w_text, scale)[:, base_idx]

    # ---- Tip-Adapter cache（training-free）----
    keys, values = T.build_cache(tr_feat, tr_lab, c_base)
    alpha, beta, loo_acc, grid = T.loo_select_alpha_beta(
        keys, values, tr_lab, text_support)
    cache_l_base = T.cache_logits(te_feat, keys, values, beta)
    cache_l = torch.zeros_like(text_l)
    cache_l[:, base_idx] = cache_l_base

    # ---- 原 SCG 视觉分支（线性探针）作对照 ----
    w_vis = S.train_visual_probe(
        tr_feat, tr_lab, c_base,
        epochs=int(cfg.get("scg_epochs", 300)), lr=float(cfg.get("scg_lr", 0.05)))
    vis_l = S.visual_logits_all(te_feat, w_vis, base_idx, c_all)

    # ---- SCG 门控（用文本可靠性，与分支无关）----
    rel = S.estimate_reliability(tr_feat, w_text, scale, tr_lab, base_idx, c_base)
    g_base = S.build_gate(rel, gate_k=float(cfg.get("gate_k", 4.0)),
                          gate_floor=float(cfg.get("gate_floor", 0.2)))

    z_text = S.zscore_per_sample(text_l)
    is_base_test = (test_df["split"] == "base_test").to_numpy()
    gts = test_df["class_name"].tolist()

    # alpha 说明：support 留一选 α 会偏向大 α（support 检索同类必然高分），
    # 使 novel 系统性吃亏。故主结果同时报告固定 α=1.0（文献保守起点），
    # 并把 support-selected α 作为对照，避免把 base-biased 选择伪装成公平调参。
    logits_map = {
        "clip0": text_l,
        "tip_raw": alpha * cache_l + text_l,                       # support 选α（base-biased）
        "tip_raw_a1": 1.0 * cache_l + text_l,                      # 固定 α=1
        "tip_cal": alpha * S.zscore_per_sample(cache_l) + text_l,
        "scg_vis": S.fuse_calibrated(text_l, vis_l, g_base, base_idx, c_all),
        # tip_scg 走 SCG 的 z-score 校准融合，α 不参与（尺度由校准统一），
        # 这正是 SCG 相对标准 Tip-Adapter"手调 α"的优势，无需再报 α=1 变体。
        "tip_scg": S.fuse_calibrated(text_l, cache_l, g_base, base_idx, c_all),
    }

    out = {"dataset": dataset, "seed": seed, "alpha": round(alpha, 4),
           "beta": round(beta, 4), "loo_acc": round(loo_acc, 4),
           "n_base": c_base, "n_novel": c_all - c_base, "methods": {}}
    base_class_set = set(base_classes)
    for m, logits in logits_map.items():
        pred = logits.argmax(dim=-1).cpu().tolist()
        b_idx = [j for j in range(len(gts)) if is_base_test[j]]
        n_idx = [j for j in range(len(gts)) if not is_base_test[j]]
        b = sum(all_classes[pred[j]] == gts[j] for j in b_idx) / max(len(b_idx), 1)
        n = sum(all_classes[pred[j]] == gts[j] for j in n_idx) / max(len(n_idx), 1)
        hm = 2 * b * n / (b + n) if (b + n) > 0 else 0.0
        squeeze = sum(all_classes[pred[j]] in base_class_set for j in n_idx) / max(len(n_idx), 1)
        out["methods"][m] = {"base_acc": round(b, 4), "novel_acc": round(n, 4),
                             "hm": round(hm, 4), "squeeze_rate": round(squeeze, 4),
                             "n_base_test": len(b_idx), "n_novel_test": len(n_idx)}
    out["alpha_grid"] = {f"a{a}_b{b}": round(v, 4) for (a, b), v in grid.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "raa.yaml"))
    ap.add_argument("--dataset", default="dtd")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--tag", default="v1")
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    if not torch.cuda.is_available():
        print("[停止] CUDA 不可用")
        sys.exit(1)
    device = "cuda"
    dtype = torch.float32
    model, _, preprocess = open_clip.create_model_and_transforms(
        cfg["backbone"], pretrained=cfg["pretrained"])
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tokenizer = open_clip.get_tokenizer(cfg["backbone"])

    t0 = time.time()
    # 逐 seed 断点：每完成一个 seed 立即落盘，重跑跳过已完成 seed（防长跑中断）
    outdir = os.path.join(ROOT, "results", args.dataset)
    os.makedirs(outdir, exist_ok=True)
    fp = os.path.join(outdir, f"tip_{args.tag}.json")
    done = {}
    if os.path.exists(fp) and not os.environ.get("FRESH_TIP"):
        try:
            prev = json.load(open(fp, encoding="utf-8"))
            done = {r["seed"]: r for r in prev.get("per_seed", [])}
        except Exception:
            done = {}
    results = list(done.values())
    if done:
        print(f"[断点] 已有 seed {sorted(done)}，跳过", flush=True)
    for s in args.seeds:
        if s in done:
            continue
        r = run_seed(args.dataset, s, cfg, model, preprocess, tokenizer, device, dtype)
        if r is None:
            continue
        results.append(r)
        # 立即把当前累积结果落盘
        partial = {"dataset": args.dataset, "tag": args.tag, "methods": METHODS,
                   "n_seeds": len(results), "summary": {},
                   "per_seed": sorted(results, key=lambda x: x["seed"]),
                   "seconds": round(time.time() - t0, 1),
                   "protocol_note": "partial-checkpoint; rerun same command to resume"}
        with open(fp, "w", encoding="utf-8") as f:
            json.dump(partial, f, indent=2, ensure_ascii=False)
        print(f"[seed {s}] alpha={r['alpha']} beta={r['beta']} loo={r['loo_acc']} | " +
              " | ".join(f"{m}:HM={d['hm']:.4f}(B{d['base_acc']:.3f}/N{d['novel_acc']:.3f}/Sq{d['squeeze_rate']:.3f})"
                         for m, d in r["methods"].items()), flush=True)

    if not results:
        print("[停止] 无结果")
        return 1
    summary = {}
    for m in METHODS:
        summary[m] = {}
        for k in ["base_acc", "novel_acc", "hm", "squeeze_rate"]:
            vals = [r["methods"][m][k] for r in results]
            summary[m][k] = {"mean": round(sum(vals) / len(vals), 4),
                             "std": round((sum((v - sum(vals) / len(vals)) ** 2 for v in vals) / len(vals)) ** 0.5, 4)}
    out = {"dataset": args.dataset, "tag": args.tag, "methods": METHODS,
           "n_seeds": len(results), "summary": summary, "per_seed": results,
           "seconds": round(time.time() - t0, 1)}
    outdir = os.path.join(ROOT, "results", args.dataset)
    os.makedirs(outdir, exist_ok=True)
    fp = os.path.join(outdir, f"tip_{args.tag}.json")
    with open(fp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("\n=== 汇总 ===")
    for m in METHODS:
        d = summary[m]
        print(f"  {m:<10} HM={d['hm']['mean']:.4f}±{d['hm']['std']:.4f} "
              f"B={d['base_acc']['mean']:.4f} N={d['novel_acc']['mean']:.4f} "
              f"Sq={d['squeeze_rate']['mean']:.4f}")
    print(f"\n用时 {out['seconds']}s，结果 {fp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
