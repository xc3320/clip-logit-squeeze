#!/usr/bin/env python3
"""T2-2 干预实验：视觉 logits 缩放倍数 s 对 squeeze rate / novel drop 的剂量-反应曲线。

目的（导师第二轮 A 级提级为生存必需）：
把"尺度失配 → squeeze"从相关性观察升级为干预证据。固定 split/backbone/种子，
只改变视觉分支 logits 的缩放倍数 s ∈ {0, 0.25, 0.5, 1, 2, 4, 8}，测量：
  - squeeze_rate：novel 测试样本被判为 base 类的比例
  - novel_acc、base_acc、HM
若 squeeze rate 随 s 单调上升、novel drop 随之扩大，即为剂量-反应关系，
支持"视觉证据尺度越大、挤压越严重"的因果解释（注意：仍是干预观察，非严格因果证明）。

用法:
  python scripts/run_intervention.py --dataset dtd --seeds 0 1 2 3 4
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

SCALES = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]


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
    w_vis = S.train_visual_probe(tr_feat, tr_lab, c_base,
                                 epochs=int(cfg.get("scg_epochs", 300)),
                                 lr=float(cfg.get("scg_lr", 0.05)))

    text_l = S.text_logits(te_feat, w_text, scale)
    vis_l = S.visual_logits_all(te_feat, w_vis, base_idx, c_all)

    is_base_test = (test_df["split"] == "base_test").to_numpy()
    gts = test_df["class_name"].tolist()
    base_set = set(base_classes)
    b_idx = [j for j in range(len(gts)) if is_base_test[j]]
    n_idx = [j for j in range(len(gts)) if not is_base_test[j]]

    curve = {}
    for s in SCALES:
        logits = text_l + s * vis_l          # 唯一干预：视觉分支缩放
        pred = logits.argmax(dim=-1).cpu().tolist()
        b = sum(all_classes[pred[j]] == gts[j] for j in b_idx) / max(len(b_idx), 1)
        n = sum(all_classes[pred[j]] == gts[j] for j in n_idx) / max(len(n_idx), 1)
        hm = 2 * b * n / (b + n) if (b + n) > 0 else 0.0
        squeeze = sum(all_classes[pred[j]] in base_set for j in n_idx) / max(len(n_idx), 1)
        curve[str(s)] = {"base_acc": round(b, 4), "novel_acc": round(n, 4),
                         "hm": round(hm, 4), "squeeze_rate": round(squeeze, 4)}
    return {"dataset": dataset, "seed": seed, "scales": SCALES, "curve": curve}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "raa.yaml"))
    ap.add_argument("--dataset", default="dtd")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--fresh", action="store_true", help="忽略断点，从头跑所有 seeds")
    args = ap.parse_args()

    # 断点续跑：每完成一个 seed 落盘，重跑跳过已完成 seed
    outdir = os.path.join(ROOT, "results", args.dataset)
    os.makedirs(outdir, exist_ok=True)
    fp = os.path.join(outdir, f"intervention_{args.tag}.json")
    done_seeds = {}
    if not args.fresh and os.path.exists(fp):
        try:
            prev = json.load(open(fp, encoding="utf-8"))
            for r in prev.get("per_seed", []):
                done_seeds[r["seed"]] = r
            if done_seeds:
                print(f"[resume] 已完成 seeds {sorted(done_seeds)}，将跳过", flush=True)
        except Exception as e:
            print(f"[resume] 断点读取失败，从头跑: {e}", flush=True)

    cfg = load_cfg(args.config)
    if not torch.cuda.is_available():
        print("[停止] CUDA 不可用")
        sys.exit(1)
    model, _, preprocess = open_clip.create_model_and_transforms(
        cfg["backbone"], pretrained=cfg["pretrained"])
    model = model.cuda().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tokenizer = open_clip.get_tokenizer(cfg["backbone"])

    t0 = time.time()
    results = []
    for s in args.seeds:
        if s in done_seeds:
            results.append(done_seeds[s])
            print(f"[seed {s}] 跳过（断点已有）", flush=True)
            continue
        r = run_seed(args.dataset, s, cfg, model, preprocess, tokenizer, "cuda", torch.float32)
        if r is None:
            continue
        results.append(r)
        print(f"[seed {s}] " + " ".join(
            f"s={k}:Sq={v['squeeze_rate']:.3f}/N={v['novel_acc']:.3f}"
            for k, v in r["curve"].items()), flush=True)
        # 每完成一个 seed 落盘完整结果（含已完成 seeds），供中断续跑
        partial = {"dataset": args.dataset, "tag": args.tag, "scales": SCALES,
                   "n_seeds": len(results), "per_seed": results, "partial": True}
        with open(fp, "w", encoding="utf-8") as f:
            json.dump(partial, f, indent=2, ensure_ascii=False)

    if not results:
        return 1
    # 每 scale 跨 seeds 平均
    summary = {}
    for s in SCALES:
        pts = [r["curve"][str(s)] for r in results]
        summary[str(s)] = {k: round(sum(p[k] for p in pts) / len(pts), 4)
                           for k in ["base_acc", "novel_acc", "hm", "squeeze_rate"]}
    out = {"dataset": args.dataset, "tag": args.tag, "scales": SCALES,
           "n_seeds": len(results), "summary": summary, "per_seed": results,
           "seconds": round(time.time() - t0, 1)}
    with open(fp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("\n=== 剂量-反应曲线（跨 seeds 平均）===")
    for s in SCALES:
        d = summary[str(s)]
        print(f"  s={s:<5} squeeze={d['squeeze_rate']:.4f}  novel={d['novel_acc']:.4f}  "
              f"base={d['base_acc']:.4f}  HM={d['hm']:.4f}")
    print(f"\n用时 {out['seconds']}s，结果 {fp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
