#!/usr/bin/env python3
"""ImageNet val 第三方镜像标签质量 sanity check（阻断项，支持断点续跑）。

原理：CLIP ViT-B/16 + openai 权重在 ImageNet val 1000 类零样本 top-1。
参考值必须与协议同口径：
  - 80 模板 ensemble + IMAGENET_CLASSNAMES: 68.32% (Radford et al. 2021)
  - 单模板 'a photo of a {}'            : 66.72% (PerceptionCLIP 2024)
  - 我方 synset 类名(cock/water ouzel)会再低约 2-3 点，属表述差异非标签错误。

防中断设计：
  - 文本特征缓存 w_text_<tag>.pt（80 模板编码 8 万条句子较慢，缓存后重连免重算）
  - 进度检查点 _sanity_ckpt_<tag>.json（每个 batch 落盘 correct/processed）
  - 中断后重跑同一命令自动从断点继续；完成后自动清理 checkpoint。

用法:
  python scripts/sanity_imagenet.py --max-per-class 50 --templates openai80 --class-names official
  bash scripts/resume_sanity.sh     # 固定重跑入口，中断后直接跑它续上
"""
import argparse
import os
import sys
import json
import torch
import torch.nn.functional as F
import open_clip
import yaml
import pandas as pd
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import models_scg as S  # noqa: E402


def run_tag(args):
    """配置签名，用于隔离不同配置的缓存/断点文件。"""
    return f"{args.templates}_{args.class_names}_mpc{args.max_per_class}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-class", type=int, default=50)
    ap.add_argument("--templates", choices=["single", "openai80"], default="openai80",
                    help="single='a photo of a {}' 单模板; openai80=官方80模板ensemble")
    ap.add_argument("--class-names", choices=["synset", "official"], default="synset",
                    help="synset=我方wnid映射类名; official=open_clip IMAGENET_CLASSNAMES")
    ap.add_argument("--log-every", type=int, default=25, help="每 N 个 batch 打印一次进度")
    ap.add_argument("--fresh", action="store_true", help="忽略断点与缓存，从头重跑")
    args = ap.parse_args()

    tag = run_tag(args)
    res_dir = os.path.join(ROOT, "results", "imagenet")
    os.makedirs(res_dir, exist_ok=True)
    ckpt_p = os.path.join(res_dir, f"_sanity_ckpt_{tag}.json")
    wtext_p = os.path.join(res_dir, f"_sanity_wtext_{tag}.pt")

    cfg_path = os.path.join(ROOT, "configs", "raa.yaml")
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if cfg.get("fp16") else torch.float32

    model, _, preprocess = open_clip.create_model_and_transforms(
        cfg["backbone"], pretrained=cfg["pretrained"])
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer(cfg["backbone"])

    ann = pd.read_csv(os.path.join(ROOT, "data", "imagenet", "annotations.csv"))
    classes = sorted(ann["class_name"].unique())
    print(f"classes={len(classes)} (expect 1000)", flush=True)

    # official 模式：经 wnid 桥接建立 synset名 -> open_clip 官方类名，仅用于文本编码。
    syn2off = None
    if args.class_names == "official":
        from open_clip import IMAGENET_CLASSNAMES
        wmap = json.load(open(os.path.join(ROOT, "data", "imagenet", "wnid_to_name.json"),
                              encoding="utf-8"))
        wnids = sorted(wmap.keys())  # wnid 数字序 == label index
        official = [c.replace("_", " ") for c in IMAGENET_CLASSNAMES]
        syn2off = {wmap[w]: official[i] for i, w in enumerate(wnids)}
        missing = set(classes) - set(syn2off)
        assert not missing, f"classes missing official mapping: {missing}"
        print(f"class names: official IMAGENET_CLASSNAMES via wnid bridge "
              f"({len(syn2off)} mappings; e.g. cock->rooster)", flush=True)
    else:
        print("class names: ours synset names (e.g. cock, water ouzel)", flush=True)

    # 每个类取最多 max-per-class 张，凑成完整 1000 类评估
    parts = []
    for c in classes:
        parts.append(ann[ann["class_name"] == c].head(args.max_per_class))
    ev = pd.concat(parts).reset_index(drop=True)
    paths = ev["image_path"].tolist()
    gts = ev["class_name"].tolist()
    print(f"eval images={len(ev)} (expect 50000 at 50/class)", flush=True)

    # ---- 文本特征缓存（80 模板编码慢，缓存后重连免重算）----
    w_text = None
    if not args.fresh and os.path.exists(wtext_p):
        try:
            cached = torch.load(wtext_p, map_location="cpu")
            if cached.shape[0] == len(classes):
                w_text = cached.to(device).to(dtype)
                print(f"[cache] text features loaded: {os.path.basename(wtext_p)}", flush=True)
        except Exception as e:
            print(f"[cache] corrupt, will recompute: {e}", flush=True)

    if w_text is None:
        with torch.no_grad():
            if args.templates == "openai80":
                from open_clip import OPENAI_IMAGENET_TEMPLATES
                w_texts = []
                for c in classes:
                    cname = (syn2off[c] if syn2off else c).replace("_", " ")
                    texts = tokenizer([t(cname) for t in OPENAI_IMAGENET_TEMPLATES]).to(device)
                    tw = model.encode_text(texts)
                    w_texts.append(F.normalize(tw.mean(dim=0, keepdim=True)).squeeze(0))
                w_text = torch.stack(w_texts)
                print(f"text encoder: OpenAI 80-template ensemble "
                      f"({len(OPENAI_IMAGENET_TEMPLATES)} templates)", flush=True)
            else:
                cls_for_text = [syn2off[c] if syn2off else c for c in classes]
                w_text = S.encode_text_all(model, tokenizer, cls_for_text, device)
                print("text encoder: single template 'a photo of a {}'", flush=True)
            w_text = w_text.to(dtype)
        torch.save(w_text.detach().cpu(), wtext_p)
        print(f"[cache] text features saved: {os.path.basename(wtext_p)}", flush=True)

    scale = float(model.logit_scale.exp().detach())

    # ---- 断点续跑 ----
    cfg_sig = {"templates": args.templates, "class_names": args.class_names,
               "max_per_class": args.max_per_class, "backbone": cfg["backbone"],
               "pretrained": cfg["pretrained"], "n_images": len(paths)}
    start_i, correct, total = 0, 0, 0
    if not args.fresh and os.path.exists(ckpt_p):
        try:
            ck = json.load(open(ckpt_p))
            if ck.get("config") == cfg_sig and 0 <= ck["processed"] <= len(paths):
                start_i = ck["processed"]
                correct = ck["correct"]
                print(f"[resume] from checkpoint: {start_i}/{len(paths)} "
                      f"correct={correct} top1={correct/start_i if start_i else 0:.4f}", flush=True)
            else:
                print("[resume] config mismatch or invalid, ignore checkpoint", flush=True)
        except Exception as e:
            print(f"[resume] corrupt checkpoint, ignore: {e}", flush=True)

    bs = int(cfg.get("eval_batch", 64))
    c2i = {c: i for i, c in enumerate(classes)}
    model.eval()
    for i in range(start_i, len(paths), bs):
        chunk = paths[i:i + bs]
        try:
            imgs = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in chunk]).to(device)
        except Exception as e:
            print(f"[WARN] batch {i} image read failed, skip: {e}", flush=True)
            continue
        with torch.no_grad():
            feat = F.normalize(model.encode_image(imgs).to(dtype), dim=-1)
            logits = scale * feat @ w_text.T
        pred = logits.argmax(dim=-1).cpu().tolist()
        for j, p in enumerate(pred):
            correct += int(classes[p] == gts[i + j])
        total = i + len(chunk)
        # 每个 batch 落盘进度（文件仅几百字节，开销可忽略）
        with open(ckpt_p, "w") as f:
            json.dump({"config": cfg_sig, "processed": total,
                       "correct": correct, "top1": correct / total}, f)
        bi = i // bs
        if bi % args.log_every == 0 or total == len(paths):
            print(f"  {total}/{len(paths)} running top1={correct/total:.4f} "
                  f"[checkpoint saved]", flush=True)

    top1 = correct / total
    ref = 0.6832 if args.templates == "openai80" else 0.6672
    verdict = "PASS" if abs(top1 - ref) <= 0.02 else "FAIL"
    print(f"\n=== SANITY CHECK: CLIP zero-shot top-1 = {top1:.4f} ({correct}/{total}) ===", flush=True)
    print(f"templates={args.templates}; class_names={args.class_names}; "
          f"reference ~{ref:.4f}; tolerance +-0.02", flush=True)
    print(f"VERDICT: {verdict}", flush=True)
    if verdict == "FAIL":
        print("NOTE: FAIL may indicate label-mapping error OR prompt-protocol mismatch.", flush=True)

    out = {"top1": top1, "correct": correct, "total": total,
           "classes": len(classes), "max_per_class": args.max_per_class,
           "templates": args.templates, "class_names": args.class_names,
           "reference": ref, "verdict": verdict}
    with open(os.path.join(res_dir, f"sanity_zs_{args.templates}_{args.class_names}.json"), "w") as f:
        json.dump(out, f, indent=2)
    # 完成后清理断点（文本特征缓存保留，便于复跑其它协议）
    if os.path.exists(ckpt_p):
        os.remove(ckpt_p)
        print("[resume] checkpoint cleared (run complete)", flush=True)
    return 0 if verdict == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
