#!/usr/bin/env bash
# ImageNet sanity check 断点续跑入口（防中断）。
# 用法：bash scripts/resume_sanity.sh
#   - 首次运行：算文本特征缓存 + 全量 50k top-1
#   - 中途断开：重跑本脚本，从 _sanity_ckpt_*.json 断点继续，文本特征免重算
#   - 验证完成后自动清理断点；结果写入 results/imagenet/sanity_zs_*.json
# 若需强制从头跑：在下面命令末尾加 --fresh
set -u
cd "$(dirname "$0")/.." || exit 1
python scripts/sanity_imagenet.py \
  --max-per-class 50 \
  --templates openai80 \
  --class-names official \
  --log-every 25
