#!/usr/bin/env bash
# RN50 多骨干对照：固定重连入口。
# 中断后直接重跑本脚本即可，run_scg.py 会自动跳过已落盘的 seeds。
# 若要强制从头重跑，在 python 命令后加 --fresh。
set -euo pipefail
cd "$(dirname "$0")/.."

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
EXTRA=()
if [ "${FRESH:-0}" = "1" ]; then EXTRA+=(--fresh); fi

for ds in caltech101 oxfordpets flowers102 dtd eurosat; do
  echo "=== RN50 SCG $ds ==="
  python scripts/run_scg.py \
    --config configs/rn50.yaml \
    --dataset "$ds" \
    --seeds 0 1 2 3 4 \
    --tag rn50 \
    "${EXTRA[@]}"
done

echo "=== RN50 5 数据集完成 ==="
