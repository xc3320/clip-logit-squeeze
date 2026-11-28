# 数据目录说明

本工程**只使用真实公开数据，不内置、不生成任何合成样本**。任何结论都不得基于合成数据。

## 当前数据状态（2026-11-28 实测）

| 数据集 | 类别 | 用途 | 状态 | 真实来源 |
|---|---:|---|---|---|
| Caltech101 | 101 | 迁移数据集 | 已就位 | Hugging Face 镜像（公开） |
| OxfordPets | 37 | 迁移数据集 | 已就位 | Oxford VGG images.tar.gz + annotations.tar.gz |
| Flowers102 | 102 | 迁移数据集 | 已就位 | Oxford VGG 102flowers.tgz + imagelabels.mat；类名表 cat_to_name.json（学名） |
| DTD | 47 | 迁移数据集 | 已就位 | Oxford VGG dtd-r1.0.1.tar.gz |
| EuroSAT | 10 | 迁移数据集 | 已就位 | Hugging Face 镜像（公开） |
| ImageNet-1K | 1000 | 大规模锚点 | 已就位 | ILSVRC2012 validation split（50,000 张），仅用验证集 |

早期 README 中「Caltech101 / EuroSAT 未就位，用 FGVC-Aircraft + CIFAR100 补位」的说法已过期：
现投稿版本使用上表六个数据集，FGVC-Aircraft 与 CIFAR100 不再进入主结果。

## 划分协议

`data/splits/` 给出六个数据集 × 5 seeds 的精确 16-shot 划分 CSV（共 30 个文件）：
按类名字符串字典序取前半为 base、后半为 novel；支持集每类 16 张，其余为测试集。
ImageNet 额外说明：500 base 类（每类 16 train + 34 test）+ 500 novel 类（每类 50 test），
总计 42,000 张测试图（seed 0 实测），并用 OpenAI 官方 80 模板核对 zero-shot 68.31%（文献 68.32%）。

## 放置格式

```
data/
  <dataset>/
    annotations.csv       # 列: image_path, class_name
    images/...             # 图片文件，image_path 指向这里
  splits/
    <dataset>_seed<k>.csv  # 精确划分，随仓库公开
```

`annotations.csv` 每行一张图，两列：
- `image_path`：图片路径（绝对或相对工程根）
- `class_name`：类别名（下划线或空格均可）

图片本体因体积巨大不随仓库分发；可用各数据集官方来源重新下载，划分文件保证完全一致。

## 流程

1. 按上表来源下载图片，放成上述格式。
2. `python scripts/build_split.py --check` 确认齐备；`--dataset ... --shot 16 --seeds 0 1 2 3 4` 可复现划分。
3. `python scripts/run_decouple.py --dataset <dataset> --seeds 0 1 2 3 4` 复现主结果。
4. `results/<dataset>/*.json` 为逐 seed 实测结果，稿件所有数字均可追溯至这些文件。
