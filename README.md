# Suppressing Novel-Class Misclassification in CLIP Few-Shot Adaptation

Official code for the manuscript *Suppressing Novel-Class Misclassification in CLIP
Few-Shot Adaptation: Scale-Calibrated Gating and Decoupled Inference*
(submitted to **Applied Intelligence**).

## What this repository contains

- `scripts/`: data-split construction, CLIP/linear-probe evaluation, SCG, decoupled
  inference, the unsupervised router, the dose-response intervention, the
  Tip-Adapter reproduction, and all figure-generation scripts.
- `data/splits/`: the exact 16-shot base/novel split CSVs for seeds 0–4 on all six
  datasets (no synthetic samples).
- `results/<dataset>/`: per-seed JSON results for every reported number.
- `figures/`: final figures (Fig. 1 overview, Fig. 2 main results, Fig. 3
  dose-response). Figures are generated from the JSON results by the scripts in
  `scripts/`; Fig. 2 and Fig. 3 are authored as HTML/CSS/SVG and rendered with a
  headless Chromium browser (`render_html_figs.py`).

## Method summary

**Scale-calibrated gating (SCG).** The text and visual logits are standardized
per sample before fusion, so the gate reflects branch reliability rather than raw
logit magnitude. Only a linear probe on frozen CLIP features is fitted.

**Decoupled inference.** Under the standard base-to-novel protocol, base samples
use the calibrated fused logits and novel samples use the frozen text logits;
novel accuracy is restored exactly, seed by seed.

**Unsupervised router.** A deployable variant that triggers only when fusion
predicts a base class while the frozen text classifier predicts a novel class —
the signature of the squeeze — requiring no test-set identity prior.

**Dose-response intervention.** Multiplying only the visual logits by a scalar
`s` monotonically raises the squeeze rate and lowers novel accuracy, establishing
a controlled causal link rather than a correlation claim.

> We deliberately do **not** report a squeeze–drop Pearson coefficient: the two
> quantities are computed from the same predictions and are nearly algebraically
> dependent. Earlier versions of this repository contained such a coefficient;
> it is withdrawn in the submitted manuscript.

## Datasets and protocol

Six datasets: **Caltech101, OxfordPets, Flowers102, DTD, EuroSAT** (transfer
datasets) and **ImageNet-1K** (large-scale anchor, validation split only).
Classes are split alphabetically into base/novel halves; 16-shot, five seeds
(0–4); CLIP ViT-B/16 (OpenAI weights, fp32) unless stated otherwise. A ResNet-50
control uses the same splits and hyperparameters.

Prompt-learning rows (PromptSRC, MaPLe) are literature values on the official
CoOp protocol (three seeds) and are **not directly comparable** to our split.

## Reproducing

```bash
pip install -r requirements.txt

# 1. Build the exact splits (data images must be placed as described in DATA_README.md)
python scripts/build_split.py --dataset caltech101 --shot 16 --seeds 0 1 2 3 4

# 2. Main SCG + decoupled-inference results
python scripts/run_decouple.py --dataset caltech101 --seeds 0 1 2 3 4

# 3. Unsupervised router on all six datasets (ImageNet included)
python scripts/run_decouple.py --dataset imagenet --seeds 0 1 2 3 4 --variant auto

# 4. Dose-response intervention
python scripts/run_intervention.py --dataset dtd --seeds 0 1 2 3 4

# 5. Tip-Adapter reproduction (cache squeeze is not specific to our gate)
python scripts/run_tip.py --dataset imagenet --seeds 0 1 2 3 4

# 6. Regenerate figures
python scripts/build_data_figs.py
python scripts/render_html_figs.py          # requires Chromium/Edge for headless rendering
```

Per-seed JSON results are under `results/<dataset>/`; every number in the
manuscript can be traced to those files.

## Key reported results

- SCG improves HM over zero-shot CLIP on all five transfer datasets
  (+3.41 to +9.31 points).
- The unsupervised router improves HM on **6/6** datasets, including ImageNet
  (64.67 ± 0.18 vs. 63.87 ± 0.09; paired gain +0.80 ± 0.19 points over five seeds).
- A ResNet-50 backbone reproduces the HM gain pattern (mean +5.55 points).

## Authors

Che Xu, Haiping Zeng, Qiuyu Ma, Xinliang Cao, Jiezong Pan.
Corresponding author: Che Xu (xuche@gxstnu.edu.cn).

## Citation

The manuscript is under review at *Applied Intelligence*. Please cite the
published version once available.

## License

Released for research purposes. See `LICENSE`.
