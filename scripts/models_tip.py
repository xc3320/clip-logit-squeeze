#!/usr/bin/env python3
"""Tip-Adapter cache 组件（arXiv:2207.09519, ECCV 2022, Zhang et al.）。

公式（Tip-Adapter 原文 Eq.4，training-free）：
    A       = exp(-beta * (1 - f_test @ F_train.T))     # [B, N_support] 余弦亲和度
    cache_l = A @ L_train                                # [B, C_base] 缓存检索 logits
    logits  = alpha * cache_l  +  f_test @ W_c.T         # 残差融合 CLIP 文本先验

与本项目 SCG 的接口对齐：
  - cache 只用 base 类 support 构建，cache_l 只对 base 类有值、novel 类填 0，
    与 models_scg.visual_logits_all 的"novel 填 0"完全同构 —— 因此 cache
    视觉分支同样存在 novel squeeze，SCG 的门控/校准/decouple 可直接套用。
  - 全程无梯度更新（一次性前向 + 矩阵乘），符合 training-free 口径。
  - alpha 用 support 留一交叉选择（不接触 test）；beta 固定文献值并做敏感性扫描。
"""
import torch
import torch.nn.functional as F


def build_cache(support_feats, support_labels, c_base):
    """用 base 类 support 特征构建 key-value cache。

    support_feats: [N, D] 归一化特征；support_labels: [N] 取值 0..c_base-1
    返回 keys [N, D]（归一化）与 values one-hot [N, c_base]。
    """
    keys = F.normalize(support_feats, dim=-1)
    values = F.one_hot(support_labels.long(), num_classes=c_base).float()
    return keys, values


def cache_logits(test_feats, keys, values, beta=8.0):
    """缓存检索 logits [B, C_base] = A @ L_train, A=exp(-beta*(1-cos))。"""
    sim = test_feats @ keys.T
    aff = torch.exp(-beta * (1.0 - sim))
    return aff @ values.to(dtype=aff.dtype)


def cache_logits_all(test_feats, keys, values, base_idx_in_all, c_all, beta=8.0):
    """扩展到 [B, C_all]：base 列填 cache 检索值，novel 列填 0。"""
    out = torch.zeros(test_feats.shape[0], c_all, device=test_feats.device,
                      dtype=test_feats.dtype)
    out[:, base_idx_in_all] = cache_logits(test_feats, keys, values, beta)
    return out


def loo_select_alpha_beta(keys, values, labels, text_logits_support,
                          alphas=(0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0),
                          betas=(4.0, 8.0, 16.0, 32.0)):
    """在 support 上留一交叉选择 alpha/beta，不接触 test。

    keys/values: cache；labels: [N] base 标签；
    text_logits_support: [N, C_base] support 的文本 logits（用于残差项）。
    对每个样本 i，用除 i 外的 cache 检索它，排除自身最相似键（避免平凡命中），
    用 alpha*cache_l + text_l 的 argmax 是否等于真值计分。
    返回 (best_alpha, best_beta, loo_acc)。
    """
    n = keys.shape[0]
    # 向量化留一：sim[i,j]=cos(key_i,key_j)，屏蔽对角（自身）
    sim = keys @ keys.T
    sim.fill_diagonal_(-2.0)
    labels_l = labels.long()
    results = {}
    for beta in betas:
        aff = torch.exp(-beta * (1.0 - sim))          # [N,N] 行 i 用除自身外所有 cache
        cache_l = aff @ values.to(dtype=aff.dtype)    # [N, C_base]
        for alpha in alphas:
            score = alpha * cache_l + text_logits_support
            pred = score.argmax(dim=-1)
            acc = (pred == labels_l).float().mean().item()
            results[(alpha, beta)] = acc
    best_pair = max(results, key=results.get)
    return best_pair[0], best_pair[1], results[best_pair], results
