"""评估指标计算"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np


def top_k_accuracy(predictions: list[list[str]], labels: list[str], k: int = 5) -> float:
    """Top-K 准确率。predictions[i] 是第 i 个样本的 top-k 预测列表。"""
    correct = 0
    for preds, label in zip(predictions, labels):
        if label in preds[:k]:
            correct += 1
    return correct / max(len(labels), 1)


def mrr(predictions: list[list[str]], labels: list[str]) -> float:
    """Mean Reciprocal Rank."""
    rr_sum = 0.0
    for preds, label in zip(predictions, labels):
        for rank, pred in enumerate(preds, 1):
            if pred == label:
                rr_sum += 1.0 / rank
                break
    return rr_sum / max(len(labels), 1)


def ndcg_at_k(predictions: list[list[str]], labels: list[str], k: int = 10) -> float:
    """NDCG@K (binary relevance)."""
    ndcg_sum = 0.0
    for preds, label in zip(predictions, labels):
        dcg = 0.0
        for rank, pred in enumerate(preds[:k], 1):
            if pred == label:
                dcg += 1.0 / np.log2(rank + 1)
                break
        idcg = 1.0 / np.log2(2)  # ideal: relevant at rank 1
        ndcg_sum += dcg / idcg
    return ndcg_sum / max(len(labels), 1)


def hallucination_rate(
    predicted_sutras: list[str],
    valid_sutra_ids: set[str],
) -> dict[str, float]:
    """计算经名幻觉率。"""
    total = len(predicted_sutras)
    hallucinated = sum(1 for s in predicted_sutras if s and s not in valid_sutra_ids)
    return {
        "total_predictions": total,
        "hallucinated": hallucinated,
        "hallucination_rate": hallucinated / max(total, 1),
    }


def classification_report(
    predictions: list[str],
    labels: list[str],
) -> dict[str, Any]:
    """分类指标报告（accuracy, per-class precision/recall/f1, macro-f1）。"""
    classes = sorted(set(labels))
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)

    correct = 0
    for pred, label in zip(predictions, labels):
        if pred == label:
            correct += 1
            tp[label] += 1
        else:
            fp[pred] += 1
            fn[label] += 1

    per_class = {}
    f1_scores = []
    for cls in classes:
        precision = tp[cls] / max(tp[cls] + fp[cls], 1)
        recall = tp[cls] / max(tp[cls] + fn[cls], 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-8)
        per_class[cls] = {"precision": precision, "recall": recall, "f1": f1}
        f1_scores.append(f1)

    return {
        "accuracy": correct / max(len(labels), 1),
        "macro_f1": np.mean(f1_scores) if f1_scores else 0.0,
        "per_class": per_class,
    }
