#!/usr/bin/env python3
"""在 MuralNarrative-Bench 上评估系统性能。

Usage:
    python scripts/evaluate.py --predictions results/outputs/predictions.json \
                               --benchmark data/annotations/mural_narrative_bench.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import (
    top_k_accuracy,
    mrr,
    ndcg_at_k,
    hallucination_rate,
    classification_report,
)


def load_json(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_narrative_classification(predictions: list[dict], benchmark: list[dict]) -> dict:
    """评估叙事类型分类。"""
    pred_labels = [p["narrative"]["narrative_level1"] for p in predictions]
    true_labels = [b["narrative_type"] for b in benchmark]

    report = classification_report(pred_labels, true_labels)
    print("\n=== Narrative Type Classification (Level 1) ===")
    print(f"  Accuracy: {report['accuracy']:.4f}")
    print(f"  Macro-F1: {report['macro_f1']:.4f}")
    return report


def evaluate_sutra_matching(predictions: list[dict], benchmark: list[dict], k_values: list[int]) -> dict:
    """评估经典匹配。"""
    pred_lists = []
    true_sutras = []

    for pred, gold in zip(predictions, benchmark):
        passages = pred.get("top_passages", [])
        pred_sutra_ids = [p["sutra_id"] for p in passages]
        pred_lists.append(pred_sutra_ids)
        true_sutras.append(gold["sutra_ref"].split("_")[0] if "_" in gold.get("sutra_ref", "") else gold.get("sutra_name", ""))

    print("\n=== Sutra Matching ===")
    results = {}
    for k in k_values:
        acc = top_k_accuracy(pred_lists, true_sutras, k=k)
        results[f"top_{k}_accuracy"] = acc
        print(f"  Top-{k} Accuracy: {acc:.4f}")

    mrr_score = mrr(pred_lists, true_sutras)
    results["mrr"] = mrr_score
    print(f"  MRR: {mrr_score:.4f}")

    return results


def evaluate_passage_retrieval(predictions: list[dict], benchmark: list[dict], k_values: list[int]) -> dict:
    """评估段落级检索精度。"""
    pred_lists = []
    true_passages = []

    for pred, gold in zip(predictions, benchmark):
        if not gold.get("sutra_ref"):
            continue
        passages = pred.get("top_passages", [])
        pred_ids = [p["passage_id"] for p in passages]
        pred_lists.append(pred_ids)
        true_passages.append(gold["sutra_ref"])

    if not true_passages:
        print("\n=== Passage Retrieval === (no annotations with passage refs)")
        return {}

    print("\n=== Passage Retrieval ===")
    results = {}
    for k in k_values:
        ndcg = ndcg_at_k(pred_lists, true_passages, k=k)
        results[f"ndcg@{k}"] = ndcg
        print(f"  NDCG@{k}: {ndcg:.4f}")

    return results


def evaluate_hallucination(predictions: list[dict], valid_sutra_ids: set[str]) -> dict:
    """评估幻觉率。"""
    predicted_sutras = []
    for pred in predictions:
        sutra = pred.get("narrative", {}).get("possible_sutra")
        if sutra:
            predicted_sutras.append(sutra)

    result = hallucination_rate(predicted_sutras, valid_sutra_ids)
    print(f"\n=== Hallucination Analysis ===")
    print(f"  Total sutra predictions: {result['total_predictions']}")
    print(f"  Hallucinated: {result['hallucinated']}")
    print(f"  Hallucination rate: {result['hallucination_rate']:.4f}")
    return result


def main():
    parser = argparse.ArgumentParser(description="Evaluate on MuralNarrative-Bench")
    parser.add_argument("--predictions", required=True, help="Predictions JSON")
    parser.add_argument("--benchmark", required=True, help="Benchmark JSON")
    parser.add_argument("--output", help="Save evaluation results to JSON")
    args = parser.parse_args()

    predictions = load_json(Path(args.predictions))
    benchmark = load_json(Path(args.benchmark))

    assert len(predictions) == len(benchmark), (
        f"Mismatch: {len(predictions)} predictions vs {len(benchmark)} benchmark items"
    )

    k_values = [1, 3, 5, 10]

    valid_sutra_ids = {b.get("sutra_ref", "").split("_")[0] for b in benchmark if b.get("sutra_ref")}

    results = {
        "classification": evaluate_narrative_classification(predictions, benchmark),
        "sutra_matching": evaluate_sutra_matching(predictions, benchmark, k_values),
        "passage_retrieval": evaluate_passage_retrieval(predictions, benchmark, k_values),
        "hallucination": evaluate_hallucination(predictions, valid_sutra_ids),
    }

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
