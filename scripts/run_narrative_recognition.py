#!/usr/bin/env python3
"""运行壁画叙事识别完整管线。

Pipeline:
    壁画图像 → VLM 叙事描述 → 知识图谱过滤 → 经文检索 → 精排 → 输出报告

Usage:
    python scripts/run_narrative_recognition.py --image PATH [--config configs/default.yaml]
    python scripts/run_narrative_recognition.py --image_dir DIR [--config configs/default.yaml]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def run_pipeline(image_path: Path, config: dict) -> dict:
    """对单张图像运行完整识别管线。"""
    from src.models.narrative_recognizer import NarrativeRecognizer
    from src.knowledge_graph.kg_query import KnowledgeGraphQuery
    from src.retrieval.sutra_retriever import SutraRetriever, CrossEncoderReranker

    # Step 1: VLM 叙事识别
    print(f"\n{'='*60}")
    print(f"Processing: {image_path.name}")
    print(f"{'='*60}")

    print("\n[Step 1] VLM Narrative Recognition...")
    recognizer = NarrativeRecognizer(
        model_name=config["vlm"]["model_name"],
        device=config["vlm"].get("device", "auto"),
    )
    recognizer.load()
    narrative = recognizer.recognize(image_path)
    print(f"  Level 1: {narrative.narrative_level1}")
    print(f"  Level 2: {narrative.narrative_level2}")
    print(f"  Key elements: {narrative.key_elements}")
    print(f"  Possible sutra: {narrative.possible_sutra}")

    # Step 2: 知识图谱查询 — 缩窄候选范围
    print("\n[Step 2] Knowledge Graph Query...")
    kg_path = Path(config["knowledge_graph"]["json_path"])
    if kg_path.exists():
        kg = KnowledgeGraphQuery(kg_path)
        kg.load()
        candidate_sutras = kg.get_candidate_sutras(
            elements=narrative.key_elements,
            narrative_type=narrative.narrative_level2,
        )
        print(f"  Candidate sutras from KG: {candidate_sutras}")
    else:
        print("  [WARN] Knowledge graph not found, skipping KG filtering")
        candidate_sutras = None

    # Step 3: 经文检索
    print("\n[Step 3] Sutra Passage Retrieval...")
    processed_dir = Path(config["data"]["cbeta_processed"])
    index_path = processed_dir / "sutra_index.faiss"
    metadata_path = processed_dir / "sutra_metadata.json"

    if not index_path.exists():
        print("  [ERROR] FAISS index not found. Run build_sutra_index.py first.")
        return {"error": "index_not_found"}

    retriever = SutraRetriever(index_path, metadata_path, device=config["embedding"].get("device", "cuda"))
    retriever.load()

    query = _build_query(narrative)
    print(f"  Query: {query[:100]}...")

    top_k = config["retrieval"].get("top_k_retrieval", 50)
    results = retriever.search(query, top_k=top_k, sutra_filter=candidate_sutras)
    print(f"  Retrieved {len(results)} passages")

    # Step 4: Cross-Encoder 精排
    print("\n[Step 4] Cross-Encoder Reranking...")
    reranker = CrossEncoderReranker(
        model_name=config["reranker"]["model_name"],
        device=config["embedding"].get("device", "cuda"),
    )
    reranker.load()

    final_k = config["retrieval"].get("top_k_rerank", 5)
    ranked = reranker.rerank(query, results, top_k=final_k)

    # Step 5: 输出结构化报告
    print("\n[Step 5] Generating Report...")
    report = {
        "image": str(image_path),
        "narrative": asdict(narrative),
        "candidate_sutras": candidate_sutras,
        "top_passages": ranked,
    }

    _print_report(narrative, ranked)
    return report


def _build_query(narrative) -> str:
    """从叙事识别结果构建检索查询。"""
    parts = []
    if narrative.narrative_level2:
        parts.append(narrative.narrative_level2)
    if narrative.scene_type:
        parts.append(narrative.scene_type)
    if narrative.key_elements:
        parts.append("，".join(narrative.key_elements[:5]))
    if narrative.central_figure:
        parts.append(narrative.central_figure)
    return " ".join(parts) if parts else "佛教壁画场景"


def _print_report(narrative, passages: list[dict]) -> None:
    """打印格式化报告。"""
    print(f"\n{'─'*60}")
    print("  壁画叙事识别报告")
    print(f"{'─'*60}")
    print(f"  叙事类型: {narrative.narrative_level1} (置信度: {narrative.confidence})")
    print(f"  题材判定: {narrative.narrative_level2}")
    print(f"  具体场景: {narrative.narrative_level3}")
    print(f"  VLM 推测经典: {narrative.possible_sutra}")
    print()
    print("  检索对齐结果 (Top-5):")
    for i, p in enumerate(passages, 1):
        score = p.get("rerank_score", p.get("score", 0))
        print(f"    [{i}] {p['sutra_name']} (score={score:.4f})")
        print(f"        {p['text'][:80]}...")
    print(f"{'─'*60}")


def main():
    parser = argparse.ArgumentParser(description="Run mural narrative recognition pipeline")
    parser.add_argument("--image", type=str, help="Single image path")
    parser.add_argument("--image_dir", type=str, help="Directory of images")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", type=str, help="Output JSON path")
    args = parser.parse_args()

    config_path = PROJECT_ROOT / args.config
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if args.image:
        image_path = Path(args.image)
        report = run_pipeline(image_path, config)
        reports = [report]
    elif args.image_dir:
        image_dir = Path(args.image_dir)
        image_exts = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
        images = [p for p in sorted(image_dir.iterdir()) if p.suffix.lower() in image_exts]
        print(f"Found {len(images)} images in {image_dir}")
        reports = []
        for img in images:
            report = run_pipeline(img, config)
            reports.append(report)
    else:
        parser.error("Provide --image or --image_dir")
        return

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(reports, f, ensure_ascii=False, indent=2)
        print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
