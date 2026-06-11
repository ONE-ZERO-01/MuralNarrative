#!/usr/bin/env python3
"""构建 CBETA 经文段落向量索引 (FAISS)。

Usage:
    python scripts/build_sutra_index.py [--config configs/default.yaml]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description="Build FAISS index for sutra passages")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    config_path = PROJECT_ROOT / args.config
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    passages_path = Path(config["data"]["cbeta_processed"]) / "passages.jsonl"
    if not passages_path.exists():
        raise FileNotFoundError(f"Passages file not found: {passages_path}. Run prepare_cbeta.py first.")

    # 加载段落
    print("Loading passages...")
    passages = []
    with open(passages_path, "r", encoding="utf-8") as f:
        for line in f:
            passages.append(json.loads(line.strip()))
    print(f"  Loaded {len(passages)} passages")

    # 加载 embedding 模型
    embed_cfg = config["embedding"]
    print(f"Loading embedding model: {embed_cfg['model_name']}...")

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(embed_cfg["model_name"], device=embed_cfg.get("device", "cuda"))

    # 编码
    texts = [p["text"] for p in passages]
    batch_size = embed_cfg.get("batch_size", 256)
    print(f"Encoding {len(texts)} passages (batch_size={batch_size})...")

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=embed_cfg.get("normalize", True),
    )
    embeddings = embeddings.astype(np.float32)
    print(f"  Embedding shape: {embeddings.shape}")

    # 构建 FAISS 索引
    import faiss

    retrieval_cfg = config["retrieval"]
    dim = embeddings.shape[1]
    index_type = retrieval_cfg.get("index_type", "faiss_hnsw")

    if index_type == "faiss_flat":
        index = faiss.IndexFlatIP(dim)
    elif index_type == "faiss_hnsw":
        index = faiss.IndexHNSWFlat(dim, retrieval_cfg.get("hnsw_m", 32))
        index.hnsw.efConstruction = retrieval_cfg.get("hnsw_ef_construction", 200)
        index.hnsw.efSearch = retrieval_cfg.get("hnsw_ef_search", 128)
    else:
        index = faiss.IndexFlatIP(dim)

    print(f"Building {index_type} index (dim={dim})...")
    index.add(embeddings)
    print(f"  Index size: {index.ntotal}")

    # 保存
    output_dir = Path(config["data"]["cbeta_processed"])
    index_path = output_dir / "sutra_index.faiss"
    metadata_path = output_dir / "sutra_metadata.json"

    faiss.write_index(index, str(index_path))
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(passages, f, ensure_ascii=False)

    print(f"\nSaved index: {index_path} ({index_path.stat().st_size / 1024 / 1024:.1f} MB)")
    print(f"Saved metadata: {metadata_path}")
    print("Done!")


if __name__ == "__main__":
    main()
