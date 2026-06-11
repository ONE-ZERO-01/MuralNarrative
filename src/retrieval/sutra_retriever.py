"""佛经段落语义检索系统"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np


class SutraRetriever:
    """基于 FAISS 的经文段落检索器。"""

    def __init__(
        self,
        index_path: Path,
        metadata_path: Path,
        embedding_model: Optional[str] = None,
        device: str = "cuda",
    ):
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.embedding_model_name = embedding_model or "BAAI/bge-m3"
        self.device = device

        self._index = None
        self._metadata: list[dict] = []
        self._embed_model = None

    def load(self) -> None:
        """加载 FAISS 索引和元数据。"""
        import faiss

        self._index = faiss.read_index(str(self.index_path))
        with open(self.metadata_path, "r", encoding="utf-8") as f:
            self._metadata = json.load(f)

    def _get_embedder(self):
        if self._embed_model is None:
            from sentence_transformers import SentenceTransformer
            self._embed_model = SentenceTransformer(
                self.embedding_model_name, device=self.device
            )
        return self._embed_model

    def encode_query(self, query: str) -> np.ndarray:
        """将查询文本编码为向量。"""
        model = self._get_embedder()
        embedding = model.encode([query], normalize_embeddings=True)
        return embedding.astype(np.float32)

    def search(
        self,
        query: str,
        top_k: int = 50,
        sutra_filter: Optional[list[str]] = None,
    ) -> list[dict]:
        """检索最相关的经文段落。

        Args:
            query: 查询文本（壁画描述或关键词）
            top_k: 返回数量
            sutra_filter: 可选的经典 ID 过滤列表（由知识图谱约束）

        Returns:
            排序后的段落列表，每条包含 passage, score, metadata
        """
        if self._index is None:
            raise RuntimeError("Index not loaded. Call load() first.")

        query_vec = self.encode_query(query)

        search_k = top_k * 3 if sutra_filter else top_k
        scores, indices = self._index.search(query_vec, search_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            meta = self._metadata[idx]
            if sutra_filter and meta["sutra_id"] not in sutra_filter:
                continue
            results.append({
                "passage_id": meta["passage_id"],
                "sutra_id": meta["sutra_id"],
                "sutra_name": meta["sutra_name"],
                "text": meta["text"],
                "score": float(score),
            })
            if len(results) >= top_k:
                break

        return results


class CrossEncoderReranker:
    """Cross-Encoder 精排器。"""

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3", device: str = "cuda"):
        self.model_name = model_name
        self.device = device
        self._model = None

    def load(self) -> None:
        from sentence_transformers import CrossEncoder
        self._model = CrossEncoder(self.model_name, device=self.device)

    def rerank(
        self,
        query: str,
        candidates: list[dict],
        top_k: int = 5,
    ) -> list[dict]:
        """对候选段落进行精排。"""
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        pairs = [(query, c["text"]) for c in candidates]
        scores = self._model.predict(pairs)

        for i, c in enumerate(candidates):
            c["rerank_score"] = float(scores[i])

        ranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
        return ranked[:top_k]
