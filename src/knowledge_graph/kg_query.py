"""知识图谱查询接口 — 根据视觉元素检索候选经典"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional


class KnowledgeGraphQuery:
    """基于 JSON 文件的轻量知识图谱查询。"""

    def __init__(self, kg_path: Path):
        self.kg_path = kg_path
        self._data: dict = {}

    def load(self) -> None:
        with open(self.kg_path, "r", encoding="utf-8") as f:
            self._data = json.load(f)

    @property
    def transformations(self) -> list[dict]:
        return self._data.get("transformations", [])

    @property
    def visual_vocabulary(self) -> dict:
        return self._data.get("visual_vocabulary", {})

    def query_by_visual_elements(
        self,
        elements: list[str],
        top_k: int = 5,
    ) -> list[dict]:
        """根据视觉元素列表匹配最可能的经变画类型。

        使用简单的关键词重叠度排序。
        """
        scores = []
        for trans in self.transformations:
            markers = set(trans.get("key_visual_markers", []))
            overlap = len(markers.intersection(set(elements)))
            if overlap > 0:
                scores.append({
                    "transformation_id": trans["id"],
                    "name_zh": trans["name_zh"],
                    "sutra_id": trans["sutra_id"],
                    "match_count": overlap,
                    "matched_markers": list(markers.intersection(set(elements))),
                    "total_markers": len(markers),
                    "score": overlap / max(len(markers), 1),
                })

        scores.sort(key=lambda x: x["score"], reverse=True)
        return scores[:top_k]

    def query_by_narrative_type(self, narrative_type: str) -> list[dict]:
        """根据叙事类型名称精确匹配。"""
        results = []
        for trans in self.transformations:
            if narrative_type in (trans.get("name_zh", ""), trans.get("name_en", "")):
                results.append(trans)
        return results

    def get_candidate_sutras(
        self,
        elements: list[str],
        narrative_type: Optional[str] = None,
    ) -> list[str]:
        """获取候选经典 ID 列表（用于约束检索范围）。"""
        sutra_ids = set()

        if narrative_type:
            matches = self.query_by_narrative_type(narrative_type)
            for m in matches:
                sutra_ids.add(m["sutra_id"])

        if elements:
            matches = self.query_by_visual_elements(elements, top_k=5)
            for m in matches:
                sutra_ids.add(m["sutra_id"])

        return list(sutra_ids)
