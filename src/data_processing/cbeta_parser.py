"""CBETA 佛经 XML/TEI 解析与段落切分"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterator

from bs4 import BeautifulSoup


@dataclass
class SutraPassage:
    """一个经文段落"""
    passage_id: str       # 唯一标识，如 T12n0365_p0340b_001
    sutra_id: str         # 大正藏编号，如 T12n0365
    sutra_name: str       # 经名
    volume: int           # 卷号
    page_line: str        # 页码行号，如 p0340b15
    text: str             # 段落文本
    char_count: int       # 字符数


def parse_cbeta_xml(xml_path: Path, sutra_id: str, sutra_name: str) -> list[SutraPassage]:
    """解析 CBETA XML 文件，提取正文段落。"""
    with open(xml_path, "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f, "lxml-xml")

    body = soup.find("body") or soup
    paragraphs: list[str] = []

    for p_tag in body.find_all(["p", "lg"]):
        text = p_tag.get_text(strip=True)
        text = re.sub(r"\s+", "", text)
        if len(text) >= 10:
            paragraphs.append(text)

    return _split_paragraphs(paragraphs, sutra_id, sutra_name)


def _split_paragraphs(
    paragraphs: list[str],
    sutra_id: str,
    sutra_name: str,
    min_chars: int = 50,
    max_chars: int = 300,
    overlap_chars: int = 30,
) -> list[SutraPassage]:
    """将原始段落按长度切分为适合检索的片段。"""
    passages: list[SutraPassage] = []
    idx = 0

    for para in paragraphs:
        if len(para) <= max_chars:
            if len(para) >= min_chars:
                passages.append(SutraPassage(
                    passage_id=f"{sutra_id}_{idx:04d}",
                    sutra_id=sutra_id,
                    sutra_name=sutra_name,
                    volume=1,
                    page_line="",
                    text=para,
                    char_count=len(para),
                ))
                idx += 1
        else:
            chunks = _chunk_text(para, max_chars, overlap_chars)
            for chunk in chunks:
                if len(chunk) >= min_chars:
                    passages.append(SutraPassage(
                        passage_id=f"{sutra_id}_{idx:04d}",
                        sutra_id=sutra_id,
                        sutra_name=sutra_name,
                        volume=1,
                        page_line="",
                        text=chunk,
                        char_count=len(chunk),
                    ))
                    idx += 1

    return passages


def _chunk_text(text: str, max_chars: int, overlap: int) -> list[str]:
    """按标点优先位置切分长文本。"""
    split_chars = "。；！？"
    chunks = []
    start = 0

    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            split_pos = -1
            for i in range(end - 1, max(start + max_chars // 2, start), -1):
                if text[i] in split_chars:
                    split_pos = i + 1
                    break
            if split_pos > start:
                end = split_pos

        chunks.append(text[start:end])
        start = end - overlap if end < len(text) else end

    return chunks


def save_passages_jsonl(passages: list[SutraPassage], output_path: Path) -> None:
    """保存段落到 JSONL 文件。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "a", encoding="utf-8") as f:
        for p in passages:
            f.write(json.dumps(asdict(p), ensure_ascii=False) + "\n")


def load_passages_jsonl(path: Path) -> list[SutraPassage]:
    """从 JSONL 文件加载段落。"""
    passages = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line.strip())
            passages.append(SutraPassage(**data))
    return passages
