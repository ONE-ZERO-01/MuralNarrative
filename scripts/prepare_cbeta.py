#!/usr/bin/env python3
"""下载并处理 CBETA 佛经数据，切分为检索段落。

Usage:
    python scripts/prepare_cbeta.py [--config configs/default.yaml]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 第一批目标经典（大正藏编号 → 经名）
TARGET_SUTRAS = {
    "T12n0365": "佛说观无量寿佛经",
    "T12n0366": "佛说阿弥陀经",
    "T09n0262": "妙法莲华经",
    "T14n0453": "佛说弥勒下生经",
    "T14n0475": "维摩诘所说经",
    "T03n0156": "大方便佛报恩经",
    "T16n0665": "金光明最胜王经",
    "T14n0450": "药师琉璃光如来本愿功德经",
    "T03n0190": "佛本行集经",
    "T03n0152": "六度集经",
    "T04n0202": "贤愚经",
    "T04n0203": "杂宝藏经",
}


def download_cbeta(output_dir: Path) -> None:
    """从 CBETA GitHub 仓库下载 XML 数据。"""
    cbeta_repo = "https://github.com/cbeta-org/cbeta-xml-p5a.git"
    raw_dir = output_dir / "raw"

    if (raw_dir / "T").exists():
        print(f"CBETA data already exists at {raw_dir}")
        return

    print("Downloading CBETA XML data (sparse checkout for target sutras)...")
    raw_dir.mkdir(parents=True, exist_ok=True)

    # 使用 sparse checkout 只下载需要的经典
    subprocess.run(
        ["git", "clone", "--depth=1", "--filter=blob:none", "--sparse", cbeta_repo, str(raw_dir)],
        check=True,
    )
    # 设置 sparse checkout 路径
    volumes = set()
    for sutra_id in TARGET_SUTRAS:
        vol = sutra_id.split("n")[0]  # e.g., T12
        volumes.add(vol)

    sparse_paths = [f"{vol}/" for vol in sorted(volumes)]
    subprocess.run(
        ["git", "sparse-checkout", "set"] + sparse_paths,
        cwd=str(raw_dir),
        check=True,
    )
    print(f"Downloaded CBETA volumes: {sorted(volumes)}")


def process_sutras(config: dict) -> None:
    """解析目标经典并切分为段落。"""
    from src.data_processing.cbeta_parser import parse_cbeta_xml, save_passages_jsonl

    cbeta_raw = Path(config["data"]["cbeta_raw"])
    output_path = Path(config["data"]["cbeta_processed"]) / "passages.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        output_path.unlink()

    total_passages = 0
    for sutra_id, sutra_name in TARGET_SUTRAS.items():
        vol = sutra_id.split("n")[0]
        xml_candidates = list((cbeta_raw / "raw" / vol).glob(f"**/{sutra_id}*.xml"))

        if not xml_candidates:
            print(f"  [SKIP] {sutra_id} ({sutra_name}) - XML not found")
            continue

        xml_path = xml_candidates[0]
        print(f"  Processing {sutra_id} ({sutra_name}) from {xml_path.name}")

        passages = parse_cbeta_xml(xml_path, sutra_id, sutra_name)
        save_passages_jsonl(passages, output_path)
        total_passages += len(passages)
        print(f"    → {len(passages)} passages")

    print(f"\nTotal: {total_passages} passages saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Prepare CBETA sutra data")
    parser.add_argument("--config", default="configs/default.yaml", help="Config path")
    parser.add_argument("--skip-download", action="store_true", help="Skip download step")
    args = parser.parse_args()

    config_path = PROJECT_ROOT / args.config
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    cbeta_dir = Path(config["data"]["cbeta_raw"]).parent

    if not args.skip_download:
        download_cbeta(cbeta_dir)

    print("\nProcessing sutras into passages...")
    process_sutras(config)
    print("Done!")


if __name__ == "__main__":
    main()
