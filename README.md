# MuralNarrative

**Automatic Narrative Recognition and Sutra–Mural Alignment for Dunhuang Cave Paintings**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)

MuralNarrative is an end-to-end pipeline that automatically identifies narrative content in Dunhuang mural paintings and aligns them to their source Buddhist sutra passages. Given a mural image, the system outputs structured narrative analysis with sutra citations, confidence scores, and visual evidence.

```
Mural Image → [VLM] → Structured Narrative Description
                           ↓
                     [Knowledge Graph] → Candidate Sutras
                           ↓
                     [BGE-M3 Retrieval] → Top-K Sutra Passages
                           ↓
                     [Cross-Encoder] → Re-ranked Results
                           ↓
                     [Structured Report] → Narrative ID + Sutra Alignment
```

## Key Results

| Method | R@1 | R@3 | MRR@10 |
|--------|-----|-----|--------|
| BM25 (global retrieval) | 2.8% | 7.3% | 0.086 |
| BGE-M3 (global retrieval) | 16.5% | 34.9% | 0.307 |
| **KG-guided retrieval** | **98.2%** | **100%** | **0.989** |
| **KG-guided + Cross-Encoder** | **99.1%** | **100%** | **0.995** |

> The knowledge graph narrows the search space from 39 sutras to an average of 1.6 candidates, making retrieval tractable.

## Project Structure

```
MuralNarrative/
├── configs/
│   ├── default.yaml            # Main configuration
│   └── knowledge_graph.yaml    # Seed KG (10 transformation types)
├── src/
│   ├── data_processing/        # CBETA XML parsing + passage segmentation
│   ├── knowledge_graph/        # KG query interface
│   ├── retrieval/              # FAISS vector search + cross-encoder reranking
│   └── evaluation/             # Metrics (Top-K, MRR, NDCG, hallucination)
├── scripts/
│   ├── run_narrative_recognition.py   # Main inference pipeline
│   ├── prepare_cbeta.py               # Download & parse CBETA sutras
│   ├── build_sutra_index.py           # Build FAISS index from passages
│   └── evaluate.py                    # Evaluate on a benchmark
├── paper/
│   ├── main.tex                # LaTeX source
│   └── references.bib
├── environment.yml
└── README.md
```

## Quick Start

### 1. Environment

```bash
conda env create -f environment.yml
conda activate mural_narrative
```

### 2. Prepare Sutra Data

Download the [CBETA open corpus](https://github.com/nickwtsai/CBETA-txt) and process it:

```bash
python scripts/prepare_cbeta.py
```

### 3. Build the FAISS Index

```bash
python scripts/build_sutra_index.py --config configs/default.yaml
```

### 4. Run Narrative Recognition

```bash
python scripts/run_narrative_recognition.py \
    --image path/to/mural.jpg \
    --config configs/default.yaml
```

### 5. Evaluate (requires benchmark)

```bash
python scripts/evaluate.py \
    --predictions results/outputs/predictions.json \
    --benchmark data/annotations/benchmark.json
```

## Requirements

| Component | Recommended Model | GPU VRAM |
|-----------|------------------|----------|
| VLM | Qwen2.5-VL-7B-Instruct (fp16) | ~16 GB |
| Embedding | BAAI/bge-m3 | ~2 GB |
| Reranker | BAAI/bge-reranker-v2-m3 | ~2 GB |

The pipeline can run on CPU for embedding/retrieval, but VLM inference requires a GPU with ≥16 GB VRAM.

## Data

This repository includes:

- **Knowledge Graph** (`configs/knowledge_graph.yaml`): 10 seed transformation types with visual markers and sutra mappings
- **Code**: Full pipeline source under MIT license

External data needed (not included):

- **Mural images**: e.g., MuralDH Mural512 dataset
- **CBETA sutras**: Open-access Buddhist texts from [CBETA](https://www.cbeta.org/)
- **Benchmark annotations**: MuralNarrative-Bench will be released upon paper acceptance

## Citation

If you use this work, please cite:

```bibtex
@misc{muralnarrative2025,
  title={MuralNarrative: Knowledge-Graph-Guided Retrieval for Automatic Sutra--Mural Alignment in Dunhuang Cave Paintings},
  author={Wan, Wenbo},
  year={2025},
  howpublished={\url{https://github.com/ONE-ZERO-01/MuralNarrative}}
}
```

## License

This project is licensed under the MIT License - see [LICENSE](LICENSE) for details.
