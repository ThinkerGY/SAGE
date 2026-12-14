# SAGE: Semantic Ambiguity Guided Capacity Expansion for Retrieval-Augmented Generation

[![Paper](https://img.shields.io/badge/Paper-NeurIPS%202026-7654a3)](https://neurips.cc/virtual/2026/loc/sydney/poster/150303) [![Datasets](https://img.shields.io/badge/Datasets-Hugging%20Face-FFD21E)](https://huggingface.co/datasets/osunlp/HippoRAG_2/tree/main)

[NeurIPS 2026 paper page](https://neurips.cc/virtual/2026/loc/sydney/poster/150303)

This repository contains the implementation of **SAGE**, a retrieval-augmented generation framework that identifies locally ambiguous semantic nodes and selectively expands the scoring capacity of a dense retriever.

## Overview

SAGE consists of three components:

- **Semantic indexing:** a two-layer index constructed using GMM soft clustering and node summaries.
- **Local Separability Deficit (LSD):** a margin-based diagnostic that uses document-side atomic queries and local hard negatives to identify entangled nodes.
- **Ambiguity-Conditioned Scorer (ACS):** a shared conditional hypernetwork that generates query- and node-dependent scoring functions for selected nodes.

During retrieval, SAGE routes queries to semantic nodes, applies ACS selectively, and combines node-local scores to retrieve unique passages for question answering.

## Repository structure

```text
SAGE/
├── README.md
├── requirements.txt
├── configs/
│   └── default.yaml
├── scripts/
│   ├── prepare_datasets.py
│   ├── ...
│   └── run_pipeline.sh
└── docs/
    ├── DATASETS.md
    └── REPRODUCIBILITY.md
```

## Installation

Use Python 3.10, Bash, and a CUDA-capable NVIDIA GPU. Install a PyTorch build compatible with your CUDA environment, followed by the project dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The dense encoder is [NV-Embed-v2](https://huggingface.co/nvidia/NV-Embed-v2). Node summarization, atomic query generation and QA use [Llama-3.3-70B-Instruct](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct) through an OpenAI-compatible inference service. Set the service URL and, if required, provide its API key through the environment.

```bash
export SAGE_LLM_BASE_URL=http://localhost:8000/v1
```

Use `SAGE_LLM_API_KEY` for authenticated endpoints. The inference service must be running before the LLM stages are started.

## Datasets

The supported benchmarks are NQ, PopQA, MuSiQue, 2WikiMultiHopQA, HotpotQA and NarrativeQA. Dataset files are available from the [HippoRAG 2 dataset release on Hugging Face](https://huggingface.co/datasets/osunlp/HippoRAG_2/tree/main). The data preparation script downloads the required files from a pinned revision by default; dataset files are not included in this repository.

```bash
python scripts/prepare_datasets.py --dataset nq
```

See [dataset preparation](docs/DATASETS.md) for the source revision and input formats.

## Running SAGE

Run the complete pipeline on NQ:

```bash
bash scripts/run_pipeline.sh --dataset nq --method sage
```

The pipeline performs data preparation, semantic indexing, atomic query construction, LSD detection, ACS calibration, retrieval and QA evaluation. To view the available options:

```bash
bash scripts/run_pipeline.sh --help
```

The supported retrieval methods are `sage`, `two_layer_cosine` and `nv_embed_v2`. Default settings are summarized in [configs/default.yaml](configs/default.yaml). Intermediate artifacts and evaluation outputs are stored locally in `artifacts/`.

## Evaluation

Passage retrieval is evaluated using Recall@2 and Recall@5 on the five benchmarks with supporting-passage annotations. QA performance is evaluated using token-level F1 on all six benchmarks. Benchmark questions and gold annotations are reserved for evaluation and are not used for offline LSD estimation or ACS calibration.

See [experiment notes](docs/REPRODUCIBILITY.md) for the stage ranges and evaluation outputs.

## Citation

Please cite the accompanying SAGE paper when using this repository. Third-party datasets and models are subject to their respective terms of use.
