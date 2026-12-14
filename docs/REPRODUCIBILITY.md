# Experiment notes

The repository provides the NV-Embed-v2 SAGE pipeline, flat dense retrieval and two-layer cosine retrieval. Each dataset is processed independently.

## Pipeline stages

| Steps | Stage |
|---|---|
| 0–4 | Data preparation and semantic index construction |
| 5–8 | Atomic queries, local hard negatives and LSD detection |
| 9 | ACS calibration |
| 10–11 | Retrieval and passage recall evaluation |
| 12 | QA generation and evaluation |

Use the pipeline wrapper from the repository root. For example, after constructing the offline artifacts, run retrieval and evaluation with:

```bash
bash scripts/run_pipeline.sh --dataset nq --from-step 10 --to-step 12
```

The wrapper reuses compatible completed artifacts. Use separate artifact directories for independent configurations. Individual scripts expose additional options through `--help`.

## Settings

The main settings follow the accompanying paper: 20 hard negatives, a target margin of 0.6, a selected-node ratio of 20%, two-layer ACS, and a routing budget and retrieval depth of five. The encoder and node representations remain frozen during ACS calibration.

`configs/default.yaml` summarizes the paper settings and selected runtime defaults. It is a reference file; scripts take their settings from command-line arguments and record the actual configuration in artifact manifests. Details not specified in the paper, such as filtering tolerances and numerical conventions, are defined in the corresponding scripts.

Use a compatible CUDA/PyTorch environment, the specified encoder revision, and the Llama inference service. The dependency list is a version-pinned installation specification, not an exported environment lockfile. Data revisions, model revisions and stage configurations should be kept consistent across runs.

## Evaluation outputs

- Retrieval: `artifacts/<dataset>/retrieval_evaluation/<method>/retrieval_metrics.json`
- QA: `artifacts/<dataset>/qa_evaluation/<method>/qa_metrics.json`

Evaluation scripts compute metrics from retrieved passages and generated answers. NarrativeQA is evaluated with QA F1 only. See [DATASETS.md](DATASETS.md) for the data protocol.
