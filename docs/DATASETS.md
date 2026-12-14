# Datasets

## Benchmarks

| Dataset key | Benchmark | Questions | Passages |
|---|---|---:|---:|
| `nq` | Natural Questions | 1,000 | 9,633 |
| `popqa` | PopQA | 1,000 | 8,676 |
| `musique` | MuSiQue | 1,000 | 11,656 |
| `2wiki` | 2WikiMultiHopQA | 1,000 | 6,119 |
| `hotpotqa` | HotpotQA | 1,000 | 9,811 |
| `narrativeqa` | NarrativeQA | 293 | 4,111 |

These are the dataset sizes specified in the paper.

## Data preparation

The default input source is the [HippoRAG 2 dataset release](https://huggingface.co/datasets/osunlp/HippoRAG_2), pinned to revision `488c53fb27dd28f70412e18004bd49f791600574`.

```bash
python scripts/prepare_datasets.py --dataset nq
```

Local corpus and QA files can also be supplied with `--raw-dir` and `--local-version`. The expected input names are:

| Key | Corpus file | QA file |
|---|---|---|
| `nq` | `nq_rear_corpus.json` | `nq_rear.json` |
| `popqa` | `popqa_corpus.json` | `popqa.json` |
| `musique` | `musique_corpus.json` | `musique.json` |
| `2wiki` | `2wikimultihopqa_corpus.json` | `2wikimultihopqa.json` |
| `hotpotqa` | `hotpotqa_corpus.json` | `hotpotqa.json` |
| `narrativeqa` | `narrativeqa_dev_10_doc_corpus.json` | `narrativeqa_dev_10_doc.json` |

NarrativeQA uses pre-chunked passages and requires reliable parent-document IDs for same-source filtering. If the ten distinct titles have been verified to identify the ten source documents uniquely, use `--narrative-title-as-source` during preparation. Otherwise supply explicit parent-document IDs.

## Prepared format

Each dataset is stored under `datasets/<dataset>/` with three files: `corpus.jsonl`, `questions.jsonl` and `dataset_manifest.json`.

Example corpus record:

```json
{"passage_id":"p001","source_id":"doc001","title":"Example","text":"The museum opened in 1998."}
```

Example question record:

```json
{"question_id":"q001","question":"When did the museum open?","answers":["1998"],"gold_passage_ids":["p001"]}
```

`source_id` may be null when parent metadata is unavailable, except where required for NarrativeQA. NarrativeQA does not require `gold_passage_ids`. Preparation records source provenance, counts and file hashes. Use consistent corpus and annotation files; matching counts alone do not establish identical samples.

## Evaluation protocol

Offline indexing and ACS calibration use corpus-derived information. Passage recall is computed from gold passage IDs at ranks 2 and 5, averaged over questions. QA F1 is the maximum normalized token F1 over reference answers, averaged over questions. NarrativeQA is included in QA evaluation only.

Dataset files and model weights are not bundled. Follow the original datasets' and upstream release's terms of use.
