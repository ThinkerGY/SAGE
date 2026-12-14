#!/usr/bin/env bash
# Run the existing SAGE Python entry points with their default settings.
# No destructive overwrite, model substitution, or benchmark-driven tuning.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-python}"
DATASET=nq
METHOD=sage
FROM=0
TO=12
DATA_DIR="$ROOT/datasets"
ARTIFACTS_DIR="$ROOT/artifacts"
DEVICE=cuda
DRY=0
RAW_DIR=''
LOCAL_VERSION=''
NARRATIVE_TITLE=0
ALLOW_MISMATCH=0
CACHE_DIR=''
LOCAL_ONLY=0
ENCODER_BATCH=8
LLM_CONCURRENCY=8
SERVED_MODEL=''
BACKEND_REVISION=''
TOKENIZER=''
TOKENIZER_REVISION=''
CONTEXT_LIMIT=131072
usage() {
  cat <<'HELP'
Usage: bash scripts/run_pipeline.sh [options]
  --dataset nq|popqa|musique|2wiki|hotpotqa|narrativeqa|all (default: nq)
  --method sage|two_layer_cosine|nv_embed_v2|all (default: sage)
  --from-step N              First stage, 0..12 (default: 0)
  --to-step N                Last stage, 0..12 (default: 12)
  --data-dir PATH            Prepared dataset directory
  --artifacts-dir PATH       Artifact directory
  --device cuda[:N]          Single visible CUDA device
  --raw-dir PATH             Use local corpus and QA files at Step 0
  --local-version LABEL      Provenance label for local input
  --narrative-title-as-source  Only after verifying the ten NarrativeQA titles
  --allow-count-mismatch     Non-paper data only; no trimming or padding
  --model-cache-dir PATH     Hugging Face model cache
  --local-files-only         Use cached encoder files
  --encoder-batch-size N     Encoder batches (default: 8)
  --llm-concurrency N        LLM requests in flight (default: 8)
  --served-model NAME        Alias for the exact Llama-3.3-70B-Instruct model
  --backend-revision ID      Verified deployment/model revision
  --tokenizer NAME_OR_PATH   Optional matching Llama tokenizer for preflight
  --tokenizer-revision ID    Optional tokenizer revision
  --context-limit N          Actual reader/atomizer service context limit
  --dry-run                  Print commands without executing them
  -h, --help                 Show this help

Environment: PYTHON, CUDA_VISIBLE_DEVICES, SAGE_LLM_BASE_URL,
SAGE_LLM_API_KEY, HF_TOKEN (when needed). The LLM service must already run.
Paths are relative to the repository root. No --overwrite is passed.
Baseline methods still require Step 0–4 with the current shared index loader;
Steps 5–9 are skipped unless sage or all is requested.
HELP
}
fail() { printf 'Error: %s\n' "$*" >&2; exit 2; }
while (($#)); do
  case "$1" in
    -h|--help) usage; exit 0;;
    --dry-run) DRY=1; shift;;
    --narrative-title-as-source) NARRATIVE_TITLE=1; shift;;
    --allow-count-mismatch) ALLOW_MISMATCH=1; shift;;
    --local-files-only) LOCAL_ONLY=1; shift;;
    --dataset|--method|--from-step|--to-step|--data-dir|--artifacts-dir|--device|--raw-dir|--local-version|--model-cache-dir|--encoder-batch-size|--llm-concurrency|--served-model|--backend-revision|--tokenizer|--tokenizer-revision|--context-limit)
      (($# >= 2)) && [[ -n "$2" && "$2" != --* ]] || fail "Missing value for $1"
      case "$1" in
        --dataset) DATASET="$2";; --method) METHOD="$2";;
        --from-step) FROM="$2";; --to-step) TO="$2";;
        --data-dir) DATA_DIR="$2";; --artifacts-dir) ARTIFACTS_DIR="$2";;
        --device) DEVICE="$2";; --raw-dir) RAW_DIR="$2";; --local-version) LOCAL_VERSION="$2";;
        --model-cache-dir) CACHE_DIR="$2";; --encoder-batch-size) ENCODER_BATCH="$2";;
        --llm-concurrency) LLM_CONCURRENCY="$2";; --served-model) SERVED_MODEL="$2";;
        --backend-revision) BACKEND_REVISION="$2";; --tokenizer) TOKENIZER="$2";;
        --tokenizer-revision) TOKENIZER_REVISION="$2";; --context-limit) CONTEXT_LIMIT="$2";;
      esac
      shift 2;;
    *) fail "Unknown option: $1";;
  esac
done
case "$DATASET" in nq|popqa|musique|2wiki|hotpotqa|narrativeqa|all) ;; *) fail 'Invalid dataset';; esac
case "$METHOD" in sage|two_layer_cosine|nv_embed_v2) METHODS=("$METHOD");; all) METHODS=(sage two_layer_cosine nv_embed_v2);; *) fail 'Invalid method';; esac
[[ "$FROM" =~ ^(0|[1-9]|1[012])$ && "$TO" =~ ^(0|[1-9]|1[012])$ ]] || fail 'Step must be 0..12'
((FROM <= TO)) || fail 'from-step must not exceed to-step'
[[ "$DEVICE" =~ ^cuda(:[0-9]+)?$ ]] || fail 'Expected CUDA device'
for n in "$ENCODER_BATCH" "$LLM_CONCURRENCY" "$CONTEXT_LIMIT"; do [[ "$n" =~ ^[1-9][0-9]*$ ]] || fail 'Expected positive integer'; done
[[ -z "$LOCAL_VERSION" || -n "$RAW_DIR" ]] || fail 'local-version requires raw-dir'
[[ -z "$TOKENIZER_REVISION" || -n "$TOKENIZER" ]] || fail 'tokenizer-revision requires tokenizer'

DS=(--dataset "$DATASET")
((ALLOW_MISMATCH == 0)) || DS+=(--allow-count-mismatch)
COMMON=("${DS[@]}" --data-dir "$DATA_DIR" --artifacts-dir "$ARTIFACTS_DIR")
GMM=("${DS[@]}" --artifacts-dir "$ARTIFACTS_DIR")
PREP=("${DS[@]}" --output-dir "$DATA_DIR" --cache-dir "$DATA_DIR/_raw")
[[ -z "$RAW_DIR" ]] || PREP+=(--raw-dir "$RAW_DIR")
[[ -z "$LOCAL_VERSION" ]] || PREP+=(--local-version "$LOCAL_VERSION")
((NARRATIVE_TITLE == 0)) || PREP+=(--narrative-title-as-source)
GPU=(--device "$DEVICE")
[[ -z "$CACHE_DIR" ]] || GPU+=(--model-cache-dir "$CACHE_DIR")
((LOCAL_ONLY == 0)) || GPU+=(--local-files-only)
ENC=("${GPU[@]}" --batch-size "$ENCODER_BATCH")
LLM=(--concurrency "$LLM_CONCURRENCY" --context-limit "$CONTEXT_LIMIT")
[[ -z "$SERVED_MODEL" ]] || LLM+=(--served-model "$SERVED_MODEL")
[[ -z "$BACKEND_REVISION" ]] || LLM+=(--backend-revision "$BACKEND_REVISION")
[[ -z "$TOKENIZER" ]] || LLM+=(--tokenizer "$TOKENIZER")
[[ -z "$TOKENIZER_REVISION" ]] || LLM+=(--tokenizer-revision "$TOKENIZER_REVISION")

run_step() {
  local step="$1" file="$2"; shift 2
  if ((step < FROM || step > TO)); then return 0; fi
  [[ -f "$ROOT/scripts/$file" ]] || fail "Missing scripts/$file"
  printf '[Step %s] ' "$step"
  printf '%q ' "$PYTHON" "scripts/$file" "$@"
  printf '\n'
  if ((DRY == 0)); then "$PYTHON" "$ROOT/scripts/$file" "$@"; fi
}

run_step 0 prepare_datasets.py "${PREP[@]}"
run_step 1 encode_passages.py "${DS[@]}" --data-dir "$DATA_DIR" --output-dir "$ARTIFACTS_DIR" "${ENC[@]}"
run_step 2 fit_gmm.py "${GMM[@]}"
run_step 2 build_semantic_nodes.py "${GMM[@]}"
run_step 3 generate_node_summaries.py "${COMMON[@]}" "${LLM[@]}"
run_step 4 encode_node_summaries.py "${COMMON[@]}" "${ENC[@]}"
run_step 4 build_semantic_index.py "${COMMON[@]}"
if [[ "$METHOD" == sage || "$METHOD" == all ]]; then
  run_step 5 generate_atomic_queries.py "${COMMON[@]}" "${LLM[@]}"
  run_step 6 validate_atomic_queries.py "${COMMON[@]}" "${LLM[@]}"
  run_step 6 encode_atomic_queries.py "${COMMON[@]}" "${ENC[@]}"
  run_step 6 filter_atomic_queries.py "${COMMON[@]}"
  run_step 7 mine_hard_negatives.py "${COMMON[@]}"
  run_step 8 detect_lsd.py "${COMMON[@]}"
  run_step 9 extract_query_tokens.py "${COMMON[@]}" "${GPU[@]}"
  run_step 9 train_acs.py "${COMMON[@]}" --device "$DEVICE"
fi
for method in "${METHODS[@]}"; do
  run_step 10 retrieve.py "${COMMON[@]}" "${GPU[@]}" --method "$method"
  run_step 11 evaluate_retrieval.py "${COMMON[@]}" --method "$method"
  run_step 12 generate_qa_answers.py "${COMMON[@]}" "${LLM[@]}" --method "$method"
  run_step 12 evaluate_qa.py "${COMMON[@]}" --method "$method"
done
printf '%s\n' 'Requested pipeline stages finished (dry-run if selected).'
