#!/usr/bin/env python3
"""SAGE Step 1: encode corpus passages with frozen NV-Embed-v2.

Paper: Appendix D.1, B.1/B.4, G.1, Algorithm 1 (line 1).
Input: Step 0 datasets/<dataset>/corpus.jsonl (only; no benchmark queries).
Output: artifacts/<dataset>/passage_embeddings/ (one vector per passage).

The paper specifies NV-Embed-v2, full 4096-dimensional passage vectors,
L2 normalization and a frozen encoder. Batch size, maximum token length,
inference/storage precision and checkpoint revision are implementation choices,
not reported paper hyperparameters. The default revision is from the earlier
reproduction record. The model's native encode interface is used, with an
empty passage instruction and no custom pooling or text rewriting. The model
may truncate inputs beyond the configured maximum token length.

Dependencies: Python 3.10+, numpy, torch, transformers, filelock and the
NV-Embed-v2 remote-code dependencies (including sentence-transformers).
The earlier reproduction used transformers 4.42.4. The script records actual
library versions and pins the model and its remote code to the same revision.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np
from filelock import FileLock, Timeout

MODEL_ID = "nvidia/NV-Embed-v2"
DEFAULT_REVISION = "3fa59658547db50a1e8e3346cf057fd0c77ed6ef"
DIM = 4096
STORAGE_DTYPE = np.dtype("<f4")
SCHEMA_VERSION = "1.0"
NORM_ATOL = 1e-5
CHECK_ROWS = 256
DATASETS = {
    "nq": 9633,
    "popqa": 8676,
    "musique": 11656,
    "2wiki": 6119,
    "hotpotqa": 9811,
    "narrativeqa": 4111,
}
ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent if ROOT.name == "scripts" else ROOT
LOG = logging.getLogger(__name__)
VECTOR_FILE = "passage_embeddings.npy"
PARTIAL_FILE = "passage_embeddings.partial.npy"
IDS_FILE = "passage_ids.json"
CONFIG_FILE = "encoding_config.json"
MANIFEST_FILE = "encoding_manifest.json"


class EncodingError(RuntimeError):
    """Invalid input, configuration, or encoding artifact."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sync_dir(path: Path) -> None:
    # Directory fsync is supported on typical Linux filesystems. On platforms
    # without it, atomic replacement still protects against process interruption.
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def sync_file(path: Path) -> None:
    with path.open("r+b") as handle:
        os.fsync(handle.fileno())


def atomic_json(path: Path, value: Any) -> None:
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        sync_dir(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def read_corpus(path: Path) -> tuple[list[str], list[str], str]:
    """Read the exact Step 0 passage IDs and texts, preserving row order."""
    raw = path.read_bytes()
    ids: list[str] = []
    texts: list[str] = []
    seen: set[str] = set()
    for line_no, line in enumerate(raw.decode("utf-8-sig").split("\n"), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise EncodingError(f"Invalid JSON at corpus line {line_no}") from exc
        if not isinstance(row, dict):
            raise EncodingError(f"Expected a corpus object at line {line_no}")
        pid, text = row.get("passage_id"), row.get("text")
        if not isinstance(pid, str) or not pid.strip() or pid in seen:
            raise EncodingError(f"Invalid or duplicate passage_id at line {line_no}: {pid!r}")
        if not isinstance(text, str) or not text.strip():
            raise EncodingError(f"Missing passage text at line {line_no}")
        seen.add(pid)
        ids.append(pid)
        texts.append(text)
    if not ids:
        raise EncodingError(f"Empty corpus: {path}")
    return ids, texts, hashlib.sha256(raw).hexdigest()


def normalize_batch(values: Any, expected_rows: int) -> np.ndarray:
    """Convert native model output to FP32, then L2-normalize each row."""
    if hasattr(values, "detach"):
        values = values.detach().float().cpu().numpy()
    x = np.asarray(values, dtype=STORAGE_DTYPE)
    if x.shape != (expected_rows, DIM):
        raise EncodingError(f"Unexpected model output shape: {x.shape}; expected {(expected_rows, DIM)}")
    if not np.isfinite(x).all():
        raise EncodingError("Encoder produced NaN or Inf")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 0):
        raise EncodingError("Encoder produced a zero or invalid norm")
    x = np.ascontiguousarray(x / norms, dtype=STORAGE_DTYPE)
    validate_rows(x)
    return x


def validate_rows(x: np.ndarray) -> float:
    if not np.isfinite(x).all():
        raise EncodingError("Nonfinite passage embedding")
    errors = np.abs(np.linalg.norm(x, axis=1) - 1.0)
    max_error = float(errors.max()) if len(errors) else 0.0
    if max_error > NORM_ATOL:
        raise EncodingError(f"Passage embedding is not L2-normalized (max error {max_error:.6g})")
    return max_error


def open_vectors(path: Path, rows: int, mode: str) -> np.memmap:
    arr = np.load(path, mmap_mode=mode, allow_pickle=False)
    if not isinstance(arr, np.memmap) or arr.shape != (rows, DIM) or arr.dtype != STORAGE_DTYPE:
        raise EncodingError(f"Invalid vector matrix shape or dtype: {path.name}")
    if not arr.flags.c_contiguous:
        raise EncodingError(f"Expected a C-contiguous vector matrix: {path.name}")
    return arr


def check_prefix(path: Path, rows: int, completed: int) -> tuple[Any, float]:
    """Verify committed rows and reconstruct their rolling SHA-256 digest."""
    h = hashlib.sha256()
    max_error = 0.0
    arr = open_vectors(path, rows, "r")
    try:
        for start in range(0, completed, CHECK_ROWS):
            block = np.ascontiguousarray(arr[start:min(start + CHECK_ROWS, completed)])
            max_error = max(max_error, validate_rows(block))
            h.update(block.tobytes(order="C"))
    finally:
        del arr
    return h, max_error


class NativeEncoder:
    """Load the pinned encoder lazily, once, and reuse it across datasets."""

    def __init__(self, args: argparse.Namespace):
        import torch
        import transformers
        from importlib.metadata import PackageNotFoundError, version

        self.torch = torch
        self.args = args
        self.model = None
        self.device = torch.device(args.device)
        if self.device.type != "cuda":
            raise EncodingError("NV-Embed-v2 passage encoding requires a CUDA device in this implementation")
        if not torch.cuda.is_available():
            raise EncodingError("CUDA is unavailable")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        if self.device.index >= torch.cuda.device_count():
            raise EncodingError(f"CUDA device is unavailable: {self.device}")
        torch.cuda.set_device(self.device)
        dtype_name = args.dtype
        if dtype_name == "auto":
            dtype_name = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
        if dtype_name == "bfloat16" and not torch.cuda.is_bf16_supported():
            raise EncodingError("The selected GPU does not support BF16")
        self.dtype = getattr(torch, dtype_name)
        try:
            st_version = version("sentence-transformers")
        except PackageNotFoundError:
            st_version = None
        self.config = {
            "schema_version": SCHEMA_VERSION,
            "model_id": MODEL_ID,
            "model_revision": args.revision.lower(),
            "remote_code_revision": args.revision.lower(),
            "encoding_interface": "model.encode",
            "pooling": "native_model",
            "passage_instruction": "",
            "input_field": "text",
            "embedding_dimension": DIM,
            "normalization": "l2_fp32",
            "normalization_atol": NORM_ATOL,
            "model_frozen": True,
            "dimensionality_reduction": False,
            "batch_size": args.batch_size,
            "max_length": args.max_length,
            "inference_dtype": dtype_name,
            "storage_dtype": "float32_little_endian",
            "device_type": "cuda",
            "gpu_model": torch.cuda.get_device_name(self.device),
            "torch_version": str(torch.__version__),
            "transformers_version": str(transformers.__version__),
            "sentence_transformers_version": st_version,
            "numpy_version": np.__version__,
            "cuda_version": torch.version.cuda,
        }

    def __call__(self, texts: list[str]) -> Any:
        if self.model is None:
            from transformers import AutoModel

            LOG.info("Loading %s at revision %s", MODEL_ID, self.args.revision)
            # Pin both weights and executable model code. Use only the named
            # CUDA device; no automatic sharding across other GPUs.
            model = AutoModel.from_pretrained(
                MODEL_ID,
                revision=self.args.revision.lower(),
                code_revision=self.args.revision.lower(),
                trust_remote_code=True,
                torch_dtype=self.dtype,
                cache_dir=str(self.args.model_cache_dir) if self.args.model_cache_dir else None,
                local_files_only=self.args.local_files_only,
            )
            self.model = model.to(self.device).eval()
            self.model.requires_grad_(False)
        with self.torch.cuda.device(self.device), self.torch.inference_mode():
            return self.model.encode(
                texts,
                instruction="",
                max_length=self.args.max_length,
                batch_size=len(texts),
            )


def initialize_vectors(path: Path, rows: int) -> None:
    arr = np.lib.format.open_memmap(path, mode="w+", dtype=STORAGE_DTYPE, shape=(rows, DIM))
    arr.flush()
    del arr
    sync_file(path)
    sync_dir(path.parent)


def encode_dataset(
    dataset: str,
    args: argparse.Namespace,
    config: dict,
    encode: Callable[[list[str]], Any],
) -> None:
    ids, texts, corpus_hash = read_corpus(args.data_dir / dataset / "corpus.jsonl")
    rows = len(ids)
    if rows != DATASETS[dataset]:
        msg = f"{dataset}: corpus count {rows} differs from paper Table 7 ({DATASETS[dataset]})"
        if not args.allow_count_mismatch:
            raise EncodingError(msg)
        LOG.warning(msg)

    out = args.output_dir / dataset / "passage_embeddings"
    out.mkdir(parents=True, exist_ok=True)
    final = out / VECTOR_FILE
    partial = out / PARTIAL_FILE
    ids_path = out / IDS_FILE
    config_path = out / CONFIG_FILE
    manifest_path = out / MANIFEST_FILE
    paths = (final, partial, ids_path, config_path, manifest_path)
    identity = {
        "schema_version": SCHEMA_VERSION,
        "dataset": dataset,
        "corpus_sha256": corpus_hash,
        "paper_expected_passages": DATASETS[dataset],
        "num_passages": rows,
        "paper_count_matches": rows == DATASETS[dataset],
        "embedding_shape": [rows, DIM],
        "encoding_config": config,
        "input": "corpus.jsonl only",
    }

    # Prevent concurrent writers to the same dataset. The OS releases the
    # lock when a process exits, so interrupted runs can resume normally.
    with FileLock(str(out / ".encoding.lock"), timeout=0):
        if args.overwrite:
            for path in paths:
                path.unlink(missing_ok=True)
            sync_dir(out)
        if manifest_path.exists():
            state = read_json(manifest_path)
            if not isinstance(state, dict) or any(state.get(k) != v for k, v in identity.items()):
                raise EncodingError(f"{dataset}: existing encoding differs from current corpus/config; explicit --overwrite required")
        else:
            if any(path.exists() for path in paths[:-1]):
                raise EncodingError(f"{dataset}: orphaned encoding artifacts; explicit --overwrite required")
            state = {
                **identity,
                "status": "in_progress",
                "completed_rows": 0,
                "committed_vector_sha256": hashlib.sha256().hexdigest(),
            }
            # Publish the zero-row checkpoint first, so interruption during
            # initialization is recoverable without deleting valid results.
            atomic_json(manifest_path, state)

        completed = state.get("completed_rows")
        status = state.get("status")
        if type(completed) is not int or not 0 <= completed <= rows or status not in {"in_progress", "complete"}:
            raise EncodingError(f"{dataset}: invalid checkpoint state")
        if status == "complete" and completed != rows:
            raise EncodingError(f"{dataset}: incomplete matrix marked complete")

        if completed == 0 and status == "in_progress":
            if final.exists():
                raise EncodingError(f"{dataset}: unexpected final matrix at zero-row checkpoint")
            atomic_json(ids_path, ids)
            atomic_json(config_path, config)
            initialize_vectors(partial, rows)
        else:
            if read_json(ids_path) != ids or read_json(config_path) != config:
                raise EncodingError(f"{dataset}: ID mapping or encoding config changed")

        if final.exists() and partial.exists():
            raise EncodingError(f"{dataset}: both final and partial matrices exist")
        if final.exists() and completed != rows:
            raise EncodingError(f"{dataset}: final matrix exists before all rows are committed")
        if status == "complete" and not final.exists():
            raise EncodingError(f"{dataset}: completed matrix is missing")
        current = final if final.exists() else partial
        if not current.exists():
            raise EncodingError(f"{dataset}: checkpoint matrix is missing")
        digest, max_error = check_prefix(current, rows, completed)
        if digest.hexdigest() != state.get("committed_vector_sha256"):
            raise EncodingError(f"{dataset}: committed vector checksum mismatch; explicit --overwrite required")

        if status == "complete":
            expected_hashes = state.get("output_sha256", {})
            for path in (final, ids_path, config_path):
                if expected_hashes.get(path.name) != sha256_file(path):
                    raise EncodingError(f"{dataset}: completed artifact checksum mismatch: {path.name}")
            LOG.info("%s: existing verified embeddings reused (%d rows)", dataset, rows)
            return

        if completed < rows:
            LOG.info("%s: encoding from row %d/%d", dataset, completed, rows)
            arr = open_vectors(partial, rows, "r+")
            try:
                for start in range(completed, rows, args.batch_size):
                    stop = min(start + args.batch_size, rows)
                    x = normalize_batch(encode(texts[start:stop]), stop - start)
                    arr[start:stop] = x
                    arr.flush()
                    sync_file(partial)
                    digest.update(x.tobytes(order="C"))
                    # Only commit progress after the vector bytes are durable.
                    # Any uncommitted rows are overwritten on the next run.
                    state["completed_rows"] = stop
                    state["committed_vector_sha256"] = digest.hexdigest()
                    atomic_json(manifest_path, state)
                    if stop == rows or start // args.batch_size % 50 == 0:
                        LOG.info("%s: %d/%d passages committed", dataset, stop, rows)
            finally:
                del arr

        # Verify all stored rows before publishing the final file. Also handles
        # interruption after the last batch or after renaming the matrix.
        current = final if final.exists() else partial
        verified_digest, max_error = check_prefix(current, rows, rows)
        if verified_digest.hexdigest() != state["committed_vector_sha256"]:
            raise EncodingError(f"{dataset}: final vector checksum mismatch")
        if sha256_file(args.data_dir / dataset / "corpus.jsonl") != corpus_hash:
            raise EncodingError(f"{dataset}: input corpus changed during encoding")
        if current == partial:
            os.replace(partial, final)
            sync_dir(out)
        state["status"] = "complete"
        state["validation"] = {
            "unique_passage_ids": True,
            "row_count_matches_corpus": True,
            "embedding_dimension": DIM,
            "finite_vectors": True,
            "l2_normalized": True,
            "max_absolute_norm_error": max_error,
            "benchmark_queries_read": False,
        }
        state["output_sha256"] = {p.name: sha256_file(p) for p in (final, ids_path, config_path)}
        atomic_json(manifest_path, state)
        LOG.info("%s: complete, shape=(%d, %d)", dataset, rows, DIM)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=[*DATASETS, "all"], default="all")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "datasets")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "artifacts")
    parser.add_argument("--revision", default=DEFAULT_REVISION, help="Full model commit SHA")
    parser.add_argument("--model-cache-dir", type=Path, help="Optional Hugging Face model cache")
    parser.add_argument("--local-files-only", action="store_true", help="Use cached model files only")
    parser.add_argument("--device", default="cuda", help="Single visible CUDA device, e.g. cuda:0")
    parser.add_argument("--dtype", choices=["auto", "bfloat16", "float16", "float32"], default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=32768, help="Model token limit; engineering setting")
    parser.add_argument("--overwrite", action="store_true", help="Explicitly discard existing encoding artifacts")
    parser.add_argument("--allow-count-mismatch", action="store_true", help="Permit non-paper corpus sizes without altering data")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-fA-F]{40}", args.revision):
        parser.error("--revision must be a full 40-character commit SHA")
    if args.batch_size <= 0 or not 1 <= args.max_length <= 32768:
        parser.error("--batch-size must be positive and --max-length must be in [1, 32768]")
    return args


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    try:
        encoder = NativeEncoder(args)
        datasets = list(DATASETS) if args.dataset == "all" else [args.dataset]
        for dataset in datasets:
            encode_dataset(dataset, args, encoder.config, encoder)
    except KeyboardInterrupt:
        LOG.warning("Interrupted; committed batches remain available for resume")
        return 130
    except Timeout:
        LOG.error("Another process is writing the selected dataset's embeddings")
        return 1
    except Exception:
        LOG.exception("Passage encoding failed; committed batches are preserved unless explicitly overwritten")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
