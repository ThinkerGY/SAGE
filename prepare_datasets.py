#!/usr/bin/env python3
"""Prepare the SAGE benchmark corpora and held-out evaluation questions.

SAGE, Section 5.1 and Appendices B.1--B.3 and D.1.
The public HippoRAG 2 release supplies pre-sampled QA sets and passage pools.
Its file layout is used as the default input, not as proof that the original
SAGE experiment used byte-identical files. The manifest records input hashes.

Output (per dataset): corpus.jsonl, questions.jsonl, dataset_manifest.json.
Corpus text and title are stored separately without rewriting. Offline stages
must read only corpus.jsonl, never questions.jsonl or the raw QA file.
Pre-chunked NarrativeQA passages are used directly; no re-chunking is performed.

Requires Python 3.10+; standard library only. See --help for configuration.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "1.0"
DATASET_REPO = "osunlp/HippoRAG_2"
# A fixed public revision containing all six pairs of files; not an assertion
# about the original experiment's revision.
DEFAULT_REVISION = "488c53fb27dd28f70412e18004bd49f791600574"
ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent if ROOT.name == "scripts" else ROOT
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class DatasetSpec:
    stem: str
    passages: int
    questions: int
    retrieval_eval: bool = True


# Paper Appendix B.2, Table 7. These counts are validation targets, not
# sampling instructions. Never trim or pad a dataset to match the targets.
DATASETS = {
    "nq": DatasetSpec("nq_rear", 9633, 1000),
    "popqa": DatasetSpec("popqa", 8676, 1000),
    "musique": DatasetSpec("musique", 11656, 1000),
    "2wiki": DatasetSpec("2wikimultihopqa", 6119, 1000),
    "hotpotqa": DatasetSpec("hotpotqa", 9811, 1000),
    "narrativeqa": DatasetSpec("narrativeqa_dev_10_doc", 4111, 293, False),
}


class DataError(ValueError):
    """An input violates the expected data or evaluation protocol."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_records(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8-sig") as handle:
        if path.suffix == ".jsonl":
            records = [json.loads(line) for line in handle if line.strip()]
        else:
            records = json.load(handle)
    if not isinstance(records, list) or not records:
        raise DataError(f"Expected a nonempty JSON array or JSONL file: {path.name}")
    if any(not isinstance(record, dict) for record in records):
        raise DataError(f"Expected object records: {path.name}")
    return records


def download_file(filename: str, revision: str, cache_dir: Path) -> Path:
    destination = cache_dir / revision / filename
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        try:
            read_records(destination)
            return destination
        except (DataError, OSError, ValueError):
            LOGGER.warning("Invalid cached file; downloading again: %s", filename)
    url = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/{revision}/{filename}"
    # A temporary file is never treated as a completed download.
    fd, tmp_name = tempfile.mkstemp(prefix=f".{filename}.", dir=destination.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as output:
            request = urllib.request.Request(url, headers={"User-Agent": "SAGE-data-preparation/1.0"})
            with urllib.request.urlopen(request, timeout=120) as response:
                shutil.copyfileobj(response, output)
        # Validate content before publishing the cache entry.
        with tmp.open(encoding="utf-8-sig") as handle:
            data = json.load(handle)
        if not isinstance(data, list) or not data or not all(isinstance(r, dict) for r in data):
            raise DataError(f"Download did not contain JSON object records: {filename}")
        os.replace(tmp, destination)
    finally:
        tmp.unlink(missing_ok=True)
    return destination


def local_file(raw_dir: Path, dataset: str, stem: str) -> Path:
    # Support the upstream flat layout and dataset-specific subdirectories.
    choices = [raw_dir / f"{stem}{ext}" for ext in (".json", ".jsonl")]
    choices += [raw_dir / dataset / f"{stem}{ext}" for ext in (".json", ".jsonl")]
    found = [path for path in choices if path.is_file()]
    if len(found) != 1:
        raise DataError(f"Expected exactly one local input for {stem}; found {len(found)}")
    return found[0]


def nonempty_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DataError(f"Missing or empty {field}")
    return value


def identifier(value: Any, field: str) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int)) or not str(value).strip():
        raise DataError(f"Missing or invalid {field}")
    return str(value)


def first_present(record: dict[str, Any], *fields: str) -> Any:
    for field in fields:
        if field in record and record[field] is not None:
            return record[field]
    return None


def normalize_corpus(
    records: list[dict[str, Any]], dataset: str, *, narrative_title_as_source: bool = False
) -> tuple[list[dict], str]:
    """Preserve upstream IDs and content, including corpus order."""
    passages: list[dict] = []
    seen: set[str] = set()
    for row in records:
        pid = identifier(first_present(row, "passage_id", "idx", "id", "_id"), "passage ID")
        if pid in seen:
            raise DataError(f"Duplicate passage ID: {pid}")
        seen.add(pid)
        title = row.get("title", "")
        if not isinstance(title, str):
            raise DataError(f"Invalid title for passage {pid}")
        text = nonempty_string(row.get("text"), f"text for passage {pid}")
        parent = first_present(row, "source_id", "source_document_id", "document_id", "doc_id", "parent_id")
        source_id = identifier(parent, "source document ID") if parent is not None else None
        passages.append({"passage_id": pid, "source_id": source_id, "title": title, "text": text})

    # Do not invent parent-document IDs from titles by default. The optional
    # NarrativeQA mode requires the caller to have verified that the ten
    # distinct corpus titles actually identify the ten source documents.
    source_policy = "explicit_parent_ids_only"
    if dataset == "narrativeqa":
        if narrative_title_as_source:
            titles = {p["title"] for p in passages}
            if len(titles) != 10 or not all(t.strip() for t in titles):
                raise DataError("NarrativeQA title grouping requires ten distinct nonempty titles")
            if any(p["source_id"] is not None and p["source_id"] != p["title"] for p in passages):
                raise DataError("Title grouping conflicts with explicit parent IDs")
            for p in passages:
                p["source_id"] = p["title"]
            source_policy = "user_verified_narrativeqa_title_as_parent"
        if any(p["source_id"] is None for p in passages):
            LOGGER.warning("NarrativeQA parent IDs unavailable for some passages; same-source filtering requires verified parent IDs.")
    return passages, source_policy


def whitespace_key(text: str) -> str:
    # Matching only; do not modify the stored text or use fuzzy similarity.
    return " ".join(text.split())


class PassageLookup:
    def __init__(self, passages: list[dict]):
        self.ids = {p["passage_id"] for p in passages}
        self.exact: dict[tuple[str, str], list[str]] = defaultdict(list)
        self.normalized: dict[tuple[str, str], list[str]] = defaultdict(list)
        for p in passages:
            self.exact[(p["title"], p["text"])].append(p["passage_id"])
            key = (whitespace_key(p["title"]), whitespace_key(p["text"]))
            self.normalized[key].append(p["passage_id"])
        self.exact_matches = 0
        self.whitespace_matches = 0

    def match(self, title: str, text: str) -> str:
        title = nonempty_string(title, "gold passage title")
        text = nonempty_string(text, "gold passage text")
        candidates = self.exact.get((title, text), [])
        if len(candidates) == 1:
            self.exact_matches += 1
            return candidates[0]
        if len(candidates) > 1:
            raise DataError(f"Ambiguous exact gold passage for title {title!r}")
        candidates = self.normalized.get((whitespace_key(title), whitespace_key(text)), [])
        if len(candidates) == 1:
            self.whitespace_matches += 1
            return candidates[0]
        reason = "Ambiguous" if candidates else "Unmapped"
        raise DataError(f"{reason} gold passage for title {title!r}")


def as_answers(value: Any, field: str) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise DataError(f"Invalid answer field: {field}")
    return [item for item in value if item.strip()]


def gold_answers(row: dict) -> list[str]:
    """Read upstream answers and aliases, without deriving new answers."""
    primary = first_present(row, "answers", "answer", "gold_ans", "reference")
    if primary is not None:
        answers = as_answers(primary, "primary answer")
    elif "obj" in row:
        answers = as_answers(row["obj"], "obj")
        if row.get("o_wiki_title") is not None:
            answers += as_answers(row["o_wiki_title"], "o_wiki_title")
    else:
        raise DataError("No annotated answer field")
    for key in ("answer_aliases", "possible_answers", "o_aliases"):
        if row.get(key) is not None:
            answers += as_answers(row[key], key)
    if not answers:
        raise DataError("No nonempty annotated answers")
    return list(dict.fromkeys(answers))


def supporting_flag(value: Any) -> bool:
    if type(value) is bool:
        return value
    if type(value) is int and value in (0, 1):
        return bool(value)
    raise DataError("Invalid is_supporting annotation")


def gold_passages(row: dict, dataset: str, lookup: PassageLookup) -> list[str]:
    """Map provided annotations to full passage IDs, not titles alone.

    Source format conventions follow the public HippoRAG evaluation loader:
    HotpotQA concatenates context sentences with an empty separator; 2Wiki
    uses a space. REAR uses contexts with explicit is_supporting annotations.
    MuSiQue-style paragraphs use text/paragraph_text and is_supporting.
    An unflagged paragraph list is interpreted as a list of gold paragraphs
    (the upstream convention), not as a pool of arbitrary distractors.
    """
    if row.get("gold_passage_ids") is not None:
        ids = row["gold_passage_ids"]
        if not isinstance(ids, list):
            raise DataError("gold_passage_ids must be a list")
        result = [identifier(pid, "gold passage ID") for pid in ids]
        if set(result) - lookup.ids:
            raise DataError("Gold passage IDs do not exist in the corpus")
    elif "supporting_facts" in row:
        facts = row["supporting_facts"]
        contexts = row.get("context")
        if not isinstance(facts, list) or not isinstance(contexts, list):
            raise DataError("Invalid supporting_facts or context")
        grouped: dict[str, list[list[str]]] = defaultdict(list)
        for item in contexts:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise DataError("Invalid context pair")
            title, sentences = item
            if not isinstance(title, str) or not isinstance(sentences, list) or not all(isinstance(s, str) for s in sentences):
                raise DataError("Invalid context title or sentence list")
            grouped[title].append(sentences)
        result = []
        separator = "" if dataset == "hotpotqa" else " "
        for fact in facts:
            if not isinstance(fact, (list, tuple)) or len(fact) != 2:
                raise DataError("Invalid supporting fact pair")
            title, sentence_index = fact
            docs = grouped.get(title, [])
            if len(docs) != 1:
                raise DataError(f"Missing or ambiguous supporting context: {title!r}")
            if type(sentence_index) is not int or not 0 <= sentence_index < len(docs[0]):
                raise DataError(f"Invalid supporting sentence index for {title!r}")
            result.append(lookup.match(title, separator.join(docs[0])))
    elif "contexts" in row or "paragraphs" in row:
        field = "contexts" if "contexts" in row else "paragraphs"
        contexts = row[field]
        if not isinstance(contexts, list) or not all(isinstance(c, dict) for c in contexts):
            raise DataError(f"Invalid {field} list")
        # In the upstream paragraphs format, a wholly unflagged list is
        # treated as gold. Mixed flagged/unflagged records are ambiguous.
        flags = ["is_supporting" in c for c in contexts]
        if (field == "contexts" and not all(flags)) or (any(flags) and not all(flags)):
            raise DataError(f"Missing or inconsistent is_supporting flags in {field}")
        result = []
        for context in contexts:
            if all(flags) and not supporting_flag(context["is_supporting"]):
                continue
            text = first_present(context, "text", "paragraph_text")
            result.append(lookup.match(context.get("title"), text))
    else:
        raise DataError("No supporting-passage annotation")
    result = list(dict.fromkeys(result))
    if not result:
        raise DataError("No mapped supporting passage")
    return result


def normalize_questions(records: list[dict], dataset: str, lookup: PassageLookup) -> list[dict]:
    questions: list[dict] = []
    seen: set[str] = set()
    for i, row in enumerate(records):
        qid = first_present(row, "question_id", "_id", "id", "idx")
        qid = identifier(qid, "question ID") if qid is not None else f"q{i:06d}"
        if qid in seen:
            raise DataError(f"Duplicate question ID: {qid}")
        seen.add(qid)
        try:
            question = {
                "question_id": qid,
                "question": nonempty_string(row.get("question"), "question"),
                "answers": gold_answers(row),
            }
            if DATASETS[dataset].retrieval_eval:
                question["gold_passage_ids"] = gold_passages(row, dataset, lookup)
            # NarrativeQA has no passage-level gold labels in the main study.
            questions.append(question)
        except DataError as exc:
            raise DataError(f"{dataset}, question {qid}: {exc}") from exc
    return questions


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def write_json(path: Path, data: dict) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def output_is_current(out: Path, manifest: dict) -> bool:
    try:
        previous = json.loads((out / "dataset_manifest.json").read_text(encoding="utf-8"))
        if any(previous.get(key) != val for key, val in manifest.items()):
            return False
        for name in ("corpus.jsonl", "questions.jsonl"):
            if previous["output_sha256"][name] != sha256(out / name):
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def prepare_dataset(dataset: str, args: argparse.Namespace) -> None:
    spec = DATASETS[dataset]
    if args.raw_dir is None:
        corpus_path = download_file(f"{spec.stem}_corpus.json", args.revision, args.cache_dir)
        qa_path = download_file(f"{spec.stem}.json", args.revision, args.cache_dir)
        provenance = {"type": "public_release", "repository": DATASET_REPO, "revision": args.revision}
    else:
        corpus_path = local_file(args.raw_dir, dataset, f"{spec.stem}_corpus")
        qa_path = local_file(args.raw_dir, dataset, spec.stem)
        provenance = {"type": "local_input", "version": args.local_version}

    # Only the corpus is used to construct corpus.jsonl. QA records are read
    # separately below, solely to prepare the held-out evaluation file.
    passages, source_policy = normalize_corpus(
        read_records(corpus_path), dataset,
        narrative_title_as_source=args.narrative_title_as_source,
    )
    lookup = PassageLookup(passages)
    questions = normalize_questions(read_records(qa_path), dataset, lookup)
    observed = {"passages": len(passages), "questions": len(questions)}
    expected = {"passages": spec.passages, "questions": spec.questions}
    if observed != expected:
        message = f"{dataset}: counts differ from Table 7: observed={observed}, expected={expected}"
        if not args.allow_count_mismatch:
            raise DataError(message)
        LOGGER.warning(message)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset": dataset,
        "source": provenance,
        "inputs": {
            "corpus": {"filename": corpus_path.name, "sha256": sha256(corpus_path)},
            "questions": {"filename": qa_path.name, "sha256": sha256(qa_path)},
        },
        "paper_expected_counts": expected,
        "observed_counts": observed,
        "paper_counts_match": observed == expected,
        "retrieval_evaluation": spec.retrieval_eval,
        "preprocessing": {
            "resampling": False,
            "rechunking": False,
            "paper_base_chunk_tokens_if_required": 100,
            "title_and_text_preserved": True,
            "source_id_policy": source_policy,
            "gold_matching": "explicit_id_or_unique_exact_title_and_text_then_whitespace_only",
            "unflagged_paragraph_list_policy": "upstream_gold_paragraph_list_convention",
            "offline_data": "corpus.jsonl only",
            "held_out_data": "questions.jsonl",
        },
        "validation": {
            "unique_passage_ids": True,
            "unique_question_ids": True,
            "missing_parent_ids": sum(p["source_id"] is None for p in passages),
            "questions_with_gold_passages": sum("gold_passage_ids" in q for q in questions),
            "exact_gold_matches": lookup.exact_matches,
            "whitespace_only_gold_matches": lookup.whitespace_matches,
        },
    }
    out = args.output_dir / dataset
    if output_is_current(out, manifest):
        LOGGER.info("%s: existing verified outputs reused", dataset)
        return
    names = ("corpus.jsonl", "questions.jsonl", "dataset_manifest.json")
    if any((out / name).exists() for name in names) and not args.overwrite:
        raise DataError(f"{dataset}: existing outputs differ or are incomplete; explicit --overwrite is required")
    out.mkdir(parents=True, exist_ok=True)
    # Stage all outputs before replacing files; publish the manifest last.
    # Interrupted publication is detected by hash validation on a later run.
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=out) as tmp:
        stage = Path(tmp)
        write_jsonl(stage / "corpus.jsonl", passages)
        write_jsonl(stage / "questions.jsonl", questions)
        manifest["output_sha256"] = {name: sha256(stage / name) for name in names[:2]}
        write_json(stage / "dataset_manifest.json", manifest)
        for name in names:
            os.replace(stage / name, out / name)
    LOGGER.info("%s: %d passages, %d questions", dataset, len(passages), len(questions))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=[*DATASETS, "all"], default="all")
    parser.add_argument("--raw-dir", type=Path, help="Use local original corpus/QA pairs instead of downloading.")
    parser.add_argument("--local-version", help="Optional provenance label for locally supplied files.")
    parser.add_argument("--revision", default=DEFAULT_REVISION, help="Public release commit SHA (40 hex characters).")
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "datasets" / "_raw")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "datasets")
    parser.add_argument("--narrative-title-as-source", action="store_true",
                        help="Use NarrativeQA titles as parent IDs only after verifying their source-document identity.")
    parser.add_argument("--overwrite", action="store_true", help="Replace differing or incomplete prepared outputs.")
    parser.add_argument("--allow-count-mismatch", action="store_true", help="Allow non-paper corpus sizes; never alters samples.")
    args = parser.parse_args()
    if args.raw_dir is None and not re.fullmatch(r"[0-9a-fA-F]{40}", args.revision):
        parser.error("--revision must be a full commit SHA")
    return args


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    selected = list(DATASETS) if args.dataset == "all" else [args.dataset]
    for dataset in selected:
        try:
            prepare_dataset(dataset, args)
        except (DataError, OSError, ValueError, KeyError, TypeError) as exc:
            LOGGER.error("%s: %s", dataset, exc)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
