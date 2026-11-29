from pathlib import Path
import hashlib
import json
import re


TRAIN_FOLDERS = (
    "1_initial-training-data/subtask1/SEMEVAL23_FRAMING_INITIAL_TRAIN-B/EN",
    "2_training-second-batch-oct-revised/EN",
)
DEV_FOLDER = "3_dev-set-nov-release/EN"


def normalize(text):
    return re.sub(r"\s+", " ", text).strip()


def read_labels(path):
    labels = [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]
    if len(labels) != 14 or len(set(labels)) != 14:
        raise ValueError("Expected exactly 14 unique machine-readable labels")
    return labels


def raw_document(folder, doc_id):
    if Path(doc_id).name != doc_id:
        raise ValueError("Document ID must be a filename")
    path = folder / "raw-documents" / doc_id
    if not path.exists():
        path = path.with_suffix(".txt")
    return path.read_bytes().decode("utf-8")


def make_record(folder, fields, source, labels=None):
    doc_id, start, end = fields[:3]
    start, end = int(start), int(end)
    raw = raw_document(folder, doc_id)
    if not 0 <= start < end <= len(raw):
        raise ValueError(f"Invalid character offsets: {doc_id}:{start}:{end}")
    text = normalize(raw[start:end])
    if not text:
        raise ValueError(f"Empty paragraph at {doc_id}:{start}:{end}")
    record = {
        "doc_id": doc_id,
        "begin_span": str(start),
        "end_span": str(end),
        "text": text,
        "title": normalize(raw.splitlines()[0].lstrip("\ufeff")) if raw else "",
        "context_before": normalize(raw[max(0, start - 3000):start]),
        "context_after": normalize(raw[end:end + 3000]),
        "article_group": hashlib.sha256(normalize(raw).encode()).hexdigest(),
        "source": source,
    }
    if labels is not None:
        record["frames"] = labels
    return record


def row_key(row):
    return (row["doc_id"], row["begin_span"], row["end_span"])
