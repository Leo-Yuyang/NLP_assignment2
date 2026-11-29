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


def load_training(root, labels):
    records, seen = [], set()
    for source in TRAIN_FOLDERS:
        folder = Path(root) / source
        path = folder / "subtask-1-annotations.txt"
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            fields = [field.strip() for field in line.split("\t")]
            frames = [field for field in fields[3:] if field]
            if set(frames) - set(labels):
                raise ValueError(f"Unknown labels in {path}: {frames}")
            if len(frames) != len(set(frames)):
                raise ValueError(f"Duplicate labels in {path}: {fields[:3]}")
            row = make_record(folder, fields, source, frames)
            if row_key(row) in seen:
                raise ValueError(f"Duplicate training paragraph: {row_key(row)}")
            seen.add(row_key(row))
            records.append(row)
    return records


def load_development_inputs(root):
    folder = Path(root) / DEV_FOLDER
    rows, seen = [], set()
    for line in (folder / "subtask-1-participant.txt").read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        fields = [field.strip() for field in line.split("\t")]
        if len(fields) != 3:
            raise ValueError("Development inputs must contain IDs and offsets only")
        row = make_record(folder, fields, DEV_FOLDER)
        if row_key(row) in seen:
            raise ValueError("Duplicate development paragraph")
        seen.add(row_key(row))
        rows.append(row)
    return rows


def save_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_tsv(path, rows, frame_lists):
    path = Path(path)
    if len(rows) != len(frame_lists):
        raise ValueError("Prediction count mismatch")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(
        "\t".join([r["doc_id"], r["begin_span"], r["end_span"]])
        + "\t" + "\t".join(frames) + "\n"
        for r, frames in zip(rows, frame_lists)
    ))
