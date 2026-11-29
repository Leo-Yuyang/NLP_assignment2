import argparse
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import zipfile

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from framing_io import load_jsonl, read_labels, write_tsv

SCORER_PATH = ROOT / "vendor/starting-kit-v2/starter-kit-v2/subtask1/scorer-subtask-1.py"


def scorer_module():
    spec = importlib.util.spec_from_file_location("official_st1_scorer", SCORER_PATH)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    return scorer


def decode(probs, threshold, labels):
    return [[labels[j] for j in range(len(labels)) if p[j] >= threshold] for p in probs]


def evaluate(scorer, rows, frame_lists, labels):
    pred = [dict(r, frames=frames) for r, frames in zip(rows, frame_lists)]
    if not scorer.correct_format(pred, rows, labels):
        raise ValueError("Official scorer rejected predictions")
    macro, micro = scorer.evaluate(pred, rows, labels)
    return {"micro_f1": float(micro), "macro_f1": float(macro)}


def model(c):
    return OneVsRestClassifier(
        LogisticRegression(C=c, solver="liblinear", max_iter=2000, random_state=42), n_jobs=1
    )


def vectorizer():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refit-development", action="store_true",
                        help="Also refit on designated training data and create unsubmitted dev predictions")
    args = parser.parse_args()
    out = ROOT / "artifacts/linear_baseline"
    out.mkdir(parents=True, exist_ok=True)
    labels = read_labels(ROOT / "config/labels.txt")
    rows = {name: load_jsonl(ROOT / f"data/processed/{name}.jsonl")
            for name in ("train", "validation", "test")}
    scorer = scorer_module()
    mlb = MultiLabelBinarizer(classes=labels)
    y_train = mlb.fit_transform([r["frames"] for r in rows["train"]])
    v = vectorizer()
    x_train = v.fit_transform(r["text"] for r in rows["train"])
    x_val = v.transform(r["text"] for r in rows["validation"])
    trials, best = [], None
    for c in (0.25, 1.0, 4.0):
        fitted = model(c).fit(x_train, y_train)
        probs = fitted.predict_proba(x_val)
        for threshold in np.linspace(0.10, 0.90, 17):
            threshold = round(float(threshold), 2)
            frames = decode(probs, threshold, labels)
            scores = evaluate(scorer, rows["validation"], frames, labels)
            item = {"C": c, "threshold": threshold, **scores}
            trials.append(item)

            key = (scores["micro_f1"], scores["macro_f1"], -abs(threshold - 0.5), -abs(math.log(c)))
            if best is None or key > best["key"]:
                best = {"key": key, "config": item, "model": fitted}
        print("Finished validation sweep for C =", c, flush=True)
    config = best["config"]
    fitted = best["model"]
    (out / "validation_search.json").write_text(json.dumps(trials, indent=2))
    joblib.dump({"vectorizer": v, "model": fitted, "labels": labels,
                 "threshold": config["threshold"]}, out / "heldout_model.joblib")
    results = {
        "system": "word TF-IDF (1,2) + One-vs-Rest Logistic Regression",
        "selection_data": "validation only; no test or official development labels used",
        "selected": config,
        "scoring": "Unmodified official ST1 v2 scorer; 14 framing labels plus derived None class",
        "splits": {},
        "all_empty_sanity_baseline": {},
    }
    for name in ("validation", "test"):
        subset = rows[name]
        probs = fitted.predict_proba(v.transform(r["text"] for r in subset))
        frames = decode(probs, config["threshold"], labels)
        scores = evaluate(scorer, subset, frames, labels)
