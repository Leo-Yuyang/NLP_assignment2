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
        pred_path, gold_path = out / f"{name}_predictions.tsv", out / f"{name}_gold.tsv"
        write_tsv(pred_path, subset, frames)
        write_tsv(gold_path, subset, [r["frames"] for r in subset])
        check = subprocess.run([
            sys.executable, str(SCORER_PATH), "-g", str(gold_path), "-p", str(pred_path),
            "-f", str(ROOT / "config/labels.txt"), "-o",
        ], capture_output=True, text=True, check=True)
        cli_micro, cli_macro = map(float, check.stdout.strip().split("\t"))
        assert abs(cli_micro - scores["micro_f1"]) < 1e-12
        assert abs(cli_macro - scores["macro_f1"]) < 1e-12
        (out / f"{name}_official_scorer.log").write_text(check.stdout + check.stderr)
        results["splits"][name] = {
            **scores, "paragraphs": len(subset),
            "gold_empty_sets": sum(not r["frames"] for r in subset),
            "predicted_empty_sets": sum(not f for f in frames),
        }
        results["all_empty_sanity_baseline"][name] = evaluate(
            scorer, subset, [[] for _ in subset], labels
        )
        if name == "test":
            errors = [
                {"doc_id": r["doc_id"], "begin_span": r["begin_span"], "end_span": r["end_span"],
                 "text": r["text"], "gold": r["frames"], "predicted": f}
                for r, f in zip(subset, frames) if set(r["frames"]) != set(f)
            ]
            (out / "test_errors_private.json").write_text(json.dumps(errors, indent=2, ensure_ascii=False))

    (out / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2), flush=True)

    if args.refit_development:
        full = load_jsonl(ROOT / "data/processed/all_training.jsonl")
        dev = load_jsonl(ROOT / "data/processed/development_inputs.jsonl")
        full_v = vectorizer()
        full_x = full_v.fit_transform(r["text"] for r in full)
        full_y = mlb.transform([r["frames"] for r in full])
        full_model = model(config["C"]).fit(full_x, full_y)
        predictions = decode(full_model.predict_proba(full_v.transform(r["text"] for r in dev)),
                             config["threshold"], labels)
        path = out / "subtask_1_best_prediction.txt"
        write_tsv(path, dev, predictions)
        check = subprocess.run([sys.executable, str(SCORER_PATH), "-p", str(path),
                                "-f", str(ROOT / "config/labels.txt")],
                               capture_output=True, text=True, check=True)
        if "Prediction file format is correct" not in check.stdout:
            raise ValueError("Development file format was not confirmed")
        (out / "development_format_check.log").write_text(check.stdout + check.stderr)
        with zipfile.ZipFile(out / "development_submission_baseline.zip", "w", zipfile.ZIP_DEFLATED) as z:
            z.write(path, arcname=path.name)
        joblib.dump({"vectorizer": full_v, "model": full_model, "labels": labels,
                     "threshold": config["threshold"]}, out / "full_training_model.joblib")
        print("Prepared", len(dev), "development predictions; not uploaded or evaluated online.")


if __name__ == "__main__":
    main()
