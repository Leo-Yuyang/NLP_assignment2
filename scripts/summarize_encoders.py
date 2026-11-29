import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from framing_io import load_jsonl, read_labels, row_key
from run_linear import scorer_module


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--matrix", type=Path, default=ROOT / "artifacts/encoder_matrix")
    args = p.parse_args()
    summary = json.loads((args.matrix / "results_summary.json").read_text())
    scorer = scorer_module()
    labels = read_labels(ROOT / "config/labels.txt")
    gold = load_jsonl(ROOT / "data/processed/test.jsonl")
    keys = [row_key(r) for r in gold]
    predictions = {}
    for run in summary["runs"]:
        config = json.loads((args.matrix / run["run"] / "training_config.json").read_text())
        if config["smoke_test_only"] or config["selection_data"] != "validation only":
            raise ValueError(f"Invalid experimental protocol for {run['run']}")
        path = args.matrix / run["run"] / "test_predictions.tsv"
        pred = scorer._read_csv_input_file(path)
        if not scorer.correct_format(pred, gold, labels):
            raise ValueError(f"Prediction format failed for {path}")
        if [row_key(r) for r in pred] != keys:
            raise ValueError(f"Prediction ordering differs for {path}")
        macro, micro = scorer.evaluate(pred, gold, labels)
        assert abs(macro - run["test"]["macro_f1"]) < 1e-12
        assert abs(micro - run["test"]["micro_f1"]) < 1e-12
        predictions[run["run"]] = pred
    out = ROOT / "artifacts/comparison"
    out.mkdir(parents=True, exist_ok=True)
    baseline = json.loads((ROOT / "artifacts/linear_baseline/results.json").read_text())
    table = [{"system": "TF-IDF + Logistic Regression", "seeds": 1,
              "micro_f1_mean": baseline["splits"]["test"]["micro_f1"],
              "micro_f1_std": "", "macro_f1_mean": baseline["splits"]["test"]["macro_f1"],
              "macro_f1_std": ""}]
    for variant in summary["plan"]["variants"]:
        metrics = summary["by_variant"][variant]
        table.append({"system": "RoBERTa " + variant, "seeds": metrics["runs"],
                      **{key: val for key, val in metrics.items() if key != "runs"}})
    with (out / "results_table.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    representatives = {}
    for variant in ("paragraph", "context"):
        subset = [r for r in summary["runs"] if r["test"]["variant"] == variant]
        representatives[variant] = max(subset, key=lambda r: (r["validation"]["micro_f1"],
                                                              r["validation"]["macro_f1"]))["run"]
    examples, used_articles, counts = [], set(), Counter()
    for row, paragraph, context in zip(gold, predictions[representatives["paragraph"]],
                                       predictions[representatives["context"]]):
        truth, a, b = set(row["frames"]), set(paragraph["frames"]), set(context["frames"])
        category = None
        if b == truth and a != truth:
            category = "context_corrects_paragraph"
        elif a == truth and b != truth:
            category = "context_introduces_error"
        elif a != truth and b != truth:
            category = "both_incorrect"
        if category and counts[category] < 2 and row["doc_id"] not in used_articles:
            used_articles.add(row["doc_id"])
            counts[category] += 1
            examples.append({"category": category, "doc_id": row["doc_id"],
                             "begin_span": row["begin_span"], "end_span": row["end_span"],
                             "excerpt": " ".join(row["text"].split()[:20]),
                             "gold": sorted(truth), "paragraph": sorted(a), "context": sorted(b)})
    analysis = {"verified_runs": len(summary["runs"]), "local_scorer_matches_remote": True,
                "representatives_selected_by": "validation micro F1, then validation macro F1",
                "representatives": representatives,
                "test_article_count": len({r["doc_id"] for r in gold}),
                "test_paragraph_count": len(gold),
                "std_interpretation": "Sample standard deviation across training seeds, not a confidence interval over articles",
                "micro_context_minus_paragraph": summary["by_variant"]["context"]["micro_f1_mean"]
                    - summary["by_variant"]["paragraph"]["micro_f1_mean"],
                "macro_context_minus_paragraph": summary["by_variant"]["context"]["macro_f1_mean"]
                    - summary["by_variant"]["paragraph"]["macro_f1_mean"]}
    (out / "verification_and_analysis.json").write_text(json.dumps(analysis, indent=2))
    (out / "error_examples_private.json").write_text(json.dumps(examples, indent=2, ensure_ascii=False))
    print(json.dumps({"table": table, "analysis": analysis}, indent=2))


if __name__ == "__main__":
    main()
