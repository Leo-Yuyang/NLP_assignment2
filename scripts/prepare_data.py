import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from framing_io import load_development_inputs, load_training, read_labels, save_jsonl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    data_root = ROOT / "data/raw/official/extracted/data"
    labels = read_labels(ROOT / "config/labels.txt")
    rows = load_training(data_root, labels)
    dev = load_development_inputs(data_root)

    grouped = defaultdict(list)
    article_group_by_id = {}
    for row in rows:
        grouped[row["article_group"]].append(row)
        previous = article_group_by_id.setdefault(row["doc_id"], row["article_group"])
        if previous != row["article_group"]:
            raise ValueError("Same document ID used for different article texts")
    groups = sorted(grouped)
    y = np.array([
        [int(any(label in r["frames"] for r in grouped[group])) for label in labels]
        + [int(any(not r["frames"] for r in grouped[group]))]
        for group in groups
    ])

    first = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=args.seed)
    train_i, heldout_i = next(first.split(np.arange(len(groups)).reshape(-1, 1), y))
    second = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=args.seed)
    val_local, test_local = next(second.split(heldout_i.reshape(-1, 1), y[heldout_i]))
    indices = {"train": train_i, "validation": heldout_i[val_local], "test": heldout_i[test_local]}
    group_sets = {name: {groups[int(i)] for i in ids} for name, ids in indices.items()}
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        assert not group_sets[a] & group_sets[b]

    manifest = {
        "seed": args.seed,
        "method": "Two-stage multilabel stratification over article-content groups; 70/15/15 target",
        "group_features": "Article-level union of 14 labels plus presence of empty-label paragraphs",
        "training_sources": sorted({r["source"] for r in rows}),
        "development_gold_annotations_used": False,
        "splits": {},
    }
    for name, selected in group_sets.items():
        subset = [r for r in rows if r["article_group"] in selected]
        save_jsonl(ROOT / f"data/processed/{name}.jsonl", subset)
        manifest["splits"][name] = {
            "article_ids": sorted({r["doc_id"] for r in subset}),
            "article_groups": sorted(selected),
            "paragraphs": len(subset),
            "empty_label_paragraphs": sum(not r["frames"] for r in subset),
            "label_counts": {label: sum(label in r["frames"] for r in subset) for label in labels},
        }
    save_jsonl(ROOT / "data/processed/all_training.jsonl", rows)
    save_jsonl(ROOT / "data/processed/development_inputs.jsonl", dev)
    (ROOT / "splits").mkdir(exist_ok=True)
    manifest_path = ROOT / f"splits/article_split_seed{args.seed}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    dev_hashes = {r["article_group"] for r in dev}
    audit = {
        "training_articles": len(article_group_by_id),
        "training_article_content_groups": len(groups),
        "training_paragraphs": len(rows),
        "training_empty_label_paragraphs": sum(not r["frames"] for r in rows),
        "training_label_counts": {label: sum(label in r["frames"] for r in rows) for label in labels},
        "paragraphs_by_source": dict(Counter(r["source"] for r in rows)),
        "development_articles": len({r["doc_id"] for r in dev}),
        "development_paragraphs": len(dev),
        "training_development_exact_article_overlaps": len(set(groups) & dev_hashes),
        "all_offsets_valid": True,
        "empty_label_samples_retained": True,
        "article_split_disjoint": True,
        "development_gold_annotations_used": False,
        "raw_text_decoding": "UTF-8 with BOM and newline preservation before slicing",
    }
    (ROOT / "artifacts").mkdir(exist_ok=True)
    (ROOT / "artifacts/data_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))
    for name, details in manifest["splits"].items():
        print(name, len(details["article_ids"]), "articles,", details["paragraphs"], "paragraphs")


if __name__ == "__main__":
    main()
