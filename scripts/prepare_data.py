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
