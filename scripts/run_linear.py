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
