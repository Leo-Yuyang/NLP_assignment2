import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from framing_io import load_jsonl, write_tsv
from encoder_utils import FramingDataset, Collator, infer_probabilities
from run_linear import scorer_module, decode, evaluate, SCORER_PATH


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--split", choices=["validation", "test", "development_inputs"], default="test")
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("Run encoder inference inside a Slurm GPU allocation")
    config = json.loads((args.run / "training_config.json").read_text())
    if config["smoke_test_only"]:
        raise ValueError("Smoke-test checkpoints cannot be reported as experimental results")
    selected = json.loads((args.run / "selected.json").read_text())
    rows = load_jsonl(ROOT / f"data/processed/{args.split}.jsonl")
    tok = AutoTokenizer.from_pretrained(args.run / "best", use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.run / "best", use_safetensors=True,
                                                               attn_implementation="eager").to("cuda:0")
    data = FramingDataset(rows, tok, config["labels"], config["variant"],
                          config["target_tokens"], config["context_tokens"], config["max_length"])
    loader = DataLoader(data, batch_size=16, collate_fn=Collator(tok), shuffle=False, num_workers=0)
    probabilities = infer_probabilities(model, loader, torch.device("cuda:0"), config["precision"])
    predictions = decode(probabilities, selected["threshold"], config["labels"])
    np.savez_compressed(args.run / f"{args.split}_probabilities.npz", probabilities=probabilities)
    pred_path = args.run / f"{args.split}_predictions.tsv"
    write_tsv(pred_path, rows, predictions)
    command = [sys.executable, str(SCORER_PATH), "-p", str(pred_path), "-f", str(ROOT / "config/labels.txt")]
    result = {"split": args.split, "variant": config["variant"], "seed": config["seed"],
              "epoch": selected["epoch"], "threshold": selected["threshold"],
              "paragraphs": len(rows), "predicted_empty_sets": sum(not f for f in predictions),
              "selection_data": "validation only"}
    if args.split != "development_inputs":
        gold_path = args.run / f"{args.split}_gold.tsv"
        write_tsv(gold_path, rows, [r["frames"] for r in rows])
        command.extend(["-g", str(gold_path), "-o"])
        scores = evaluate(scorer_module(), rows, predictions, config["labels"])
        result.update(scores)
    check = subprocess.run(command, capture_output=True, text=True, check=True)
    if args.split != "development_inputs":
        micro, macro = map(float, check.stdout.strip().split("\t"))
        assert abs(micro - result["micro_f1"]) < 1e-12
        assert abs(macro - result["macro_f1"]) < 1e-12
    (args.run / f"{args.split}_official_scorer.log").write_text(check.stdout + check.stderr)
    (args.run / f"{args.split}_results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
