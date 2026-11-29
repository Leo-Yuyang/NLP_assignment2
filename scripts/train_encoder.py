import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers import get_linear_schedule_with_warmup
import transformers

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from framing_io import load_jsonl, read_labels
from encoder_utils import FramingDataset, Collator, infer_probabilities
from run_linear import scorer_module, decode, evaluate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["paragraph", "context"], required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", default="FacebookAI/roberta-base")
    p.add_argument("--revision", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--accumulation", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--target-tokens", type=int, default=384)
    p.add_argument("--context-tokens", type=int, default=124)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run training inside a Slurm GPU allocation, not on the login node")
    if not torch.cuda.is_available():
        raise RuntimeError("No allocated GPU visible through PyTorch CUDA/ROCm interfaces")
    if args.accumulation < 1:
        raise ValueError("Gradient accumulation must be positive")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(min(4, int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))))
    args.output.mkdir(parents=True, exist_ok=False)
    start_time = time.time()
    device = torch.device("cuda:0")
    labels = read_labels(ROOT / "config/labels.txt")
    train_rows = load_jsonl(ROOT / "data/processed/train.jsonl")
    val_rows = load_jsonl(ROOT / "data/processed/validation.jsonl")
    if args.smoke:
        train_rows, val_rows = train_rows[:16], val_rows[:16]
        args.epochs = 1
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision, use_fast=True,
                                       cache_dir=ROOT / ".cache/huggingface", local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, revision=args.revision, num_labels=len(labels),
        problem_type="multi_label_classification", use_safetensors=True,
        id2label={i: label for i, label in enumerate(labels)},
        label2id={label: i for i, label in enumerate(labels)},
        cache_dir=ROOT / ".cache/huggingface", attn_implementation="eager", local_files_only=True,
    ).to(device)
    kwargs = dict(tokenizer=tok, labels=labels, variant=args.variant,
                  target_tokens=args.target_tokens, context_tokens=args.context_tokens,
                  max_length=args.max_length)
    train_data = FramingDataset(train_rows, **kwargs)
    val_data = FramingDataset(val_rows, **kwargs)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                              generator=generator, collate_fn=Collator(tok), num_workers=0)
    val_loader = DataLoader(val_data, batch_size=args.eval_batch_size, shuffle=False,
                            collate_fn=Collator(tok), num_workers=0)
    positives = np.sum([item["labels"] for item in train_data.items], axis=0)
    negatives = len(train_data) - positives
    pos_weight = torch.as_tensor(np.clip(np.sqrt(negatives / np.maximum(positives, 1)),
                                         1.0, 4.0), dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = math.ceil(len(train_loader) / args.accumulation) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * 0.10), steps)
    scorer = scorer_module()
    metadata = {
        "variant": args.variant, "seed": args.seed, "model": args.model,
        "revision": args.revision, "epochs": args.epochs,
        "batch_size": args.batch_size, "gradient_accumulation": args.accumulation,
        "learning_rate": args.lr, "weight_decay": args.weight_decay,
        "warmup_fraction": 0.10, "target_tokens": args.target_tokens,
        "context_tokens": args.context_tokens, "max_length": args.max_length,
        "precision": args.precision, "pos_weight": pos_weight.cpu().tolist(),
        "train_paragraphs": len(train_rows), "validation_paragraphs": len(val_rows),
        "labels": labels, "selection_data": "validation only",
        "processed_data_sha256": {
            name: hashlib.sha256((ROOT / f"data/processed/{name}.jsonl").read_bytes()).hexdigest()
            for name in ("train", "validation")
        },
        "source_sha256": {
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in ("scripts/train_encoder.py", "src/encoder_utils.py", "src/framing_io.py")
        },
        "split_manifest_sha256": hashlib.sha256((ROOT / "splits/article_split_seed42.json").read_bytes()).hexdigest(),
        "python": platform.python_version(), "torch": torch.__version__,
        "transformers": transformers.__version__, "hip": torch.version.hip,
        "gpu": torch.cuda.get_device_name(0), "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "smoke_test_only": args.smoke,
    }
    (args.output / "training_config.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2), flush=True)
    best, history = None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
