import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--revision", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--epochs", type=int, default=8)
    args = p.parse_args()
    matrix = ROOT / "artifacts/encoder_matrix"
    matrix.mkdir(parents=True, exist_ok=True)
    plan = {"variants": ["paragraph", "context"], "seeds": args.seeds,
            "epochs": args.epochs, "model_revision": args.revision,
            "selection_data": "validation only", "test_evaluation_after_all_training": True}
    plan_path = matrix / "experiment_plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("Existing matrix has a different plan; use a separate experiment directory")
    plan_path.write_text(json.dumps(plan, indent=2))
    runs = []
    for variant in plan["variants"]:
        for seed in args.seeds:
            out = matrix / f"{variant}_seed{seed}"
            runs.append(out)
            if not (out / "complete.json").exists():
                subprocess.run([
                    sys.executable, str(ROOT / "scripts/train_encoder.py"),
                    "--variant", variant, "--seed", str(seed), "--revision", args.revision,
                    "--epochs", str(args.epochs), "--output", str(out),
                ], cwd=ROOT, check=True)
    for out in runs:
        if not (out / "test_results.json").exists():
            subprocess.run([sys.executable, str(ROOT / "scripts/evaluate_encoder.py"),
                            "--run", str(out), "--split", "test"], cwd=ROOT, check=True)
    results = []
    for out in runs:
        selected = json.loads((out / "selected.json").read_text())
        score = json.loads((out / "test_results.json").read_text())
        results.append({"run": out.name, "validation": selected, "test": score})
    summary = {"plan": plan, "runs": results, "by_variant": {}}
    for variant in plan["variants"]:
        subset = [r for r in results if r["test"]["variant"] == variant]
        summary["by_variant"][variant] = {"runs": len(subset)}
        for metric in ["micro_f1", "macro_f1"]:
            values = [r["test"][metric] for r in subset]
            summary["by_variant"][variant][metric + "_mean"] = float(np.mean(values))
            summary["by_variant"][variant][metric + "_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    chosen = max(results, key=lambda r: (r["validation"]["micro_f1"], r["validation"]["macro_f1"]))
    summary["validation_selected_deployment_run"] = chosen["run"]
    (matrix / "results_summary.json").write_text(json.dumps(summary, indent=2))
    print("MATRIX_COMPLETE", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
