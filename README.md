# NLP Assignment 2

SemEval-2027 Task 9, English Subtask 1. Team: FrameLens27.

## Setup

Python 3.9 for the CPU baseline:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download `full-data_2026_11_12` and `starter-kit-v2` from the approved account:
https://artist.math.unipd.it/competitions/4/

Extract the November 12 corpus and starter kit to these locations:

```text
data/raw/official/extracted/data/
vendor/starting-kit-v2/starter-kit-v2/subtask1/scorer-subtask-1.py
```

## Run

```bash
python scripts/prepare_data.py --seed 42
python scripts/run_linear.py --refit-development
```

The article split contains 105/25/20 articles and 850/217/221 paragraphs for
training/validation/test. Only validation is used to select models and thresholds.

On the school's AMD GPU server, use Python 3.10 and install
`requirements-training-rocm.txt` instead of the CPU requirements. Then run:

RoBERTa revision: `e2da8e2f811d1448a5b465c236feacd80ffbac7b`.

```bash
pip install -r requirements-training-rocm.txt
python scripts/cache_model.py
mkdir -p logs
sbatch hpc/encoder_matrix.sbatch
```

The Slurm script runs paragraph-only and context RoBERTa for seeds 42, 43, 44.
Its resource settings match the school cluster.

After both the baseline and encoder runs finish:

```bash
python scripts/summarize_encoders.py
```

Outputs are written to `artifacts/`. The official scorer handles empty label sets.
Data, model files, caches, and logs are excluded from git.

## Results

Local test F1 (0–100); encoder results are mean ± standard deviation over three seeds.

| Model | Micro F1 | Macro F1 |
| --- | ---: | ---: |
| TF-IDF + logistic regression | 15.89 | 4.19 |
| RoBERTa, paragraph | 40.56 ± 1.28 | 32.67 ± 0.52 |
| RoBERTa, context | 34.29 ± 3.45 | 27.02 ± 3.39 |

The report and its source are in the Overleaf project listed in `LINKS.txt`.
