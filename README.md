# NLP Assignment 2

FrameLens27 · SemEval-2027 Task 9, English Subtask 1

## Data

Download `full-data_2026_11_12` and `starter-kit-v2` from the [competition site](https://artist.math.unipd.it/competitions/4/).
Extract them to these paths.

```text
data/raw/official/extracted/data/
vendor/starting-kit-v2/starter-kit-v2/subtask1/scorer-subtask-1.py
```

## CPU baseline

Use Python 3.9.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/prepare_data.py --seed 42
python scripts/run_linear.py --refit-development
```

## RoBERTa

Use Python 3.10 on the school AMD cluster.
Model revision `e2da8e2f811d1448a5b465c236feacd80ffbac7b`.

```bash
pip install -r requirements-training-rocm.txt
python scripts/cache_model.py
mkdir -p logs
sbatch hpc/encoder_matrix.sbatch
```

Each variant runs with seeds 42, 43, and 44.
Run this after the baseline and RoBERTa runs finish.

```bash
python scripts/summarize_encoders.py
```

Results go to `artifacts/`.

## Results

The train, validation, and test sets contain 105/25/20 articles and 850/217/221 paragraphs.
Model and threshold selection use the validation set.
The table shows local test F1 (0–100) from the official scorer.
RoBERTa scores are mean ± standard deviation across three seeds.

| Model | Micro F1 | Macro F1 |
| --- | ---: | ---: |
| TF-IDF + logistic regression | 15.89 | 4.19 |
| RoBERTa, paragraph | 40.56 ± 1.28 | 32.67 ± 0.52 |
| RoBERTa, context | 34.29 ± 3.45 | 27.02 ± 3.39 |

See `LINKS.txt` for the Overleaf report.
