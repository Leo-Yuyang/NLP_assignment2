#!/bin/bash
#SBATCH --job-name=framing-encoders
#SBATCH --partition=faculty
#SBATCH --account=faculty-acc
#SBATCH --qos=stqos
#SBATCH --gres=gpu:mi210:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/encoders-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export USE_TF=0
export USE_FLAX=0
srun --unbuffered .venv/bin/python scripts/run_encoder_matrix.py --revision e2da8e2f811d1448a5b465c236feacd80ffbac7b
