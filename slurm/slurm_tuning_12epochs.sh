#!/bin/bash
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --job-name=ner-tune12
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --array=1-36%3

set -euo pipefail

cd /scratch-shared/mdoucet/DutchClinicalNER
mkdir -p logs outputs
source .venv/bin/activate

python run_csv_row.py --csv runs/runs_tuning_12epochs.csv --row "${SLURM_ARRAY_TASK_ID}"
