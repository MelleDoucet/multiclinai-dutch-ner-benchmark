#!/bin/bash
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --job-name=en-bcmbert
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --array=1-18%1

set -euo pipefail

cd /scratch-shared/mdoucet/DutchClinicalNER
mkdir -p logs outputs
source .venv/bin/activate

python run_csv_row.py \
  --csv runs/runs_english_bioclinical_modernbert.csv \
  --row "${SLURM_ARRAY_TASK_ID}" \
  --data-root MultiClinAI-training+NER_test_bg_v1.2.1_260320/MultiClinNER/MultiClinNER-en/MultiClinNER-en-train
