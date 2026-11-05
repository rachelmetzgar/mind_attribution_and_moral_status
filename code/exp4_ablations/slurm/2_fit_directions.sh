#!/bin/bash
#SBATCH --job-name=e4_fit
#SBATCH --output=logs/%x_%j.log
#SBATCH --mem=16G
#SBATCH --time=8:00:00
#SBATCH --cpus-per-task=4
# Experiment 4: fit the mind subspace under the three RSA models (CPU; all models ~8 h, dominated by the
# 120-entity RSA permutations; one model ~15 min). Submit from the repository root:
#   sbatch code/exp4_ablations/slurm/2_fit_directions.sh                       # all models, all sources
#   sbatch --export=MODEL=llama2_13b_chat code/exp4_ablations/slurm/2_fit_directions.sh   # one model
source code/utils/slurm_env.sh
for SRC in original noself set120; do
  python code/exp4_ablations/2_fit_directions.py --source "$SRC" ${MODEL:+--models "$MODEL"}
done
