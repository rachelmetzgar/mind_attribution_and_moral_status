#!/bin/bash
#SBATCH --job-name=e2_analysis
#SBATCH --output=logs/%x_%j.log
#SBATCH --mem=16G
#SBATCH --time=2:00:00
#SBATCH --cpus-per-task=4
# Experiment 2 RSA, table and figures from data/exp_2 (CPU, ~40 min). Submit from the repository root:
#   sbatch code/exp2_neural_rsa/slurm/2_analysis.sh
source code/utils/slurm_env.sh
bash code/exp2_neural_rsa/run_analysis.sh
