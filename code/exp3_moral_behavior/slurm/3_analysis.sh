#!/bin/bash
#SBATCH --job-name=e3_analysis
#SBATCH --output=logs/%x_%j.log
#SBATCH --mem=16G
#SBATCH --time=5:00:00
#SBATCH --cpus-per-task=4
# Experiment 3 analysis, tables and figures from data/exp_3 and data/exp_1 (CPU, ~3 h). Submit from the repository root:
#   sbatch code/exp3_moral_behavior/slurm/3_analysis.sh
source code/utils/slurm_env.sh
bash code/exp3_moral_behavior/run_analysis.sh
