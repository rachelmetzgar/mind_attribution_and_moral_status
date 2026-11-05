#!/bin/bash
#SBATCH --job-name=e1_analysis
#SBATCH --output=logs/%x_%j.log
#SBATCH --mem=16G
#SBATCH --time=3:00:00
#SBATCH --cpus-per-task=4
# Experiment 1 analysis, tables and figures from data/exp_1 (CPU, ~1.5 h). Submit from the repository root:
#   sbatch code/exp1_mind_attribution/slurm/3_analysis.sh
source code/utils/slurm_env.sh
bash code/exp1_mind_attribution/run_analysis.sh
