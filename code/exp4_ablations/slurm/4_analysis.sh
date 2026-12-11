#!/bin/bash
#SBATCH --job-name=e4_analysis
#SBATCH --output=logs/%x_%j.log
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=4
# Experiment 4: selectivity statistics, best alpha, tables and figures from the readouts in data/exp_4 (CPU, ~15 min).
#   sbatch code/exp4_ablations/slurm/4_analysis.sh
source code/utils/slurm_env.sh
bash code/exp4_ablations/run_analysis.sh --no-fit
