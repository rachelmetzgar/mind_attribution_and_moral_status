#!/bin/bash
#SBATCH --job-name=e3_typology
#SBATCH --output=logs/%x_%j.log
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=2
# Experiment 3, step 4 alone (Gray's typology; CPU, ~20 min). Submit from the repository root:
#   sbatch code/exp3_moral_behavior/slurm/4_typology.sh
# (slurm/3_analysis.sh runs the whole Experiment 3 chain, ~3 h.)
source code/utils/slurm_env.sh
python code/exp3_moral_behavior/4_typology.py
