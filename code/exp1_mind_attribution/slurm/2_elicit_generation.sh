#!/bin/bash
#SBATCH --job-name=e1_gen
#SBATCH --output=logs/%x_%j.log
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
# Experiment 1, generation protocol (30 samples x 234 cells), one model. Submit from the repository root:
#   sbatch --export=MODEL=llama2_13b_chat code/exp1_mind_attribution/slurm/2_elicit_generation.sh
# Memory sizing and CONDA_ENV as in 1_elicit_logit.sh.
source code/utils/slurm_env.sh
python code/exp1_mind_attribution/2_elicit_generation.py --model "$MODEL"
