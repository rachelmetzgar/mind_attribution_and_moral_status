#!/bin/bash
#SBATCH --job-name=e3_logit
#SBATCH --output=logs/%x_%j.log
#SBATCH --mem=32G
#SBATCH --time=0:30:00
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
# Experiment 3, logit protocol, one model. Submit from the repository root:
#   sbatch --export=MODEL=llama2_13b_chat code/exp3_moral_behavior/slurm/1_elicit_logit.sh
# Memory sizing and CONDA_ENV as in code/exp1_mind_attribution/slurm/1_elicit_logit.sh.
source code/utils/slurm_env.sh
python code/exp3_moral_behavior/1_elicit_logit.py --model "$MODEL"
