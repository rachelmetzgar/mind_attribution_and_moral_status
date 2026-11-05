#!/bin/bash
#SBATCH --job-name=e1_logit
#SBATCH --output=logs/%x_%j.log
#SBATCH --mem=32G
#SBATCH --time=0:40:00
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
# Experiment 1, logit protocol, one model. Submit from the repository root:
#   sbatch --export=MODEL=llama2_13b_chat code/exp1_mind_attribution/slurm/1_elicit_logit.sh
# Memory: 16G for <= 4B models, 32G for 7-9B, 40G for 12-14B, 112G (+ --gres=gpu:2) for 24-32B,
# 150G (+ --gres=gpu:2) for the 4-bit 70B-class models. The Ministral-3 and Olmo-3 models need
# CONDA_ENV=mind_moral_tf5 (see code/envs/environment_tf5.yml).
source code/utils/slurm_env.sh
python code/exp1_mind_attribution/1_elicit_logit.py --model "$MODEL"
