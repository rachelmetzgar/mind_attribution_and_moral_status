#!/bin/bash
#SBATCH --job-name=e4_set120
#SBATCH --output=logs/%x_%j.log
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
# Experiment 4: ratings + activations for the 120-entity set, one model. Submit from the repository root:
#   sbatch --export=MODEL=llama2_13b_chat code/exp4_ablations/slurm/1_extract_set120.sh
# Memory sizing and CONDA_ENV as in code/exp1_mind_attribution/slurm/1_elicit_logit.sh; set
# MIND_MORAL_SCORE_CHUNK=4 (32B-class) or 2 (4-bit 70B-class) to lower the scoring batch size.
source code/utils/slurm_env.sh
python code/exp4_ablations/1_extract_set120.py --model "$MODEL"
