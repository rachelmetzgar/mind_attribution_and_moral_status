#!/bin/bash
#SBATCH --job-name=e2_extract
#SBATCH --output=logs/%x_%j.log
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
# Experiment 2 activation extraction, one model. Submit from the repository root:
#   sbatch --export=MODEL=llama2_13b_chat code/exp2_neural_rsa/slurm/1_extract.sh
# Memory sizing and CONDA_ENV as in code/exp1_mind_attribution/slurm/1_elicit_logit.sh.
source code/utils/slurm_env.sh
python code/exp2_neural_rsa/1_extract.py --model "$MODEL"
