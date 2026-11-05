#!/bin/bash
#SBATCH --job-name=e3_gen
#SBATCH --output=logs/%x_%j.log
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
# Experiment 3, generation protocol (30 samples x 78 cells), one model. Submit from the repository root:
#   sbatch --export=MODEL=llama2_13b_chat code/exp3_moral_behavior/slurm/2_elicit_generation.sh
source code/utils/slurm_env.sh
python code/exp3_moral_behavior/2_elicit_generation.py --model "$MODEL"
