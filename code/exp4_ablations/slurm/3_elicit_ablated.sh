#!/bin/bash
#SBATCH --job-name=e4_ablate
#SBATCH --output=logs/%x_%j.log
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
# Experiment 4: clean + ablated readouts (3 RSA models x alphas 1,4,10,20[,pick]), one model.
#   sbatch --export=MODEL=llama2_13b_chat[,SOURCES=original,noself,set120][,ALPHAS=1,4,10,20,pick] code/exp4_ablations/slurm/3_elicit_ablated.sh
# Memory sizing and CONDA_ENV as in code/exp1_mind_attribution/slurm/1_elicit_logit.sh.
source code/utils/slurm_env.sh
python code/exp4_ablations/3_elicit_ablated.py --model "$MODEL" ${SOURCES:+--sources "$SOURCES"} ${ALPHAS:+--alphas "$ALPHAS"}
