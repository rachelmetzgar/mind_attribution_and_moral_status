#!/bin/bash
# Experiment 2: the RSA of every model (results/exp_2/per_model/), the merged results, the table and the figures.
# CPU, ~40 min. Needs data/exp_2 (compact RDMs) and data/exp_1 (the models' own mind maps).
set -euo pipefail
cd "$(dirname "$0")"
python 2_rsa.py
python 3_tables.py
python 4_figures.py
