#!/bin/bash
# Experiment 1: every analysis, table and figure of the paper from data/exp_1 (CPU, ~1.5 h).
# Run from anywhere; the repository root is found from this file (or MIND_MORAL_ROOT).
set -euo pipefail
cd "$(dirname "$0")"
python 3_alignment_axis_procrustes.py
python 4_refusal.py
python 5_self_representation.py
python 6_entity_influence.py
python 7_entity_residuals.py
python 8_tables.py
python 9_figures.py
