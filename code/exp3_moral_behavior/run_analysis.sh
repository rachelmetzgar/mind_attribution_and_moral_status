#!/bin/bash
# Experiment 3: every analysis, table and figure of the paper from data/exp_3 (and the Experiment 1 mind maps in data/exp_1).
# CPU, ~3 h (the permutation tests of 3_mind_moral.py dominate).
set -euo pipefail
cd "$(dirname "$0")"
python 3_mind_moral.py
python 4_typology.py
python 5_refusal.py
python 6_moral_composite.py
python 7_moral_entity_profile.py
python 8_tables.py
python 9_figures.py
