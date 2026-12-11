#!/bin/bash
# Experiment 4: direction fits (unless --no-fit), selectivity statistics, best alpha, tables, figures.
# CPU. The fits take ~8 h for all 34 models (the 120-entity RSA); everything after them ~15 min.
set -euo pipefail
cd "$(dirname "$0")"
if [ "${1:-}" != "--no-fit" ]; then
  for SRC in original noself set120; do python 2_fit_directions.py --source "$SRC"; done
fi
python 4_selectivity_stats.py
python 5_best_alpha.py
python 6_tables.py
python 7_figures.py
