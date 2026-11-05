#!/bin/bash
# Shared environment setup sourced by every SLURM wrapper in code/exp*/slurm/.
#
#   MIND_MORAL_ROOT    repository root (default: the directory sbatch was run from)
#   CONDA_ENV          conda environment to activate (default: mind_moral; the four
#                      transformers-5 models need mind_moral_tf5, see utils/models.py)
#   MIND_MORAL_MODULE  optional environment module to load before conda (cluster specific)
#
# The wrappers are submitted from the repository root:  sbatch code/exp1_mind_attribution/slurm/1_elicit_logit.sh
set -euo pipefail
export PS1=${PS1:-}
cd "${MIND_MORAL_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export MIND_MORAL_ROOT="$PWD"
if [ -n "${MIND_MORAL_MODULE:-}" ]; then
  module load "$MIND_MORAL_MODULE"
fi
export PYTHONNOUSERSITE=1
set +u
CONDA_BASE="$(conda info --base)"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-mind_moral}"
set -u
trap 'set +u; conda deactivate >/dev/null 2>&1 || true; set -u' EXIT
mkdir -p logs
echo "[$(date '+%F %T')] host=$(hostname) env=${CONDA_ENV:-mind_moral} root=$MIND_MORAL_ROOT"
