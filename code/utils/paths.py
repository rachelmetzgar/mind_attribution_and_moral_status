"""Repository layout. Every path used by the pipeline is resolved here.

    <root>/
      code/      this package and the four experiment folders
      data/      model outputs shipped as zips (unzipped on first use into data/exp_N/<model>/)
      data/raw/  full-size files written by the GPU extraction scripts (not shipped; see data/README.md)
      results/   analysis outputs, tables and figures, one folder per experiment (exp_1 .. exp_4)
      logs/      SLURM logs (ignored by git)

The root is the parent of ``code/``; set the environment variable MIND_MORAL_ROOT to point the
pipeline at another checkout (used by the verification run).
"""
import os
from pathlib import Path

ROOT = Path(os.environ.get("MIND_MORAL_ROOT", Path(__file__).resolve().parents[2])).resolve()
CODE = ROOT / "code"
DATA = ROOT / "data"
RAW = DATA / "raw"
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"

EXP_NAME = {1: "exp_1", 2: "exp_2", 3: "exp_3", 4: "exp_4"}


def _mk(p, mkdir):
    if mkdir:
        p.mkdir(parents=True, exist_ok=True)
    return p


def data_dir(exp, model=None, mkdir=False):
    """data/exp_N[/<model>] — the shipped (compact) model outputs."""
    p = DATA / EXP_NAME[exp]
    return _mk(p / model if model else p, mkdir)


def raw_dir(exp, model=None, mkdir=False):
    """data/raw/exp_N[/<model>] — full-size extraction outputs (regenerated, not shipped)."""
    p = RAW / EXP_NAME[exp]
    return _mk(p / model if model else p, mkdir)


def results_dir(exp, mkdir=True):
    return _mk(RESULTS / EXP_NAME[exp], mkdir)


def figures_dir(exp, mkdir=True):
    return _mk(results_dir(exp) / "figures", mkdir)


def tables_dir(exp, mkdir=True):
    return _mk(results_dir(exp) / "tables", mkdir)


def directions_dir(mkdir=True):
    """results/exp_4/directions — the fitted mind subspaces (one npz per model x source)."""
    return _mk(results_dir(4) / "directions", mkdir)
