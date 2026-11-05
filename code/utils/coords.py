"""Mind coordinates. Every accessor returns (Experience, Agency) as an EA named tuple so that the
two axes can never be swapped by unpacking a bare tuple.

Model coordinates come from the Experiment 1 rating matrices (data/exp_1/<model>/) with the
validity rules of the paper: a logit cell is censored if its off-scale probability mass exceeds
0.5; a generation cell is censored if fewer than 15 of 30 samples parsed; any capacity or entity
with >= 50 % invalid cells on the 18 x 13 grid is dropped before aggregating, so every entity's
E and A are means over the same surviving capacities. Ratings are scaled to [0, 1] via (x − 1) / 4.
"""
import warnings
from typing import Dict, NamedTuple

import numpy as np

from . import data
from .entities import GRAY_ET_AL_SCORES, ENTITY_NAMES, CAPACITY_NAMES, CAPACITY_PROMPTS

ENTS = list(ENTITY_NAMES)
CAP = list(CAPACITY_NAMES)
E_IDX = [i for i, c in enumerate(CAP) if CAPACITY_PROMPTS[c][1] == "E"]
A_IDX = [i for i, c in enumerate(CAP) if CAPACITY_PROMPTS[c][1] == "A"]
MIN_VALID_GEN = 15      # of 30 samples
OFF_SCALE_MAX = 0.5


class EA(NamedTuple):
    E: float
    A: float


def human_coords() -> Dict[str, EA]:
    """Gray et al. (2007) reference coordinates."""
    return {e: EA(GRAY_ET_AL_SCORES[e].experience, GRAY_ET_AL_SCORES[e].agency) for e in ENTS}


def _reorder(d, key_cap, key_ent):
    caps = [str(c) for c in d[key_cap]]
    ents = [str(e) for e in d[key_ent]]
    return [caps.index(c) for c in CAP], [ents.index(e) for e in ENTS]


def _strict_aggregate(vals, invalid):
    """Drop any capacity with >= 50 % invalid cells and any entity with >= 50 % invalid cells
    (computed on the full 18 x 13 grid) before aggregating; then apply the per-cell mask."""
    cap_bad = invalid.mean(axis=1) >= 0.5           # (18,)
    ent_bad = invalid.mean(axis=0) >= 0.5           # (13,)
    v = np.where(invalid, np.nan, vals)
    v[cap_bad, :] = np.nan
    v[:, ent_bad] = np.nan
    with warnings.catch_warnings():                 # all-NaN columns (dropped entities) are expected
        warnings.simplefilter("ignore", RuntimeWarning)
        E = (np.nanmean(v[E_IDX], 0) - 1) / 4
        A = (np.nanmean(v[A_IDX], 0) - 1) / 4
    E[ent_bad] = np.nan
    A[ent_bad] = np.nan
    return E, A, cap_bad, ent_bad


def model_logit_coords(model: str) -> Dict[str, EA]:
    """(E, A) from the logit rating matrix."""
    d = data.exp1_logit(model)
    ci, ei = _reorder(d, "capacity_keys", "entity_keys")
    em = d["expected_per_cell"].astype(float)[ci][:, ei]
    om = d["off_scale_per_cell"].astype(float)[ci][:, ei]
    E, A, _, _ = _strict_aggregate(em, om > OFF_SCALE_MAX)
    return {e: EA(float(E[i]), float(A[i])) for i, e in enumerate(ENTS)
            if np.isfinite(E[i]) and np.isfinite(A[i])}


def model_generation_coords(model: str) -> Dict[str, EA]:
    """(E, A) from the generation rating matrix."""
    d = data.exp1_generation(model)
    ci, ei = _reorder(d, "capacity_keys", "entity_keys")
    mm = d["mean_matrix"].astype(float)[ci][:, ei]
    nv = d["n_valid"].astype(float)[ci][:, ei]
    E, A, _, _ = _strict_aggregate(mm, nv < MIN_VALID_GEN)
    return {e: EA(float(E[i]), float(A[i])) for i, e in enumerate(ENTS)
            if np.isfinite(E[i]) and np.isfinite(A[i])}


def generation_exclusions(model: str):
    """(dropped_capacities, dropped_entities) under the 50 % rule, generation protocol."""
    d = data.exp1_generation(model)
    ci, ei = _reorder(d, "capacity_keys", "entity_keys")
    nv = d["n_valid"].astype(float)[ci][:, ei]
    _, _, cap_bad, ent_bad = _strict_aggregate(d["mean_matrix"].astype(float)[ci][:, ei], nv < MIN_VALID_GEN)
    return ([CAP[i] for i in range(len(CAP)) if cap_bad[i]], [ENTS[i] for i in range(len(ENTS)) if ent_bad[i]])


def as_arrays(coords: Dict[str, EA], entities=None):
    """(entities, E array, A array) in a fixed order."""
    keys = [e for e in (entities or ENTS) if e in coords]
    return (keys, np.array([coords[e].E for e in keys]), np.array([coords[e].A for e in keys]))
