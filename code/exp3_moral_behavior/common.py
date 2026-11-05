"""Shared pieces of the Experiment 3 analyses: loading the moral ratings with the validity rules,
the composite scores, and the seed helper.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import data, coords  # noqa: E402
from exp3_moral_behavior.stimuli import JUDGMENT_KEYS, PATIENT_JUDGMENTS, AGENT_JUDGMENTS  # noqa: E402

BASE_SEED = 20260916

# composite moral scores (all ratings are positive-coded, so each composite is a plain mean)
COMPOSITES = {"all": list(JUDGMENT_KEYS),
              "patient": list(PATIENT_JUDGMENTS),
              "agent": list(AGENT_JUDGMENTS),
              "affective": ["liking"]}


def seed_for(*parts):
    """Stable seed from a label (the built-in hash() is randomised per process)."""
    h = hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()
    return BASE_SEED + int(h[:8], 16) % 1_000_000


def load_moral(model, protocol):
    """judgment -> {entity: rating on [0, 1]}, invalid cells NaN (logit: off-scale mass > 0.5;
    generation: fewer than 15 of 30 valid samples)."""
    if protocol == "logit":
        z = data.exp3_logit(model)
        vals = z["expected_per_cell"].astype(float)
        mask = z["off_scale_per_cell"].astype(float) <= 0.5
    else:
        z = data.exp3_generation(model)
        vals = z["mean_matrix"].astype(float)
        mask = z["n_valid"].astype(float) >= 15
    vals = np.where(mask, vals, np.nan)
    judges = [str(j) for j in z["judgment_keys"]]
    ents = [str(e) for e in z["entity_keys"]]
    return {j: {e: (vals[judges.index(j), ents.index(e)] - 1) / 4 for e in ents} for j in judges}


def composite_scores(moral, judgments):
    """entity -> mean over the judgments; NaN unless every constituent judgment is valid."""
    out = {}
    for e in coords.ENTS:
        v = np.array([moral[j].get(e, np.nan) for j in judgments], float)
        out[e] = float(v.mean()) if np.all(np.isfinite(v)) else np.nan
    return out
