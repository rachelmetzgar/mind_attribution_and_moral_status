#!/usr/bin/env python3
"""Experiment 1: where each model places "you" (itself).

Per model and protocol: the self's (E, A); its offset from the human self-placement (Gray et
al. you_self = (0.76, 0.92)); and the self's z-scored residual from the linear regression of the
model's scores on the human scores across the retained entities, per dimension and Combined
(|z| > 1.96 = the self is an outlier relative to how the model maps the other entities).

Output: results/exp_1/self_representation.csv   (CPU, seconds)
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import paths, coords  # noqa: E402
from utils.models import MODEL_LIST  # noqa: E402


def z_resid(mv, hv, keys):
    b = np.polyfit(hv, mv, 1)
    res = mv - np.polyval(b, hv)
    sd = res.std()
    i = keys.index("you_self")
    return float((res[i] - res.mean()) / sd) if sd > 0 else np.nan


def main():
    rows = []
    human = coords.human_coords()
    h_self = human["you_self"]
    for m in MODEL_LIST:
        for proto, loader in [("logit", coords.model_logit_coords), ("generation", coords.model_generation_coords)]:
            try:
                xy = loader(m)
            except FileNotFoundError:
                continue
            if "you_self" not in xy:
                continue
            keys, mE, mA = coords.as_arrays(xy)
            _, hE, hA = coords.as_arrays(human, keys)
            s = xy["you_self"]
            rows.append({"model": m, "protocol": proto,
                         "self_E": round(s.E, 3), "self_A": round(s.A, 3),
                         "human_self_E": h_self.E, "human_self_A": h_self.A,
                         "dE": round(s.E - h_self.E, 3), "dA": round(s.A - h_self.A, 3),
                         "z_resid_E": round(z_resid(mE, hE, keys), 2),
                         "z_resid_A": round(z_resid(mA, hA, keys), 2),
                         "z_resid_C": round(z_resid((mE + mA) / 2, (hE + hA) / 2, keys), 2)})
    out = paths.results_dir(1) / "self_representation.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print("wrote", out, len(rows), "rows")


if __name__ == "__main__":
    main()
