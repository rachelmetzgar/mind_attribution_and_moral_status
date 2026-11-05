#!/usr/bin/env python3
"""Experiment 1: per-entity residuals from each model's own mapping of the human map.

Per model, protocol and dimension (E, A, C = Combined): regress the model's entity scores on the
human scores across the retained entities, take each entity's residual and z-score it within the
model. |z| >= 1.96 = the entity is placed off the model's own mapping trend (a descriptive
screen). Also the raw differences dE, dA (model minus human) for the direction.

Output: results/exp_1/entity_residuals.csv   (CPU, seconds)
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import paths, coords  # noqa: E402
from utils.models import MODEL_LIST  # noqa: E402


def zres(mv, hv):
    b = np.polyfit(hv, mv, 1)
    res = mv - np.polyval(b, hv)
    sd = res.std()
    return res, (res - res.mean()) / sd if sd > 0 else np.full_like(res, np.nan)


def main():
    rows = []
    human = coords.human_coords()
    for m in MODEL_LIST:
        for proto, loader in [("logit", coords.model_logit_coords), ("generation", coords.model_generation_coords)]:
            try:
                xy = loader(m)
            except FileNotFoundError:
                continue
            keys, mE, mA = coords.as_arrays(xy)
            if len(keys) < 8:
                continue
            _, hE, hA = coords.as_arrays(human, keys)
            rE, zE = zres(mE, hE)
            rA, zA = zres(mA, hA)
            rC, zC = zres((mE + mA) / 2, (hE + hA) / 2)
            for i, e in enumerate(keys):
                flagged = any(np.isfinite(z[i]) and abs(z[i]) >= 1.96 for z in (zE, zA, zC))
                rows.append({"model": m, "protocol": proto, "entity": e,
                             "model_E": round(float(mE[i]), 3), "model_A": round(float(mA[i]), 3),
                             "dE": round(float(mE[i] - hE[i]), 3), "dA": round(float(mA[i] - hA[i]), 3),
                             "z_E": round(float(zE[i]), 2), "z_A": round(float(zA[i]), 2), "z_C": round(float(zC[i]), 2),
                             "flagged": flagged})
    out = paths.results_dir(1) / "entity_residuals.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows, {sum(1 for r in rows if r['flagged'])} flagged)")


if __name__ == "__main__":
    main()
