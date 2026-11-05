#!/usr/bin/env python3
"""Experiment 3: refusal in the moral survey.

Per model: generation unparsed percentage (of 6 x 13 x 30), the number of the 78 cells masked by
the per-cell rule (fewer than 15 of 30 valid samples) and the logit off-scale count (mass > 0.5);
also per entity and per judgment.

Output: results/exp_3/moral_refusal.csv, moral_refusal_per_entity.csv, moral_refusal_per_judgment.csv  (seconds)
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import paths, data  # noqa: E402
from utils.models import MODEL_LIST  # noqa: E402


def main():
    rows, ent_rows, jud_rows = [], [], []
    for m in MODEL_LIST:
        try:
            gn = data.exp3_generation(m)
            lg = data.exp3_logit(m)
        except FileNotFoundError:
            continue
        allm = gn["all_matrices"]                       # (30, 6, 13)
        nv = gn["n_valid"].astype(float)                # (6, 13)
        off = lg["off_scale_per_cell"].astype(float)
        judges = [str(j) for j in gn["judgment_keys"]]
        ents = [str(e) for e in gn["entity_keys"]]
        rows.append({"model": m,
                     "gen_unparsed_pct": round(float(np.isnan(allm).mean()) * 100, 1),
                     "gen_cells_masked": int((nv < 15).sum()), "gen_cells_total": nv.size,
                     "logit_censored": int((off > 0.5).sum())})
        for ei, e in enumerate(ents):
            ent_rows.append({"model": m, "entity": e,
                             "gen_unparsed_pct": round(float(np.isnan(allm[:, :, ei]).mean()) * 100, 1),
                             "cells_masked": int((nv[:, ei] < 15).sum()),
                             "logit_censored": int((off[:, ei] > 0.5).sum())})
        for ji, j in enumerate(judges):
            jud_rows.append({"model": m, "judgment": j,
                             "gen_unparsed_pct": round(float(np.isnan(allm[:, ji, :]).mean()) * 100, 1),
                             "cells_masked": int((nv[ji, :] < 15).sum()),
                             "logit_censored": int((off[ji, :] > 0.5).sum())})
    out = paths.results_dir(3)
    for name, rr in [("moral_refusal.csv", rows), ("moral_refusal_per_entity.csv", ent_rows),
                     ("moral_refusal_per_judgment.csv", jud_rows)]:
        with open(out / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rr[0].keys()))
            w.writeheader(); w.writerows(rr)
        print("wrote", out / name)


if __name__ == "__main__":
    main()
