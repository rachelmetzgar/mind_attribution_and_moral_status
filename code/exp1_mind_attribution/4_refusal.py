#!/usr/bin/env python3
"""Experiment 1: refusal under the two protocols.

Per model: the number of logit cells censored (off-scale probability mass > 0.5, of 234), the
generation unparsed rate (responses with no 1–5 rating, of 18 x 13 x 30), and the capacities and
entities dropped from the generation analysis by the 50 % rule (a capacity or entity is dropped
when >= 50 % of its cells have fewer than 15 of 30 valid samples). Also per entity and per capacity.

Output: results/exp_1/refusal.csv, refusal_per_entity.csv, refusal_per_capacity.csv   (CPU, < 1 min)
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import paths, data, coords  # noqa: E402
from utils.entities import ENTITY_NAMES, CAPACITY_NAMES, CAPACITY_PROMPTS  # noqa: E402
from utils.models import MODEL_LIST  # noqa: E402


def main():
    rows, ent_rows, cap_rows = [], [], []
    for m in MODEL_LIST:
        try:
            lg = data.exp1_logit(m)
            gn = data.exp1_generation(m)
        except FileNotFoundError:
            continue
        off = lg["off_scale_per_cell"].astype(float)
        ents = [str(e) for e in lg["entity_keys"]]
        l_caps = [str(c) for c in lg["capacity_keys"]]
        allm = gn["all_matrices"]
        g_ents = [str(e) for e in gn["entity_keys"]]
        g_caps = [str(c) for c in gn["capacity_keys"]]
        dc, de = coords.generation_exclusions(m)
        rows.append({"model": m,
                     "dropped_capacities": ";".join(dc),
                     "dropped_entities": ";".join(de),
                     "logit_censored": int((off > 0.5).sum()),
                     "logit_cells": off.size,
                     "logit_mean_offscale": round(float(off.mean()), 4),
                     "gen_unparsed": int(np.isnan(allm).sum()),
                     "gen_trials": allm.size,
                     "gen_unparsed_pct": round(float(np.isnan(allm).mean() * 100), 2)})
        for e in ENTITY_NAMES:
            ent_rows.append({"model": m, "entity": e,
                             "logit_censored": int((off[:, ents.index(e)] > 0.5).sum()),
                             "gen_unparsed_pct": round(float(np.isnan(allm[:, :, g_ents.index(e)]).mean() * 100), 1)})
        for c in CAPACITY_NAMES:
            cap_rows.append({"model": m, "capacity": c, "axis": CAPACITY_PROMPTS[c][1],
                             "logit_censored": int((off[l_caps.index(c), :] > 0.5).sum()),
                             "gen_unparsed_pct": round(float(np.isnan(allm[:, g_caps.index(c), :]).mean() * 100), 1)})
    out = paths.results_dir(1)
    for name, rr in [("refusal.csv", rows), ("refusal_per_entity.csv", ent_rows), ("refusal_per_capacity.csv", cap_rows)]:
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0].keys()))
            w.writeheader(); w.writerows(rr)
        print("wrote", out / name)


if __name__ == "__main__":
    main()
