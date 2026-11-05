#!/usr/bin/env python3
"""Experiment 3: overall mind attribution vs overall moral consideration.

Per model x mind source {model, human} x protocol {logit, generation}: the per-entity composite
moral scores (all = mean of the six judgments; patient = destruction, happiness, harm, soul;
agent = punishment; affective = liking) correlated (Pearson, Spearman stored) with the mind
Combined score C = (E + A)/2 and with E and A separately, one-tailed (r > 0) by 10,000
entity-label permutations. An entity enters a composite only if every constituent judgment is valid.

Output: results/exp_3/moral_composite.csv   (CPU, ~15 min)
"""
import csv
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import paths, stats, coords  # noqa: E402
from utils.models import MODEL_LIST  # noqa: E402
from exp3_moral_behavior.common import load_moral, seed_for, composite_scores, COMPOSITES  # noqa: E402


def main():
    human = coords.human_coords()
    rows = []
    for m in MODEL_LIST:
        try:
            mind_by_proto = {"logit": coords.model_logit_coords(m), "generation": coords.model_generation_coords(m)}
            moral_by_proto = {p: load_moral(m, p) for p in ("logit", "generation")}
        except FileNotFoundError:
            continue
        for proto in ("logit", "generation"):
            moral = moral_by_proto[proto]
            for src, xy in [("model", mind_by_proto[proto]), ("human", human)]:
                for comp, judgments in COMPOSITES.items():
                    sc = composite_scores(moral, judgments)
                    keys = [e for e in coords.ENTS if e in xy and np.isfinite(sc[e])]
                    if len(keys) < 8:
                        continue
                    y = np.array([sc[e] for e in keys])
                    _, E, A = coords.as_arrays(xy, keys)
                    for dim, mv in [("C", (E + A) / 2), ("E", E), ("A", A)]:
                        seed = seed_for("mc", m, src, proto, comp, dim)
                        pe = stats.perm_corr(mv, y, tail="greater", method="pearson", seed=seed)
                        sp = stats.perm_corr(mv, y, tail="greater", method="spearman", seed=seed + 1)
                        rows.append(dict(model=m, mind_source=src, protocol=proto, composite=comp, dim=dim, n=len(keys),
                                         r=round(pe["r"], 4), p=round(pe["p"], 5),
                                         rho=round(sp["r"], 4), p_rho=round(sp["p"], 5)))
        print(f"{m} done", flush=True)
    out = paths.results_dir(3) / "moral_composite.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows) {datetime.now():%H:%M}")


if __name__ == "__main__":
    main()
