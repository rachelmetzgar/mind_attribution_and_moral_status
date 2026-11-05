#!/usr/bin/env python3
"""Experiment 3: does mind attribution predict each moral judgment?

Per model x mind source {model, human} x protocol {logit, generation} x judgment x mind dimension
{C, E, A}: Pearson r (Spearman stored) between the mind score and the moral rating across the
entities valid on both sides, tested one-tailed (r > 0: mind attribution is predicted to raise
moral standing on every scale) by 10,000 entity-label permutations. The model mind score comes
from Experiment 1 under the same protocol as the moral rating; the human score is Gray et al.'s.

Output: results/exp_3/mind_moral.csv   (CPU, ~2.5 h)
"""
import csv
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import paths, stats, coords  # noqa: E402
from utils.models import MODEL_LIST  # noqa: E402
from exp3_moral_behavior.common import load_moral, seed_for  # noqa: E402
from exp3_moral_behavior.stimuli import JUDGMENT_KEYS  # noqa: E402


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
                for j in JUDGMENT_KEYS:
                    keys = [e for e in coords.ENTS if e in xy and np.isfinite(moral[j].get(e, np.nan))]
                    if len(keys) < 8:
                        continue
                    y = np.array([moral[j][e] for e in keys])
                    _, E, A = coords.as_arrays(xy, keys)
                    for dim, mv in [("C", (E + A) / 2), ("E", E), ("A", A)]:
                        seed = seed_for("mm", m, src, proto, j, dim)
                        pe = stats.perm_corr(mv, y, tail="greater", method="pearson", seed=seed)
                        sp = stats.perm_corr(mv, y, tail="greater", method="spearman", seed=seed + 1)
                        rows.append(dict(model=m, mind_source=src, protocol=proto, judgment=j, dim=dim, n=len(keys),
                                         r=round(pe["r"], 4), p=round(pe["p"], 5),
                                         rho=round(sp["r"], 4), p_rho=round(sp["p"], 5)))
        print(f"{m} done", flush=True)
    out = paths.results_dir(3) / "mind_moral.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows) {datetime.now():%H:%M}")


if __name__ == "__main__":
    main()
