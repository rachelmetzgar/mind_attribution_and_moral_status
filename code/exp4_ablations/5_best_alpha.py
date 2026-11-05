#!/usr/bin/env python3
"""Experiment 4: the ablation strength reported for each (model, RSA model).

Per model and RSA model, α is the strength at which Experience and Agency together beat the most
controls (each against 4 controls; 0–8). Ties are broken by the more even split across the two
judgments (highest per-judgment minimum, then smallest spread), then the lowest α. Harm (moral
patiency) is reported at that α but does not enter the choice. A row with no control beaten at any
α is marked "none (lowest α …)" and reports Harm at the lowest α.

Usage:   python 5_best_alpha.py          (seconds)
Input:   results/exp_4/selectivity_stats.csv
Output:  results/exp_4/best_alpha.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import paths  # noqa: E402
from utils.models import GEN_OF, SIZE_OF, RELEASE  # noqa: E402

TASKS = [("feelings", "Experience"), ("thinks", "Agency")]        # enter the ranking
EXTRA = [("protected", "Moral patient")]                          # reported at the chosen α
SHORT_TK = {"feelings": "E", "thinks": "A", "protected": "M"}
CTL = ["expensive", "large", "loud", "spicy"]


def rank_key(d):
    ns = [d[tk][0] for tk, _ in TASKS]
    return (sum(ns), min(ns), -(max(ns) - min(ns)), -float(np.var(ns)))


def main():
    S = pd.read_csv(paths.results_dir(4) / "selectivity_stats.csv")
    S["beat"] = (S.sel_sig.astype(str) == "True").astype(int)
    S = S[S.mind_task.isin([t for t, _ in TASKS + EXTRA])]
    out = []
    for (m, src), g in S.groupby(["model", "source"]):
        per_a = {}
        for a, ga in g.groupby("alpha"):
            if ga[ga.mind_task.isin([t for t, _ in TASKS])].mind_task.nunique() < len(TASKS):
                continue
            d = {}
            for tk, _ in TASKS + EXTRA:
                gt = ga[ga.mind_task == tk]
                if not len(gt):
                    d[tk] = (0, [], []); continue
                won = sorted(gt[gt.beat == 1].control.tolist())
                lost = sorted(c for c in CTL if c not in won and c in set(gt.control))
                d[tk] = (len(won), won, lost)
            per_a[float(a)] = d
        if not per_a:
            continue
        keys = {a: rank_key(d) for a, d in per_a.items()}
        best_total = max(k[0] for k in keys.values())
        top = max(keys.values())
        winners = sorted(a for a, k in keys.items() if k == top)
        less_even = sorted(a for a, k in keys.items() if k[0] == best_total and k != top)
        totals = ", ".join(f"{a:g}: " + "+".join(f"{SHORT_TK[tk]}{d[tk][0]}" for tk, _ in TASKS) + f"={keys[a][0]}"
                           for a, d in sorted(per_a.items()))
        a = winners[0]
        d = per_a[a]
        r = {"family": GEN_OF.get(m, m.split("_")[0]), "size": SIZE_OF.get(m, ""), "release": RELEASE.get(m, ""),
             "model": m, "source": src, "totals_by_alpha": totals, "n_alpha": len(per_a),
             "less_even": ", ".join(f"{x:g}" for x in less_even),
             "alpha": (f"{a:g}" if best_total > 0 else f"none (lowest α {a:g})"),
             "same_at": ("" if best_total == 0 else ", ".join(f"{x:g}" for x in winners[1:])), "total": keys[a][0]}
        for tk, _ in TASKS + EXTRA:
            n, won, lost = d[tk]
            r[f"n_{tk}"] = n; r[f"won_{tk}"] = ", ".join(won) or "–"; r[f"lost_{tk}"] = ", ".join(lost) or "–"
        out.append(r)
    # rows stay in (model, source) groupby order: later tie-breaks among equal totals follow this order
    path = paths.results_dir(4) / "best_alpha.csv"
    pd.DataFrame(out).to_csv(path, index=False)
    print(f"wrote {path} ({len(out)} rows)")


if __name__ == "__main__":
    main()
