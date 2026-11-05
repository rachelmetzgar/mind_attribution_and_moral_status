#!/usr/bin/env python3
"""Experiment 1: leave-one-entity-out influence of each entity on the model–human alignment.

Per model and protocol, three alignment statistics are recomputed without each entity in turn:
  exp1_rC  Pearson r of the Combined score (E + A) / 2 between model and human
  exp1_rE  the axis-faithful r(E_m, E_h)
  exp1_rA  the axis-faithful r(A_m, A_h)
Influence = r with the entity minus r without it (positive = the entity strengthens the
alignment); influences are z-scored within the model and |z| > 1.96 is flagged. The full-sample
statistic and each leave-one-out statistic carry a one-tailed 10,000-permutation p (entity labels).
Seeds are md5 hashes of (model, protocol, stimulus set) and of the entity name.

Output: results/exp_1/entity_influence.csv   (CPU, ~40 min)
"""
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import paths, stats, coords  # noqa: E402
from utils.models import MODEL_LIST  # noqa: E402

SET = "original"            # stimulus-set token of the seed labels


def main():
    rows = []
    human = coords.human_coords()
    for m in MODEL_LIST:
        for proto, loader in [("logit", coords.model_logit_coords), ("generation", coords.model_generation_coords)]:
            try:
                xy = loader(m)
            except FileNotFoundError:
                continue
            avail = [e for e in coords.ENTS if e in xy]

            def stat(entities, _xy=xy):
                ks = [e for e in entities if e in _xy]
                _, mE, mA = coords.as_arrays(_xy, ks)
                _, hE, hA = coords.as_arrays(human, ks)
                return stats.pearson((mE + mA) / 2, (hE + hA) / 2)

            res = stats.loo_influence(stat, avail)
            _, mE, mA = coords.as_arrays(xy, avail)
            _, hE, hA = coords.as_arrays(human, avail)
            _h = hashlib.md5(f"inf|{m}|{proto}|{SET}".encode()).hexdigest()
            seed0 = 20260929 + int(_h[:8], 16) % 1_000_000
            comp_m, comp_h = (mE + mA) / 2, (hE + hA) / 2
            pF = stats.perm_corr(comp_m, comp_h, tail="greater", method="pearson", seed=seed0 + 7)
            pE = stats.perm_corr(mE, hE, tail="greater", seed=seed0)
            pA = stats.perm_corr(mA, hA, tail="greater", seed=seed0 + 1)

            def eseed(e):
                return int(hashlib.md5(e.encode()).hexdigest()[:4], 16) % 10_000

            def row(analysis, r, e, stat_full, p_full, pw):
                return {"analysis": analysis, "model": m, "protocol": proto,
                        "stat_full": round(stat_full, 4), "p_full": round(p_full, 5),
                        "r_E_full": round(pE["r"], 4), "p_E_full": round(pE["p"], 5),
                        "r_A_full": round(pA["r"], 4), "p_A_full": round(pA["p"], 5),
                        "entity": e,
                        "dE": round(xy[e].E - human[e].E, 3), "dA": round(xy[e].A - human[e].A, 3),
                        "influence": round(r["influence"], 4),
                        "r_without": round(pw["r"], 4), "p_without": round(pw["p"], 5),
                        "z": round(r["z"], 2) if np.isfinite(r["z"]) else np.nan,
                        "flagged": r["flagged"]}

            for r in res["rows"]:
                e = r["entity"]
                rest = [x for x in avail if x != e]
                _, rmE, rmA = coords.as_arrays(xy, rest)
                _, rhE, rhA = coords.as_arrays(human, rest)
                pw = stats.perm_corr((rmE + rmA) / 2, (rhE + rhA) / 2, tail="greater", method="pearson",
                                     seed=seed0 + 2 + eseed(e))
                rows.append(row("exp1_rC", r, e, res["stat_full"], pF["p"], pw))

            # per-axis influence on the axis-faithful correlations
            for lab, pick, pfull, off in (("E", lambda a, b, c, d: (a, c), pE, 20),
                                          ("A", lambda a, b, c, d: (b, d), pA, 30)):
                def stat_ax(entities, _xy=xy, _pick=pick):
                    ks = [e for e in entities if e in _xy]
                    _, mE_, mA_ = coords.as_arrays(_xy, ks)
                    _, hE_, hA_ = coords.as_arrays(human, ks)
                    x, y = _pick(mE_, mA_, hE_, hA_)
                    return stats.pearson(x, y)
                res_ax = stats.loo_influence(stat_ax, avail)
                for r in res_ax["rows"]:
                    e = r["entity"]
                    rest = [x for x in avail if x != e]
                    _, rmE, rmA = coords.as_arrays(xy, rest)
                    _, rhE, rhA = coords.as_arrays(human, rest)
                    x, y = pick(rmE, rmA, rhE, rhA)
                    pw = stats.perm_corr(x, y, tail="greater", method="pearson", seed=seed0 + off + eseed(e))
                    rows.append(row(f"exp1_r{lab}", r, e, res_ax["stat_full"], pfull["p"], pw))
            print(f"{m} {proto}: r_C={res['stat_full']:+.2f}", flush=True)
    out = paths.results_dir(1) / "entity_influence.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows, {sum(1 for r in rows if r['flagged'])} flagged)")


if __name__ == "__main__":
    main()
