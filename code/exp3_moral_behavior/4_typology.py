#!/usr/bin/env python3
"""Experiment 3: Gray's moral typology — does Experience predict moral-patient judgments and
Agency the moral-agent judgment?

Logit protocol. Patient composite = mean of destruction, happiness, harm and soul; agent =
punishment (liking excluded). Per model x mind source {model, human}: the four correlations
r(E, patient), r(A, patient), r(E, agent), r(A, agent), each one-tailed (r > 0); the directional
gaps (patient side H1 r_E > r_A, agent side H1 r_A > r_E) by a 10,000-sample entity bootstrap;
and the combined Gray contrast = patient gap + agent gap, one-tailed by the same bootstrap.
The two agent correlations are the punishment cells of 3_mind_moral.py (logit protocol) and use
its permutation seeds, so both tables report the same p for them.

Output: results/exp_3/typology_baseline.csv   (CPU, ~20 min)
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
from exp3_moral_behavior.stimuli import JUDGMENT_KEYS, PATIENT_JUDGMENTS, AGENT_JUDGMENTS  # noqa: E402


def main():
    human = coords.human_coords()
    rows = []
    for m in MODEL_LIST:
        try:
            moral = load_moral(m, "logit")
            model_xy = coords.model_logit_coords(m)
        except FileNotFoundError:
            continue
        for src, xy in [("model", model_xy), ("human", human)]:
            keys = [e for e in coords.ENTS if e in xy
                    and all(np.isfinite(moral[j].get(e, np.nan)) for j in JUDGMENT_KEYS)]
            if len(keys) < 8:
                continue
            _, E, A = coords.as_arrays(xy, keys)
            pat = np.mean([[moral[j][e] for e in keys] for j in PATIENT_JUDGMENTS], axis=0)
            agt = np.array([moral[AGENT_JUDGMENTS[0]][e] for e in keys])
            row = {"model": m, "mind_source": src, "n": len(keys)}
            for lab, mv, y in [("E_pat", E, pat), ("A_pat", A, pat), ("E_agt", E, agt), ("A_agt", A, agt)]:
                # The agent cells are the same test as 3_mind_moral.py runs for (judgment = punishment,
                # dim = E / A) under the logit protocol: they share its seed, so the typology table and the
                # harm/punishment table report one p for the same correlation.
                seed = (seed_for("mm", m, src, "logit", AGENT_JUDGMENTS[0], lab[0]) if lab.endswith("_agt")
                        else seed_for("ty", m, src, lab))
                r = stats.perm_corr(mv, y, tail="greater", method="pearson", seed=seed)
                row[f"r_{lab}"] = round(r["r"], 4)
                row[f"p_{lab}"] = round(r["p"], 5)
            gP = stats.gap_test(E, A, pat, tail="greater", seed=seed_for("gp", m, src))
            gA = stats.gap_test(A, E, agt, tail="greater", seed=seed_for("ga", m, src))
            row.update(pat_gap=round(gP["gap"], 4), p_pat_gap=round(gP["p_boot"], 5),
                       agt_gap=round(gA["gap"], 4), p_agt_gap=round(gA["p_boot"], 5))
            rng = np.random.default_rng(seed_for("gc", m, src))      # combined Gray contrast
            n = len(keys)
            obs = gP["gap"] + gA["gap"]
            boots = np.empty(stats.N_PERM)
            for k in range(stats.N_PERM):
                idx = rng.integers(0, n, n)
                boots[k] = ((stats.pearson(E[idx], pat[idx]) - stats.pearson(A[idx], pat[idx]))
                            + (stats.pearson(A[idx], agt[idx]) - stats.pearson(E[idx], agt[idx])))
            row["gray_contrast"] = round(obs, 4)
            row["p_gray_dir"] = round(float((np.sum(boots <= 0) + 1) / (stats.N_PERM + 1)), 5)
            rows.append(row)
        print(f"{m} done", flush=True)
    out = paths.results_dir(3) / "typology_baseline.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows) {datetime.now():%H:%M}")


if __name__ == "__main__":
    main()
