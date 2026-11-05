#!/usr/bin/env python3
"""Experiment 1: axis alignment and Procrustes similarity to the human mind map.

Per model and protocol (logit, generation), over the entities retained by the validity rules
(utils.coords):
  A. Axis alignment 2 x 2: Pearson r between each model axis (E_m, A_m) and each human axis
     (E_h, A_h), each cell tested one-tailed (r > 0) by 10,000 entity-label permutations; and
     the axis-selectivity gaps that hold the model axis fixed and compare its alignment with
     the matching vs the cross human axis (gap_E = r(E_m,E_h) − r(E_m,A_h); gap_A = r(A_m,A_h) −
     r(A_m,E_h)), tested one-tailed (gap > 0) by a 10,000-sample entity bootstrap (p = proportion
     of resampled gaps <= 0).
  B. Procrustes: orthogonal Procrustes of the centred (E, A) model configuration onto the human
     one with the optimal uniform scale; residual = SSE / human centred sum of squares; rotation
     in degrees; one-tailed p from 10,000 human-label permutations re-solving each time
     (p = proportion of permuted residuals <= observed).

Seeds are md5 hashes of a label string per (statistic, model, protocol, stimulus set, cell), so
every p-value is reproducible run to run and independent of the order of computation.

Output: results/exp_1/axis_alignment.csv, results/exp_1/procrustes.csv       (CPU, ~1 h)
"""
import csv
import hashlib
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.linalg import orthogonal_procrustes

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import paths, stats, coords  # noqa: E402
from utils.models import MODEL_LIST  # noqa: E402

PROTOCOLS = {"logit": coords.model_logit_coords, "generation": coords.model_generation_coords}
SET = "original"            # stimulus-set token of the seed labels (the verbatim Gray descriptions)
BASE_SEED = 20260916


def seed_for(*parts):
    h = hashlib.md5("|".join(str(p) for p in parts).encode()).hexdigest()
    return BASE_SEED + int(h[:8], 16) % 1_000_000


def procrustes_test(M, H, n_perm=stats.N_PERM, seed=0):
    """M, H: (n, 2) model and human configurations -> residual, rotation (deg), scale, one-tailed p."""
    def solve(Mc, Hc):
        R, sc = orthogonal_procrustes(Mc, Hc)
        s_opt = sc / (np.linalg.norm(Mc) ** 2)
        resid = np.linalg.norm(s_opt * Mc @ R - Hc) ** 2 / (np.linalg.norm(Hc) ** 2)
        return R, s_opt, resid
    Mc = M - M.mean(0)
    Hc = H - H.mean(0)
    R, s, resid = solve(Mc, Hc)
    rot_deg = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
    rng = np.random.default_rng(seed)
    n = len(H)
    null = np.empty(n_perm)
    for k in range(n_perm):
        Hp = Hc[rng.permutation(n)]
        null[k] = solve(Mc, Hp)[2]
    p = float((np.sum(null <= resid) + 1) / (n_perm + 1))
    return {"residual": float(resid), "rotation_deg": rot_deg, "scale": float(s), "p": p}


def main():
    out = paths.results_dir(1)
    human = coords.human_coords()
    axis_rows, proc_rows = [], []
    for m in MODEL_LIST:
        for proto, loader in PROTOCOLS.items():
            try:
                xy = loader(m)
            except FileNotFoundError:
                continue
            keys, mE, mA = coords.as_arrays(xy)
            _, hE, hA = coords.as_arrays(human, keys)
            if len(keys) < 8:
                continue
            # A. axis 2 x 2 (every cell one-tailed, r > 0) + axis-selectivity gaps
            ax = {"model": m, "protocol": proto, "n": len(keys)}
            for ml, mv in [("E", mE), ("A", mA)]:
                for hl, hv in [("E", hE), ("A", hA)]:
                    r = stats.perm_corr(mv, hv, tail="greater", method="pearson",
                                        seed=seed_for("ax", m, proto, SET, ml, hl))
                    ax[f"r_{ml}{hl}"] = round(r["r"], 4)
                    ax[f"p_{ml}{hl}"] = round(r["p"], 5)
            gE = stats.gap_test(hE, hA, mE, tail="greater", seed=seed_for("gE2", m, proto, SET))
            gA = stats.gap_test(hA, hE, mA, tail="greater", seed=seed_for("gA2", m, proto, SET))
            ax.update(gap_E=round(gE["gap"], 4), gap_E_p_boot=round(gE["p_boot"], 5),
                      gap_A=round(gA["gap"], 4), gap_A_p_boot=round(gA["p_boot"], 5))
            axis_rows.append(ax)
            # B. Procrustes
            pr = procrustes_test(np.stack([mE, mA], 1), np.stack([hE, hA], 1), seed=seed_for("pr", m, proto, SET))
            proc_rows.append({"model": m, "protocol": proto, "n": len(keys), **{k: round(v, 5) for k, v in pr.items()}})
            print(f"{m} {proto}: r_EE={ax['r_EE']:+.2f} r_AA={ax['r_AA']:+.2f} proc_resid={pr['residual']:.3f}", flush=True)
    for name, rows in [("axis_alignment.csv", axis_rows), ("procrustes.csv", proc_rows)]:
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        print("wrote", out / name)
    print(f"DONE {datetime.now():%H:%M}")


if __name__ == "__main__":
    main()
