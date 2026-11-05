#!/usr/bin/env python3
"""Experiment 4: does ablating the mind subspace disrupt the mind judgments more than the controls?

One cell = (model, RSA model, α, mind task ∈ {feelings, thinks, protected}, control ∈ {expensive,
large, spicy, loud}). Per cell: D_mind and D_ctrl = RMSE(ablated, clean) / SD(clean) over the 10
items of each judgment; delta = D_mind − D_ctrl; p_sel from an item bootstrap (the 10 entities and
the 10 control items resampled with replacement, 10,000 draws, seed 0 per model, one-tailed
p = P(delta* <= 0)); sel_sig = delta > 0 and p_sel < .05 ("the mind judgment beats the control").
Collapse, off-scale and entropy flags are descriptive only.

Usage:   python 4_selectivity_stats.py [--nboot 10000] [--models m1 m2 ...]   (CPU, ~10 min)
Output:  results/exp_4/selectivity_stats.csv
"""
import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import paths, data  # noqa: E402
from utils.models import MODEL_LIST  # noqa: E402
from exp4_ablations.selectivity_metric import disruption, collapsed  # noqa: E402

SOURCES = ("original", "noself", "set120")
NB = 10000


def _rd(x, n=3):
    return round(float(x), n) if (x is not None and np.isfinite(x)) else ""


def boot_idx(rng, n, B):
    return rng.integers(0, n, size=(B, n))


def D_boot(a, c, idx):
    """D over bootstrap index rows: (B,), NaN where SD(c*) ~ 0."""
    A = a[idx]; C = c[idx]
    sd = C.std(axis=1)
    rm = np.sqrt(np.mean((A - C) ** 2, axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        out = rm / sd
    out[sd < 1e-6] = np.nan
    return out


def read(model, name):
    z = data.readout(model, name)
    if "mind_expected" not in z.files:
        return None
    return dict(mind=z["mind_expected"].astype(float), ctl=z["ctl_expected"].astype(float),
                mind_off=z["mind_off"].astype(float), ctl_off=z["ctl_off"].astype(float),
                mind_ent=z["mind_entropy"].astype(float), ctl_ent=z["ctl_entropy"].astype(float),
                mind_tasks=[str(x) for x in z["mind_tasks"]], ctl_tasks=[str(x) for x in z["ctl_tasks"]],
                layer=(int(z["layer"]) if "layer" in z.files else ""))


def model_rows(m, nboot, seed=0):
    names = data.list_readouts(m)
    if "clean" not in names:
        return []
    clean = read(m, "clean")
    rng = np.random.default_rng(seed)                   # the index draws come before any readout is used
    nE = clean["mind"].shape[1]; nI = clean["ctl"].shape[1]
    iE = boot_idx(rng, nE, nboot); iI = boot_idx(rng, nI, nboot)
    files = {}
    for nm in names:
        mm = re.fullmatch(r"(?P<src>[a-z0-9]+)_a(?P<a>[0-9.]+)", nm)
        if mm and mm["src"] in SOURCES:
            files[(mm["src"], float(mm["a"]))] = nm
    rows = []
    for (src, a), nm in sorted(files.items()):
        abl = read(m, nm)
        if abl is None:
            continue
        for i, task in enumerate(clean["mind_tasks"]):
            cm, am = clean["mind"][i], abl["mind"][i]
            Dm = disruption(am, cm); Dm_b = D_boot(am, cm, iE)
            for j, ck in enumerate(clean["ctl_tasks"]):
                cc, ac = clean["ctl"][j], abl["ctl"][j]
                Dc = disruption(ac, cc); Dc_b = D_boot(ac, cc, iI)
                delta = Dm - Dc if (np.isfinite(Dm) and np.isfinite(Dc)) else np.nan
                db = Dm_b - Dc_b; db = db[np.isfinite(db)]
                p_sel = float((db <= 0).mean()) if len(db) > 100 else np.nan
                sel_sig = bool(np.isfinite(p_sel) and p_sel < .05 and np.isfinite(delta) and delta > 0)
                rows.append(dict(model=m, source=src, alpha=a, mind_task=task, control=ck,
                                 D_mind=_rd(Dm), D_ctrl=_rd(Dc), delta=_rd(delta), p_sel=_rd(p_sel, 4),
                                 sel_sig=str(sel_sig),
                                 collapse_mind=str(collapsed(am, cm)), collapse_ctrl=str(collapsed(ac, cc)),
                                 off_mind=_rd(np.nanmean(abl["mind_off"][i])), off_ctrl=_rd(np.nanmean(abl["ctl_off"][j])),
                                 entropy_mind=_rd(np.nanmean(abl["mind_ent"][i]), 2),
                                 entropy_ctrl=_rd(np.nanmean(abl["ctl_ent"][j]), 2), layer=abl["layer"]))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nboot", type=int, default=NB)
    ap.add_argument("--models", nargs="*", default=None)
    a = ap.parse_args()
    rows = []
    for m in (a.models or MODEL_LIST):
        r = model_rows(m, a.nboot); rows += r
        if r:
            print(f"  {m}: {len(r)} cells, {sum(x['sel_sig'] == 'True' for x in r)} with the mind judgment beating the control",
                  flush=True)
    if not rows:
        print("no readouts found in data/exp_4"); return
    out = paths.results_dir(4) / "selectivity_stats.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"wrote {out} ({len(rows)} cells)")


if __name__ == "__main__":
    main()
