#!/usr/bin/env python3
"""Experiment 2 table (exp2_rsa) and prose statistics, from results/exp_2/rsa_results.json + rsa_flat.csv.

Output: results/exp_2/tables/exp2_rsa.csv, captions.json, numbers.json   (seconds)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import paths, tables as tb  # noqa: E402
from utils.tables import Cell, cell, fnum, fp, rcell, short, write_table, write_captions, Numbers, STARS_NOTE, BIT, GREEN  # noqa: E402

EXP = 2
N = Numbers(EXP)
MODELS = tb.MODELS
CELL = "verbatim|period|raw|human|{v}"


def exp2_rsa():
    F = pd.read_csv(paths.results_dir(EXP) / "rsa_flat.csv")
    F = F[(F.set == "verbatim") & (F.position == "period") & (F.centering == "raw") & (F.reference == "human")]
    J = json.load(open(paths.results_dir(EXP) / "rsa_results.json"))["models"]
    rows = []
    for m in MODELS:
        r = [short(m)]
        for v in ("combined", "experience", "agency"):
            c = J[m]["cells"][CELL.format(v=v)]
            p_peak = c["p_perm"][c["peak_layer"]]
            nsig = int(np.nansum(np.array(c["p_perm"], float) < .05))
            r += [rcell(c["peak_rho"], p_peak, color_if_sig=GREEN, stacked=False),
                  f"{c['peak_layer']}/{c['n_layers'] - 1}", str(nsig),
                  cell(fp(c["p_cluster"]), GREEN if c["p_cluster"] < .05 else None)]
        rows.append(r)
    rows.append(["__mid__"])
    avg = ["Mean (34)"]
    for v in ("combined", "experience", "agency"):
        s = F[F.variant == v]
        avg += [fnum(s.peak_rho.mean(), 2, True), f"{s.peak_layer.mean():.0f}", f"{s.n_sig_unc.mean():.1f}", ""]
    rows.append(avg)
    write_table("exp2_rsa",
                "Layer-wise representational similarity between each model's internal entity geometry and the human "
                "mind-perception geometry (\"Think about {entity}.\" prompts, sentence-final token, raw activations, 13 "
                "entities). For each reference RDM (Combined, Experience-only, Agency-only): the peak Spearman ρ across "
                "layers with its one-tailed permutation test (10,000 entity-label permutations; " + STARS_NOTE + "; shaded "
                "*p* < .05), the peak layer / number of layers, the number of layers significant at *p* < .05, and the "
                "cluster-mass *p* of the largest run of adjacent significant layers (shaded *p* < .05). Last row = mean "
                "over models. " + BIT,
                [["Model", Cell("Combined", span=4), Cell("Experience", span=4), Cell("Agency", span=4)],
                 [""] + ["peak ρ", "layer", "*n*_{sig}", "*p*_{clu}"] * 3],
                rows, "l" + "rccr" * 3, widths=[2.4] + [0.9, 0.8, 0.6, 0.9] * 3, family_groups=MODELS + [None, None], size=14, exp=EXP)
    for v, key in [("combined", "C"), ("experience", "E"), ("agency", "A")]:
        s = F[F.variant == v]
        peak_sig = sum(1 for m in MODELS
                       if J[m]["cells"][CELL.format(v=v)]["p_perm"][J[m]["cells"][CELL.format(v=v)]["peak_layer"]] < .05)
        N(f"rsaPeakSig{key}", peak_sig); N(f"rsaClusterSig{key}", int((s.p_cluster < .05).sum()))
        N(f"rsaAnySig{key}", int((s.n_sig_unc > 0).sum()))
        N(f"rsaMedianPeakRho{key}", fnum(s.peak_rho.median(), 2, True)); N(f"rsaMeanPeakRho{key}", fnum(s.peak_rho.mean(), 2, True))
        N(f"rsaRangePeakRho{key}", f"{fnum(s.peak_rho.min(), 2, True)} to {fnum(s.peak_rho.max(), 2, True)}")
        N(f"rsaMedianNsig{key}", int(s.n_sig_unc.median())); N(f"rsaMeanNsig{key}", f"{s.n_sig_unc.mean():.1f}")
        depth = (s.peak_layer / (s.n_layers - 1))
        N(f"rsaMedianPeakDepth{key}", f"{100 * depth.median():.0f}%"); N(f"rsaMeanPeakDepth{key}", f"{100 * depth.mean():.0f}%")
    return F


def main():
    exp2_rsa()
    N.write()
    write_captions(EXP)
    print(f"wrote {len(tb.CAPTIONS[EXP])} table + captions.json + numbers.json ({len(N.items)} values) -> results/exp_2/tables")


if __name__ == "__main__":
    main()
