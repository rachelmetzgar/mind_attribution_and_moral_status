#!/usr/bin/env python3
"""Experiment 2 figures: layer-wise RSA against the human reference (verbatim prompts, period token,
raw activations), from results/exp_2/rsa_results.json.

  fig_neural_rsa_combined   Figure 3: Combined RDM; one row per model generation, columns = size class
  figS_neural_rsa_EA        supplement: Experience-only and Agency-only RDMs, 34 models x 2 panels
Bars: dark = p < .01, light = p < .05, grey = n.s.; annotation = peak rho (layer), significant layers /
layers, cluster-mass p. Output: results/exp_2/figures/   (seconds)
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import paths, models  # noqa: E402

OUT = paths.figures_dir(2)
CELL = "verbatim|period|raw|human|{v}"
COL = {"combined": ("#5b2c83", "#c8b2dc"), "experience": ("#1f5fa8", "#b7cde8"), "agency": ("#b2182b", "#f1b6ba")}


def panel(ax, c, variant, label=None, annotate=True, compact=True):
    rho = np.array(c["rhos"], float); p = np.array(c["p_perm"], float)
    L = np.arange(len(rho))
    dark, light = COL[variant]
    colors = [dark if (np.isfinite(pp) and pp < .01) else light if (np.isfinite(pp) and pp < .05) else "0.78" for pp in p]
    ax.bar(L, np.nan_to_num(rho), color=colors, width=0.85, linewidth=0)
    ax.axhline(0, color="k", lw=0.4)
    ax.set_ylim(-0.25, 0.55); ax.set_xlim(-0.5, len(rho) - 0.5)
    ax.set_yticks([0, 0.25, 0.5]); ax.tick_params(labelsize=4.5 if compact else 5, length=1.5, pad=1)
    ax.set_xticks([0, len(rho) - 1]); ax.set_xticklabels(["0", str(len(rho) - 1)])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ax.spines.values():
        s.set_linewidth(0.5)
    if label:
        ax.set_title(label, fontsize=5.5 if compact else 6, pad=1.5)
    if annotate:
        nsig = int(np.nansum(p < .05))
        pc = c["p_cluster"]
        if compact:
            txt = (f"$\\rho$={c['peak_rho']:+.2f} (L{c['peak_layer']})  {nsig}/{c['n_layers'] - 1} sig  "
                   f"$p_{{\\rm clu}}$={pc:.3f}").replace("=0.", "=.")
            ax.text(0.98, 0.95, txt, transform=ax.transAxes, ha="right", va="top", fontsize=4, linespacing=1.1)
        else:
            txt = (f"$\\rho$={c['peak_rho']:+.2f} (L{c['peak_layer']})\n{nsig}/{c['n_layers'] - 1} sig"
                   f"\n$p_{{\\rm clu}}$={pc:.3f}").replace("=0.", "=.")
            ax.text(0.98, 0.95, txt, transform=ax.transAxes, ha="right", va="top", fontsize=4.2, linespacing=1.1)


def combined_grid(D):
    cols, G = models.gen_size_grid()
    nrow = len(G)
    fig, axes = plt.subplots(nrow, 4, figsize=(7.0, 9.2))
    for i, (lab, mods) in enumerate(G):
        for j in range(4):
            ax = axes[i, j]
            if i == 0:
                ax.annotate(cols[j], (0.5, 1.45), xycoords="axes fraction", ha="center", va="bottom", fontsize=6.5,
                            fontweight="bold")
            m = mods[j]
            if m is None:
                ax.set_xticks([]); ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_visible(False)
            else:
                panel(ax, D[m]["cells"][CELL.format(v="combined")], "combined",
                      label=models.short(m).replace(" (4-bit)", "$^{\\dagger}$"))
                if j:
                    ax.set_yticklabels([])
            if j == 0:
                ax.set_ylabel(lab, fontsize=6.5, fontweight="bold", labelpad=3)
    fig.supxlabel("layer (columns: model size class; rows: model generation)", fontsize=7.5, y=0.004)
    fig.supylabel("Spearman $\\rho$ (model RDM vs human Combined RDM)", fontsize=7.5, x=0.005)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.95, bottom=0.04, hspace=0.75, wspace=0.12)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_neural_rsa_combined.{ext}", dpi=300)
    plt.close(fig)


def ea_supplement(D):
    mods = models.MODEL_LIST
    fig, axes = plt.subplots(17, 4, figsize=(7.2, 13.5))
    for k, m in enumerate(mods):
        r, cpair = divmod(k, 2)
        for j, v in enumerate(("experience", "agency")):
            ax = axes[r, cpair * 2 + j]
            panel(ax, D[m]["cells"][CELL.format(v=v)], v, label=f"{models.short(m)} -- {v.capitalize()}", compact=False)
            if (cpair * 2 + j) % 4:
                ax.set_yticklabels([])
    fig.supxlabel("layer", fontsize=8, y=0.004); fig.supylabel("Spearman $\\rho$", fontsize=8, x=0.005)
    fig.tight_layout(h_pad=0.4, w_pad=0.3, rect=(0.015, 0.01, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"figS_neural_rsa_EA.{ext}", dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    D = json.load(open(paths.results_dir(2) / "rsa_results.json"))["models"]
    combined_grid(D)
    ea_supplement(D)
    print("wrote fig_neural_rsa_combined, figS_neural_rsa_EA ->", OUT)
