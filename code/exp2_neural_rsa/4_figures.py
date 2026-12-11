#!/usr/bin/env python3
"""Experiment 2 figures: the layer-wise RSA of every model against the human reference (verbatim prompts,
sentence-final period token, raw activations; results/exp_2/rsa_results.json).

  fig08_neural_rsa_a   Figure 8A: human Combined RDM
  fig08_neural_rsa_b   Figure 8B: human Experience-only RDM
  fig08_neural_rsa_c   Figure 8C: human Agency-only RDM
One panel per model (rows = families, panels by generation then size); bars = Spearman rho per layer, dark blue
p < .01, light blue p < .05, grey n.s. (one-tailed permutation test, 10,000 entity-label permutations);
annotation = peak rho (layer) and significant layers / layers. Output: results/exp_2/figures/ (seconds).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import paths, figlib as fl  # noqa: E402
from utils.models import MODEL_LIST, FAMILY_OF, FAMILIES, MODEL_RANK, short  # noqa: E402

EXP = 2
CELL = "verbatim|period|raw|human|{v}"
DARK, LIGHT, NS = fl.BLUE, fl.tint(fl.BLUE, 0.55), "0.78"      # p < .01, p < .05, n.s.
BLOCKS = [("A", "combined", "Combined RDM"), ("B", "experience", "Experience-only RDM"),
          ("C", "agency", "Agency-only RDM")]


def panel(ax, c, label=None):
    rho = np.array(c["rhos"], float); p = np.array(c["p_perm"], float)
    L = np.arange(len(rho))
    colors = [DARK if (np.isfinite(pp) and pp < .01) else LIGHT if (np.isfinite(pp) and pp < .05) else NS for pp in p]
    ax.bar(L, np.nan_to_num(rho), color=colors, width=0.85, linewidth=0)
    ax.axhline(0, color="k", lw=0.4)
    ax.set_ylim(-0.25, 0.68); ax.set_xlim(-0.5, len(rho) - 0.5)
    ax.set_yticks([0, 0.25, 0.5]); ax.tick_params(labelsize=4.5, length=1.5, pad=1)
    ax.set_xticks([0, len(rho) - 1]); ax.set_xticklabels(["0", str(len(rho) - 1)])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ax.spines.values():
        s.set_linewidth(0.5)
    if label:
        ax.set_title(label, fontsize=5.2, pad=1.5)
    nsig = int(np.nansum(p < .05))
    ax.text(0.98, 0.97, f"$\\rho$={c['peak_rho']:+.2f} (L{c['peak_layer']})\n{nsig}/{c['n_layers'] - 1} sig",
            transform=ax.transAxes, ha="right", va="top", fontsize=4.0, linespacing=1.1)


def family_rows():
    """{family: its models in table order, i.e. generation (oldest -> newest), then size}."""
    return {fam: sorted([m for m in MODEL_LIST if FAMILY_OF[m] == fam], key=lambda m: MODEL_RANK[m]) for fam in FAMILIES}


def block(D, letter, variant, name):
    rows = family_rows()
    nrow, ncol = len(rows), max(len(v) for v in rows.values())
    assert ncol == 7, ncol                                   # LLaMA and Qwen have 7 models each
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.0, 4.55))
    for i, (fam, models) in enumerate(rows.items()):
        for j in range(ncol):
            ax = axes[i, j]
            if j >= len(models):
                ax.axis("off"); continue
            m = models[j]
            panel(ax, D[m]["cells"][CELL.format(v=variant)], label=short(m).replace(" (4-bit)", "$^{\\dagger}$"))
            if j:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(fam, fontsize=7, fontweight="bold", labelpad=3)
    fig.text(0.004, 0.992, letter, fontsize=13, fontweight="bold", ha="left", va="top")
    fig.text(0.04, 0.988, f"human {name}", fontsize=8.5, ha="left", va="top")
    # plain fig.text labels: supxlabel/supylabel make tight_layout reserve the label band twice
    fig.text(0.5, 0.006, "layer", fontsize=7.5, ha="center", va="bottom")
    fig.text(0.004, 0.5, "Spearman $\\rho$ (model RDM vs human RDM)", fontsize=7.5, rotation=90, ha="left", va="center")
    fig.tight_layout(h_pad=0.35, w_pad=0.25, rect=(0.03, 0.035, 1, 0.962))
    fl.save(fig, EXP, f"fig08_neural_rsa_{letter.lower()}")


if __name__ == "__main__":
    D = json.load(open(paths.results_dir(EXP) / "rsa_results.json"))["models"]
    for letter, variant, name in BLOCKS:
        block(D, letter, variant, name)
