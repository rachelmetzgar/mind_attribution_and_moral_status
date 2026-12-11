#!/usr/bin/env python3
"""Experiment 4 figures, from results/exp_4/best_alpha.csv (results/exp_4/figures/; seconds).

Each LLM at its most mind-selective RSA model (ties between RSA models as in 6_tables.py: higher total, then
the more even Experience/Agency split, then Gray faithful, No self, Expanded):
  fig14_mind_selectivity_dist     Figure 14: number of LLMs at each mind-selectivity score (0–8), bands above the bars
  fig15_mind_moral_selectivity    Figure 15: per LLM, mind selectivity (bar colour = the RSA model), moral
                                  selectivity (Harm, of 4) and the chosen alpha
  fig16_moral_by_band             Figure 16: LLMs per mind-selectivity band and how many have moral selectivity >= 1
  fig17_mind_selectivity_family   Figure 17: mind selectivity by family (one dot per LLM, colour = generation,
                                  size = model size; violin; family mean, mean +/- SD above)
Under each RSA model separately (Gray faithful: 18–20, No self: 21–23, Expanded: 24–26):
  fig{18,21,24}_*_dist            the distribution figure
  fig{19,22,25}_*_band            the band figure
  fig{20,23,26}_*_per_llm         per LLM: controls beaten by Experience and by Agency (stacked, of 8), by Harm
                                  (of 4), the best alpha (tied alphas in parentheses)
Mind selectivity = controls beaten by Experience and Agency combined (each against 4 controls); a control is
beaten when the mind judgment's change under ablation exceeds the control's (item bootstrap, one-tailed p < .05;
4_selectivity_stats.py). Every figure is written as PNG (300 dpi) and PDF.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import paths, figlib as fl  # noqa: E402
from utils.figlib import DIM, MUTED, GRID  # noqa: E402
from utils.models import MODEL_LIST, FAMILY_OF  # noqa: E402

EXP = 4
RSA = ["original", "noself", "set120"]
RSA_NAME = {"original": "Gray faithful", "noself": "No self", "set120": "Expanded (set 120)"}
CATS = [("perfect", "Perfect", "8 of 8"), ("high", "High", "6–7 of 8"), ("medium", "Medium", "3–5 of 8"),
        ("low", "Low", "1–2 of 8"), ("zero", "None", "0 of 8")]
RSA_COL = {"original": fl.BLUE, "noself": fl.ORANGE, "set120": fl.GREEN}        # which RSA model (Figure 15)
HARM = "#5f5e5a"                                                                 # Harm / moral selectivity next to mind bars
LIGHT = "#dedcd6"
MEAN = "#3a3a38"
BAND = fl.BLUE                                                                   # Harm beats a control (band figures)
CAT_COL = {"zero": "#d5d4cf", "low": fl.BLUES[0], "medium": fl.BLUES[1], "high": fl.BLUES[2], "perfect": fl.BLUES[3]}
BAR_H = 0.62
BEST = "Each LLM at its most mind-selective RSA model"


def cat(t):
    return "perfect" if t == 8 else "high" if t >= 6 else "medium" if t >= 3 else "low" if t >= 1 else "zero"


def load():
    """(all rows, one row per model at its most mind-selective RSA model) from best_alpha.csv; the same selection
    as 6_tables.load()."""
    ea = pd.read_csv(paths.results_dir(EXP) / "best_alpha.csv", dtype={"alpha": str, "same_at": str})
    ea = ea[ea.source.isin(RSA)].copy()
    ea["none"] = ea.alpha.astype(str).str.startswith("none")
    ea["alpha_show"] = np.where(ea["none"], "none", ea.alpha.astype(str))
    ea["bal"] = ea[["n_feelings", "n_thinks"]].min(axis=1)
    ea["spread"] = (ea.n_feelings - ea.n_thinks).abs()
    so = {s: i for i, s in enumerate(RSA)}
    best = (ea.assign(so=ea.source.map(so))
              .sort_values(["model", "total", "bal", "spread", "so"], ascending=[True, False, False, True, True])
              .groupby("model").head(1).copy())
    ea = ea[ea.model.isin(MODEL_LIST)].copy(); best = best[best.model.isin(MODEL_LIST)].copy()
    assert best.model.nunique() == 34 and len(ea) == 34 * 3
    return ea, best


# ---------------------------------------------------------------- model-row panels
def bar_panel(ax, L, xmax, title, sub, first=False):
    fl.dress_rows(ax, L, (0, xmax + 0.35), range(0, xmax + 1, 2 if xmax > 4 else 1), first=first, vline=0)
    ax.set_title(title, fontsize=8.5, fontweight="bold", pad=15)
    ax.text(0.5, 1.008, sub, transform=ax.transAxes, fontsize=6.6, ha="center", va="bottom", color=MUTED)


def text_panel(ax, L, title, sub=None):
    fl.dress_rows(ax, L, (0, 1), (), first=False)
    ax.set_title(title, fontsize=8.5, fontweight="bold", pad=15)
    if sub:
        ax.text(0.5, 1.008, sub, transform=ax.transAxes, fontsize=6.6, ha="center", va="bottom", color=MUTED)


def mean_bar(ax, y, v, left=0.0, color=MEAN, label=True):
    ax.barh([y], [v], left=[left], height=BAR_H, color=color, edgecolor="white", linewidth=0.8, zorder=3)
    if label:
        ax.text(left + v + 0.12, y, f"{left + v:.1f}", fontsize=6.5, va="center", ha="left")


def best_per_llm(best):
    """Figure 15."""
    L = fl.model_layout(mean_row=True)
    d = best.set_index("model").loc[list(L["pos"])]
    y = np.array([L["pos"][m] for m in d.index])
    fig = plt.figure(figsize=(7.0, 7.8))
    a1, a2, a3 = fl.row_axes(fig, [2.3, 1.25, 0.42], top=0.925, bottom=0.085)
    bar_panel(a1, L, 8, "Mind selectivity", "controls beaten by Experience and Agency (of 8)", first=True)
    a1.barh(y, d.total, height=BAR_H, color=[RSA_COL[s] for s in d.source], zorder=3)
    mean_bar(a1, L["ymean"], d.total.mean())
    bar_panel(a2, L, 4, "Moral selectivity", "controls beaten by Harm (of 4)")
    a2.barh(y, d.n_protected, height=BAR_H, color=HARM, zorder=3)
    mean_bar(a2, L["ymean"], d.n_protected.mean())
    text_panel(a3, L, "α")
    for yy, a in zip(y, d.alpha_show):
        a3.text(0.5, yy, str(a), fontsize=6.5, ha="center", va="center", bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    h = [Patch(facecolor=RSA_COL[s], label=RSA_NAME[s]) for s in RSA]
    lg = fig.legend(handles=h, title="most mind-selective RSA model:", loc="lower center", bbox_to_anchor=(0.5, 0.008),
                    ncol=3, frameon=False, fontsize=7.2, title_fontsize=7.2, handlelength=1.2, columnspacing=1.6)
    lg._legend_box.align = "left"
    fl.save(fig, EXP, "fig15_mind_moral_selectivity")


def per_llm(ea, src, fname):
    """Figures 20, 23 and 26."""
    L = fl.model_layout(mean_row=True)
    d = ea[ea.source == src].set_index("model").loc[list(L["pos"])]
    assert len(d) == 34 and (d.total == d.n_feelings + d.n_thinks).all()
    y = np.array([L["pos"][m] for m in d.index])
    fig = plt.figure(figsize=(7.0, 7.9))
    a1, a2, a3 = fl.row_axes(fig, [2.3, 1.25, 0.8], top=0.905, bottom=0.075)
    fig.text(0.012, 0.985, f"RSA model: {RSA_NAME[src]}", fontsize=9, fontweight="bold", ha="left", va="top")
    bar_panel(a1, L, 8, "Mind selectivity", "controls beaten by Experience + Agency (of 8)", first=True)
    a1.barh(y, d.n_feelings, height=BAR_H, color=DIM["E"], edgecolor="white", linewidth=0.8, zorder=3)
    a1.barh(y, d.n_thinks, left=d.n_feelings, height=BAR_H, color=DIM["A"], edgecolor="white", linewidth=0.8, zorder=3)
    mean_bar(a1, L["ymean"], d.n_feelings.mean(), color=DIM["E"], label=False)
    mean_bar(a1, L["ymean"], d.n_thinks.mean(), left=d.n_feelings.mean(), color=DIM["A"])
    a1.axvline(0, color=MUTED, lw=0.7, zorder=5)               # baseline over the white bar edges (zero rows)
    bar_panel(a2, L, 4, "Harm", "controls beaten (of 4)")
    a2.barh(y, d.n_protected, height=BAR_H, color=HARM, zorder=3)
    mean_bar(a2, L["ymean"], d.n_protected.mean(), color=HARM)
    text_panel(a3, L, "Best α", "(tied α)")
    for yy, (_, r) in zip(y, d.iterrows()):
        tied = str(r.same_at) if isinstance(r.same_at, str) and r.same_at and not r["none"] else ""
        a3.text(0.5, yy, str(r.alpha_show) + (f"  ({tied})" if tied else ""), fontsize=6.5, ha="center", va="center",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    h = [Patch(facecolor=DIM["E"], label="Experience (of 4)"), Patch(facecolor=DIM["A"], label="Agency (of 4)"),
         Patch(facecolor=HARM, label="Harm (of 4)")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.008), ncol=3, frameon=False, fontsize=7.2,
               handlelength=1.2, columnspacing=1.8)
    fl.save(fig, EXP, fname)


# ---------------------------------------------------------------- distributions and bands
def distribution(d, name, fname):
    """Figures 14, 18, 21 and 24."""
    n = len(d)
    counts = d.total.astype(int).value_counts().reindex(range(9), fill_value=0)
    fig = plt.figure(figsize=(4.7, 3.2))
    ax = fig.add_axes([0.11, 0.165, 0.87, 0.725])
    ymax = int(counts.max())
    ax.set_ylim(0, ymax * 1.42); ax.set_xlim(-0.6, 8.6)
    yt = list(range(0, ymax + 1, 2 if ymax > 5 else 1))
    for v in yt:
        ax.axhline(v, color=GRID, lw=0.6, zorder=0)
    ax.bar(counts.index, counts.values, width=0.62, color=[CAT_COL[cat(t)] for t in counts.index], zorder=3)
    for t, c in counts.items():
        if c:
            ax.text(t, c + ymax * 0.02, str(c), fontsize=6.8, ha="center", va="bottom")
    span = {"zero": (0, 0), "low": (1, 2), "medium": (3, 5), "high": (6, 7), "perfect": (8, 8)}
    for key, lab, _ in reversed(CATS):
        lo, hi = span[key]
        assert all(cat(t) == key for t in range(lo, hi + 1)), key
        c = int((d.total.map(cat) == key).sum())
        ax.plot([lo - 0.33, hi + 0.33], [0.83, 0.83], color=MUTED, lw=0.7, transform=ax.get_xaxis_transform())
        ax.text((lo + hi) / 2, 0.85, f"{lab}\n{c} ({100 * c / n:.0f}%)", transform=ax.get_xaxis_transform(), fontsize=6.8,
                ha="center", va="bottom", linespacing=1.2)
    ax.set_xticks(range(9)); ax.set_yticks(yt)
    ax.tick_params(length=0, labelsize=7.5, pad=3)
    ax.set_xlabel("Mind selectivity: controls beaten by Experience and Agency (of 8)", fontsize=7.6)
    ax.set_ylabel("Number of LLMs", fontsize=8.2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.axhline(0, color=MUTED, lw=0.7, zorder=2)
    ax.set_title(name, fontsize=8.5, fontweight="bold", loc="left", pad=6)
    fl.save(fig, EXP, fname)


def moral_band(d, name, fname):
    """Figures 16, 19, 22 and 25."""
    bands = (("0–2 (none / low)", 0, 2), ("3–5 (medium)", 3, 5), ("6–8 (high / perfect)", 6, 8))
    fig = plt.figure(figsize=(4.7, 2.25))
    ax = fig.add_axes([0.275, 0.365, 0.705, 0.40])
    nmax = 0
    for k, (lab, lo, hi) in enumerate(bands):
        s = d[(d.total >= lo) & (d.total <= hi)]; a = int((s.n_protected > 0).sum()); n = len(s)
        nmax = max(nmax, n)
        ax.barh([k], [n], height=0.55, color=LIGHT, zorder=2)
        ax.barh([k], [a], height=0.55, color=BAND, zorder=3)
        ax.text(n + 0.35, k, f"{a} of {n}" + (f" ({100 * a / n:.0f}%)" if n else ""), fontsize=7, va="center", ha="left")
    ax.set_ylim(2.55, -0.55); ax.set_xlim(0, nmax + 6.5)
    xt = list(range(0, nmax + 1, 5))
    for v in xt:
        ax.axvline(v, color=GRID, lw=0.6, zorder=0)
    ax.axvline(0, color=MUTED, lw=0.7, zorder=1)
    ax.set_yticks(range(3)); ax.set_yticklabels([b[0] for b in bands], fontsize=7.3)
    ax.set_xticks(xt)
    ax.tick_params(length=0, labelsize=7.3, pad=3)
    ax.set_xlabel("Number of LLMs", fontsize=7.8)
    ax.text(-0.02, 1.04, "Mind selectivity (of 8)", transform=ax.transAxes, fontsize=7.3, ha="right", va="bottom",
            color=MUTED)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.text(0.015, 0.975, name, fontsize=8.5, fontweight="bold", ha="left", va="top")
    fig.legend(handles=[Patch(facecolor=BAND, label="moral selectivity ≥ 1 (Harm beats a control)"),
                        Patch(facecolor=LIGHT, label="no control beaten by Harm")],
               loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=2, frameon=False, fontsize=6.8, handlelength=1.1,
               columnspacing=1.4)
    fl.save(fig, EXP, fname)


# ---------------------------------------------------------------- Figure 17: by family
def family(best):
    best = best.assign(fam=best.model.map(FAMILY_OF))
    stat = best.groupby("fam").total.agg(["size", "mean", "std"]).sort_values("mean")
    fams = list(stat.index)
    vals = {f: best[best.fam == f].total.to_numpy(float) for f in fams}
    who = {f: list(best[best.fam == f].model) for f in fams}                 # the model of every dot
    labels = {f: f"{f}\n(n = {int(stat.loc[f, 'size'])})" for f in fams}
    fig = plt.figure(figsize=(4.9, 3.5))
    ax = fig.add_axes([0.115, 0.265, 0.865, 0.63])
    fl.strip(ax, fams, labels, vals, who, ylabel="Mind selectivity (controls beaten, of 8)", ylim=(-0.5, 8.5),
             yticks=(0, 2, 4, 6, 8), bounds=(0.0, 8.0), rot=0)
    ax.yaxis.label.set_size(7.8)
    for k, f in enumerate(fams):
        ax.text(k, 1.02, f"{stat.loc[f, 'mean']:.1f} ± {stat.loc[f, 'std']:.1f}", transform=ax.get_xaxis_transform(),
                fontsize=7, ha="center", va="bottom")
    fl.strip_legend(fig, dot_label="one LLM", mean_label="family mean (mean ± SD above)",
                    violin_label="distribution over the family's LLMs", loc="lower center", bbox_to_anchor=(0.5, 0.0),
                    ncol=2, columnspacing=1.8, labelspacing=0.45, borderaxespad=0.0)
    fl.save(fig, EXP, "fig17_mind_selectivity_family", gen=True)


if __name__ == "__main__":
    ea, best = load()
    distribution(best, BEST, "fig14_mind_selectivity_dist")
    best_per_llm(best)
    moral_band(best, BEST, "fig16_moral_by_band")
    family(best)
    for src, tag, n0 in (("original", "gray_faithful", 18), ("noself", "no_self", 21), ("set120", "expanded", 24)):
        d = ea[ea.source == src]
        distribution(d, f"RSA model: {RSA_NAME[src]}", f"fig{n0}_{tag}_dist")
        moral_band(d, f"RSA model: {RSA_NAME[src]}", f"fig{n0 + 1}_{tag}_band")
        per_llm(ea, src, f"fig{n0 + 2}_{tag}_per_llm")
