#!/usr/bin/env python3
"""Experiment 3 figures (results/exp_3/figures/; CPU, seconds).

  fig09_exp3_refusal        Figure 9: generation-protocol refusal in the moral survey by entity (A) and by judgment
                            (B); one dot per model (colour = generation, size = model size), violin, mean, 50 % line
  fig10_mind_moral_overall  Figure 10: per model and moral composite, Pearson r of the composite with the human
                            Combined mind score (blue) and with the model's own Combined mind score (orange)
  fig11_moral_typology      Figure 11: r of the model's Experience (blue) and Agency (orange) with the moral-patient
                            and the moral-agent composite; the line joining them is the gap, dark when significant
                            in the predicted direction
  fig12_harm_punishment     Figure 12: the same for the harm and punishment judgments, Gray's human values on top;
                            dark line = the model shows the human ordering
  fig13_moral_standing      Figure 13: every model's moral-patient, moral-agent and affective score per entity,
                            model x entity heat map

In the model-row figures a filled marker is p < .05 (one-tailed permutation test), an open one is not.
Inputs: results/exp_3/{moral_refusal_per_entity, moral_refusal_per_judgment, moral_composite, typology_baseline,
mind_moral}.csv (logit protocol, model mind map unless stated) and, for Figure 13, the logit moral ratings of
data/exp_3 through common.load_moral. Every figure is written as PNG (300 dpi) and PDF.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import coords, figlib as fl  # noqa: E402
from utils.figlib import DIM, INK, MUTED, ENTS  # noqa: E402
from utils.models import MODEL_LIST, ENT_LAB, JUDG_LAB  # noqa: E402
from exp3_moral_behavior.common import load_moral  # noqa: E402
from exp3_moral_behavior.stimuli import PATIENT_JUDGMENTS  # noqa: E402

EXP = 3
GRAY_R = {("E", "harm"): 0.85, ("A", "harm"): 0.26, ("E", "punishment"): 0.22, ("A", "punishment"): 0.82}   # Gray et al. (2007)
COMP = [("all", "All six judgments"), ("patient", "Patient"), ("agent", "Agent (punishment)"), ("affective", "Affective (liking)")]
R_TICKS = (-1, -0.5, 0, 0.5, 1)
R_LABS = ["−1", "−.5", "0", ".5", "1"]


# ---------------------------------------------------------------- Figure 9: refusal
def refusal():
    PE, PJ = fl.rd(EXP, "moral_refusal_per_entity.csv"), fl.rd(EXP, "moral_refusal_per_judgment.csv")
    models = list(dict.fromkeys(PE.model))
    assert len(models) == 34 and len(PE) == 34 * 13 and len(PJ) == 34 * 6
    we = PE.pivot(index="model", columns="entity", values="gen_unparsed_pct").loc[models]
    wj = PJ.pivot(index="model", columns="judgment", values="gen_unparsed_pct").loc[models]
    ent = {e: we[e].to_numpy(float) for e in ENTS}
    jud = {j: wj[j].to_numpy(float) for j in JUDG_LAB}
    by_mean = lambda d, keys: sorted(keys, key=lambda k: -d[k].mean())      # noqa: E731
    ents, juds = by_mean(ent, ENTS), by_mean(jud, list(JUDG_LAB))
    fig = plt.figure(figsize=(7.0, 3.8))
    axA = fig.add_axes([0.085, 0.29, 0.575, 0.635])
    axB = fig.add_axes([0.715, 0.29, 0.27, 0.635])
    fl.strip(axA, ents, ENT_LAB, ent, models, hline=50.0)
    fl.strip(axB, juds, JUDG_LAB, jud, models, ylabel=None, hline=50.0)
    axB.set_yticklabels([])
    fl.strip_legend(fig, loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=4, columnspacing=1.6, borderaxespad=0.0,
                    line_label="50% refusal")
    for ax, letter in ((axA, "A"), (axB, "B")):
        ax.text(0.0, 1.03, letter, transform=ax.transAxes, fontsize=12, fontweight="bold", ha="left", va="bottom")
    fl.save(fig, EXP, "fig09_exp3_refusal", gen=True)


# ---------------------------------------------------------------- Figure 10: mind maps and moral composites
def mind_moral_overall():
    C = fl.rd(EXP, "moral_composite.csv", protocol="logit")
    L = fl.model_layout(mean_row=True)
    fig = plt.figure(figsize=(7.0, 7.9))
    axes = fl.row_axes(fig, [1, 1, 1, 1], top=0.905, bottom=0.125)
    for k, (comp, lab) in enumerate(COMP):
        ax = axes[k]
        dh = C[(C.mind_source == "human") & (C.dim == "C") & (C.composite == comp)].set_index("model").loc[list(L["pos"])]
        dm = C[(C.mind_source == "model") & (C.dim == "C") & (C.composite == comp)].set_index("model").loc[list(L["pos"])]
        assert len(dh) == len(dm) == 34
        y = np.array([L["pos"][m] for m in dh.index])
        fl.dress_rows(ax, L, (-1.08, 1.08), R_TICKS, first=(k == 0), vline=0, xticklabels=R_LABS)
        ax.set_title(lab, fontsize=8.2, fontweight="bold", pad=27)
        nh, nm = int((dh.p < .05).sum()), int((dm.p < .05).sum())
        mh, mm = float(dh.r.mean()), float(dm.r.mean())
        # one short line per map, in the map's colour (the legend names them), placed in points above the panel
        for dy, txt, col in ((13, f"{nh} of 34 sig., mean r {mh:+.2f}", fl.BLUE), (3, f"{nm} of 34 sig., mean r {mm:+.2f}", fl.ORANGE)):
            ax.annotate(txt, (0.5, 1.0), xytext=(0, dy), xycoords="axes fraction", textcoords="offset points",
                        fontsize=6.0, ha="center", va="bottom", color=col)
        ax.hlines(y, np.minimum(dh.r, dm.r), np.maximum(dh.r, dm.r), color="0.72", lw=1.0, zorder=2)
        fl.sig_dots(ax, dh.r, y, dh.p, fl.BLUE, zorder=4)
        fl.sig_dots(ax, dm.r, y, dm.p, fl.ORANGE, zorder=4)
        ax.hlines([L["ymean"]], min(mh, mm), max(mh, mm), color="0.72", lw=1.0, zorder=2)
        for v, col in ((mh, fl.BLUE), (mm, fl.ORANGE)):
            ax.scatter([v], [L["ymean"]], marker="D", s=24, facecolor=col, edgecolor=col, zorder=4, clip_on=False)
    fig.text(0.59, 0.072, "Pearson r between a Combined mind score and the model's moral composite (13 entities)",
             fontsize=7.5, ha="center", va="center")
    h = [Line2D([], [], marker="o", ls="", ms=4.8, mfc=fl.BLUE, mec=fl.BLUE, label="human Combined mind score (Gray et al. 2007)"),
         Line2D([], [], marker="o", ls="", ms=4.8, mfc=fl.ORANGE, mec=fl.ORANGE, label="the model's own Combined mind score (Exp. 1)"),
         Line2D([], [], marker="o", ls="", ms=4.8, mfc="white", mec=MUTED, mew=0.9, label="open: r not significant (permutation test)"),
         Line2D([], [], marker="D", ls="", ms=4.6, mfc=MUTED, mec=MUTED, label="mean of the 34 models")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.006), ncol=2, frameon=False, fontsize=7.0,
               handletextpad=0.4, columnspacing=1.6, labelspacing=0.5)
    fl.save(fig, EXP, "fig10_mind_moral_overall")


# ---------------------------------------------------------------- Figures 11 and 12: Experience against Agency
def dumbbell(ax, rows, rE, rA, pE, pA, dark):
    """One row per model: Experience (blue) and Agency (orange) correlations joined by a line (dark where `dark`)."""
    y = np.asarray(rows, float); rE, rA = np.asarray(rE, float), np.asarray(rA, float); dark = np.asarray(dark, bool)
    lo, hi = np.minimum(rE, rA), np.maximum(rE, rA)
    ax.hlines(y[~dark], lo[~dark], hi[~dark], color="0.72", lw=1.0, zorder=2)
    ax.hlines(y[dark], lo[dark], hi[dark], color=INK, lw=1.5, zorder=2)
    fl.sig_dots(ax, rE, y, pE, DIM["E"], zorder=4)
    fl.sig_dots(ax, rA, y, pA, DIM["A"], zorder=4)


def mean_dumbbell(ax, y, mE, mA):
    ax.hlines([y], min(mE, mA), max(mE, mA), color="0.72", lw=1.0, zorder=2)
    for v, d in ((mE, "E"), (mA, "A")):
        ax.scatter([v], [y], marker="D", s=24, facecolor=DIM[d], edgecolor=DIM[d], zorder=4, clip_on=False)


def note(ax, line1, line2):
    ax.text(0.5, 1.008, line1 + "\n" + line2, transform=ax.transAxes, fontsize=6.6, ha="center", va="bottom",
            color=MUTED, linespacing=1.25)


def ea_legend(fig, dark_label, light_label, extra=()):
    h = [Line2D([], [], marker="o", ls="", ms=4.8, mfc=DIM["E"], mec=DIM["E"], label="r with the model's Experience"),
         Line2D([], [], marker="o", ls="", ms=4.8, mfc=DIM["A"], mec=DIM["A"], label="r with the model's Agency"),
         Line2D([], [], marker="o", ls="", ms=4.8, mfc="white", mec=MUTED, mew=0.9, label="open: r not significant (p ≥ .05)"),
         Line2D([], [], color=INK, lw=1.5, label=dark_label),
         Line2D([], [], color="0.72", lw=1.0, label=light_label)] + list(extra)
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.004), ncol=3, frameon=False, fontsize=6.9,
               handletextpad=0.5, columnspacing=1.5, labelspacing=0.35)


def typology():
    T = fl.rd(EXP, "typology_baseline.csv", mind_source="model")
    assert len(T) == 34
    L = fl.model_layout(mean_row=True)
    y = T.model.map(L["pos"]).to_numpy()
    fig = plt.figure(figsize=(7.0, 7.9))
    axes = fl.row_axes(fig, [1, 1], top=0.915, bottom=0.125, gap=0.03)
    spec = [("Moral patient", "pat", "predicted: Experience > Agency"),
            ("Moral agent (punishment)", "agt", "predicted: Agency > Experience")]
    for k, (title, key, pred) in enumerate(spec):
        ax = axes[k]
        fl.dress_rows(ax, L, (-1.08, 1.08), R_TICKS, first=(k == 0), vline=0, xticklabels=R_LABS, xlabel="Pearson r (13 entities)")
        ax.set_title(title, fontsize=8.5, fontweight="bold", pad=24)
        pg = T[f"p_{key}_gap"]
        note(ax, pred, f"gap significant in {int((pg < .05).sum())} of 34 models")
        dumbbell(ax, y, T[f"r_E_{key}"], T[f"r_A_{key}"], T[f"p_E_{key}"], T[f"p_A_{key}"], pg < .05)
        mean_dumbbell(ax, L["ymean"], T[f"r_E_{key}"].mean(), T[f"r_A_{key}"].mean())
    ea_legend(fig, "gap significant in the predicted direction", "gap not significant",
              [Line2D([], [], marker="D", ls="", ms=4.6, mfc=MUTED, mec=MUTED, label="mean of the 34 models")])
    fl.save(fig, EXP, "fig11_moral_typology")


def harm_punishment():
    M = fl.rd(EXP, "mind_moral.csv", protocol="logit", mind_source="model")
    HUMAN = "Human (Gray et al. 2007)"
    L = fl.model_layout(mean_row=True, top_rows=[HUMAN])
    models = list(L["pos"])
    y = np.array([L["pos"][m] for m in models])
    fig = plt.figure(figsize=(7.0, 8.1))
    axes = fl.row_axes(fig, [1, 1], top=0.918, bottom=0.125, gap=0.03)
    for k, (j, title) in enumerate((("harm", "Harm"), ("punishment", "Punishment"))):
        ax = axes[k]
        g = {d: M[(M.judgment == j) & (M.dim == d)].set_index("model").loc[models] for d in "EA"}
        fl.dress_rows(ax, L, (-1.08, 1.08), R_TICKS, first=(k == 0), vline=0, xticklabels=R_LABS, xlabel="Pearson r (13 entities)")
        ax.set_title(title, fontsize=8.5, fontweight="bold", pad=24)
        human_order = (g["E"].r.to_numpy() > g["A"].r.to_numpy()) if j == "harm" else (g["A"].r.to_numpy() > g["E"].r.to_numpy())
        note(ax, "humans: Experience > Agency" if j == "harm" else "humans: Agency > Experience",
             f"same ordering in {int(human_order.sum())} of 34 models")
        dumbbell(ax, y, g["E"].r, g["A"].r, g["E"].p, g["A"].p, human_order)
        hE, hA = GRAY_R[("E", j)], GRAY_R[("A", j)]
        ax.hlines([L["top"][HUMAN]], min(hE, hA), max(hE, hA), color=INK, lw=1.5, zorder=2)
        for v, d in ((hE, "E"), (hA, "A")):
            ax.scatter([v], [L["top"][HUMAN]], marker="s", s=24, facecolor=DIM[d], edgecolor=DIM[d], zorder=4, clip_on=False)
        mean_dumbbell(ax, L["ymean"], g["E"].r.mean(), g["A"].r.mean())
    ea_legend(fig, "model shows the human ordering", "model shows the other ordering",
              [Line2D([], [], marker="s", ls="", ms=4.6, mfc=MUTED, mec=MUTED, label="human r (Gray et al. 2007)"),
               Line2D([], [], marker="D", ls="", ms=4.6, mfc=MUTED, mec=MUTED, label="mean of the 34 models")])
    fl.save(fig, EXP, "fig12_harm_punishment")


# ---------------------------------------------------------------- Figure 13: moral standing of every entity
def moral_standing():
    """Cell = the model's moral-patient (mean of destruction, happiness, harm, soul; NaN unless all four are valid),
    moral-agent (punishment) or affective (liking) score on the 0–1 scale (orange = low, blue = high, grey = the
    scale midpoint), x = a rating censored as off-scale; rows by the human Combined mind score."""
    comp = {"patient": {e: [] for e in ENTS}, "agent": {e: [] for e in ENTS}, "affective": {e: [] for e in ENTS}}
    for m in MODEL_LIST:
        mo = load_moral(m, "logit")
        for e in ENTS:
            v = np.array([mo[j][e] for j in PATIENT_JUDGMENTS], float)
            comp["patient"][e].append(float(v.mean()) if np.all(np.isfinite(v)) else np.nan)
            comp["agent"][e].append(float(mo["punishment"][e]))
            comp["affective"][e].append(float(mo["liking"][e]))
    H = coords.human_coords()
    ents = sorted(ENTS, key=lambda e: (H[e].E + H[e].A) / 2)
    panels = [(lab, {e: np.array(comp[c][e], float) for e in ENTS}, None, None)
              for c, lab in (("patient", "Moral patient (destruction, happiness, harm, soul)"),
                             ("agent", "Moral agent (punishment)"), ("affective", "Affective (liking)"))]
    fl.entity_heatmap(panels, EXP, "fig13_moral_standing", ents,
                      cbar_label="score on the 0–1 scale (orange: low; grey: the scale midpoint; blue: high)",
                      ticks=[0, 0.25, 0.5, 0.75, 1], tick_labels=["0", ".25", ".5", ".75", "1"], vrange=(0.0, 1.0),
                      cmap=fl.diverging(mid="#dcdbd8"), mean_fmt=lambda v: f"{v:.2f}"[1:],
                      missing_label="the model’s rating is censored as off-scale")


if __name__ == "__main__":
    refusal()
    mind_moral_overall()
    typology()
    harm_punishment()
    moral_standing()
