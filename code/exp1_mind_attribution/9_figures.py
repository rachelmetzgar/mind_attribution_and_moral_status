#!/usr/bin/env python3
"""Experiment 1 figures (results/exp_1/figures/; CPU, ~2 min).

  fig01_human_reference          Figure 1: the Gray et al. (2007) reference geometry with the entity icons
  fig02_mind_spaces_logit        Figure 2: the 34 mind maps (logit protocol), one row per model family; within a
                                 row the panels run by generation (oldest first), then size
  fig03_exp1_refusal             Figure 3: generation-protocol refusal by entity (A) and by capacity (B); one dot
                                 per model (colour = generation, size = model size), violin = the 34 values,
                                 black line = mean, dashed red line = 50 %
  fig04_axis_alignment           Figure 4: per model, the axis-faithful (blue) and cross-axis (orange)
                                 correlations of its Experience and its Agency axis; filled = p < .05; the line
                                 joining them is the gap, dark where the entity bootstrap finds it significant
  fig05_procrustes               Figure 5: Procrustes residual, rotation and size ratio of every model
  fig06_entity_influence         Figure 6: leave-one-entity-out influence on the model–human correlation
                                 (Combined / Experience / Agency), model x entity heat map, * = influential outlier
  fig07_entity_breakdown         Figure 7: model score minus human score per entity, model x entity heat map,
                                 * = placed off the model's own human-mapping trend
  figS01_mind_spaces_generation  Supplementary Figure S1: Figure 2 under the generation protocol

Inputs: data/exp_1 (coordinates through utils.coords with the validity rules of the paper) and
results/exp_1/{refusal_per_entity, refusal_per_capacity, axis_alignment, procrustes, entity_influence,
entity_residuals}.csv (logit protocol unless stated). The icons in icons/ reproduce those of Gray et al.
(2007) Fig. 1 (icons/CREDIT.md). Every figure is written as PNG (300 dpi) and PDF.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.offsetbox import AnnotationBbox, OffsetImage  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from utils import coords, figlib as fl  # noqa: E402
from utils.figlib import BLUE, ORANGE, INK, MUTED, ENTS  # noqa: E402
from utils.models import MODEL_LIST, FAMILY_OF, FAMILIES, MODEL_RANK, ENT_LAB, short  # noqa: E402

EXP = 1
ZCUT = 1.96                                      # |z| of a flagged (model, entity) pair

# ---------------------------------------------------------------- Figures 1, 2 and S1: the mind maps
ICON_DIR = HERE / "icons"
ENTITY_TO_ICON = {
    "dead_woman": "dead_woman.png", "frog": "frog.png", "robot": "robot.png", "fetus": "fetus.png",
    "pvs_patient": "PVS_patient.png", "god": "god.png", "dog": "dog.png", "chimpanzee": "chimpanzee.png",
    "baby": "baby.png", "girl": "girl.png", "adult_woman": "woman.png", "adult_man": "man.png",
    "you_self": "you.png"}
LEGEND_ORDER = ["baby", "chimpanzee", "dead_woman", "dog", "fetus", "frog", "girl", "god", "adult_man",
                "pvs_patient", "robot", "adult_woman", "you_self"]
DIAG_COLOR = BLUE
LEADER_COLOR = "0.55"
TARGET_PX = 250
_ICONS = {}


def icon(entity):
    if entity not in _ICONS:
        _ICONS[entity] = mpimg.imread(str(ICON_DIR / ENTITY_TO_ICON[entity]))
    return _ICONS[entity]


def jitter(pts, threshold, seed=42):
    """Push overlapping icons apart (deterministic)."""
    rng = np.random.default_rng(seed)
    items = [(k, np.array(v, float)) for k, v in pts.items()]
    for _ in range(80):
        moved = False
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                d = items[j][1] - items[i][1]
                dist = np.linalg.norm(d)
                if 1e-9 < dist < threshold:
                    if abs(d[0]) < 1e-6:
                        d = np.array([threshold * 0.5, d[1]]); dist = np.linalg.norm(d)
                    push = (threshold - dist) / 2 * d / (dist + 1e-9)
                    items[i][1][:] -= push; items[j][1][:] += push; moved = True
                elif dist < 1e-9:
                    a = rng.uniform(0, 2 * np.pi)
                    v = threshold / 2 * np.array([np.cos(a), np.sin(a)])
                    items[i][1][:] -= v; items[j][1][:] += v; moved = True
        if not moved:
            break
    return {k: tuple(v) for k, v in items}


def plot_space(ax, ea, zoom=0.10, threshold=0.095, title=None, ticks=True, title_size=6):
    """ea: {entity: (E, A)} -> x = Agency, y = Experience (Gray's layout)."""
    pts = {k: (v[1], v[0]) for k, v in ea.items() if np.isfinite(v[0]) and np.isfinite(v[1])}
    placed = jitter(pts, threshold)
    ax.plot([0, 1], [0, 1], "--", color=DIAG_COLOR, lw=0.8, alpha=0.7, zorder=1)
    for e, (x, y) in pts.items():
        nx, ny = placed[e]
        if (nx, ny) != (x, y):
            ax.plot([x, nx], [y, ny], "-", color=LEADER_COLOR, lw=0.5, zorder=2)
            ax.plot(x, y, "o", color=LEADER_COLOR, ms=1.5, zorder=3)
        img = icon(e)
        z = zoom * (TARGET_PX / max(img.shape[0], img.shape[1]))
        ax.add_artist(AnnotationBbox(OffsetImage(img, zoom=z, interpolation="lanczos"), (nx, ny),
                                     frameon=False, pad=0, box_alignment=(0.5, 0.5), zorder=4))
    ax.set_xlim(-0.08, 1.08); ax.set_ylim(-0.08, 1.08); ax.set_aspect("equal")
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    if not ticks:
        ax.set_xticklabels([]); ax.set_yticklabels([])
    ax.tick_params(labelsize=5, length=1.5, pad=1.5)
    ax.grid(True, lw=0.3, alpha=0.4)
    for s in ax.spines.values():
        s.set_linewidth(0.5)
    if title:
        ax.set_title(title, fontsize=title_size, pad=2)


def human_map():
    fig = plt.figure(figsize=(6.5, 3.4))
    ax = fig.add_axes([0.08, 0.12, 0.46, 0.84])
    plot_space(ax, coords.human_coords(), zoom=0.065, threshold=0.06)
    ax.set_xlabel("Agency", fontsize=9); ax.set_ylabel("Experience", fontsize=9)
    ax.tick_params(labelsize=8)
    lg = fig.add_axes([0.58, 0.05, 0.41, 0.9]); lg.axis("off")      # icon legend, two columns
    lg.set_xlim(0, 1); lg.set_ylim(0, 1)
    per_col = 7
    for k, e in enumerate(LEGEND_ORDER):
        col, row = divmod(k, per_col)
        x = 0.06 + col * 0.52; y = 0.93 - row * 0.135
        img = icon(e)
        z = 0.075 * (TARGET_PX / max(img.shape[0], img.shape[1]))
        lg.add_artist(AnnotationBbox(OffsetImage(img, zoom=z, interpolation="lanczos"), (x, y), frameon=False,
                                     pad=0, box_alignment=(0.5, 0.5), xycoords="axes fraction"))
        lg.text(x + 0.09, y, ENT_LAB[e] if e != "you_self" else "You (self)", fontsize=8, va="center", ha="left",
                transform=lg.transAxes)
    fl.save(fig, EXP, "fig01_human_reference")


def family_rows():
    """{family: its models in table order, i.e. generation (oldest -> newest), then size}."""
    return {fam: sorted([m for m in MODEL_LIST if FAMILY_OF[m] == fam], key=lambda m: MODEL_RANK[m]) for fam in FAMILIES}


def grid(protocol):
    """One row per model family; columns = that family's models by generation, then size."""
    load = coords.model_logit_coords if protocol == "logit" else coords.model_generation_coords
    rows = family_rows()
    fams = list(rows)
    nrow, ncol = len(rows), max(len(v) for v in rows.values())
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.0, 6.2))
    for i, fam in enumerate(fams):
        models = rows[fam]
        for j in range(ncol):
            ax = axes[i, j]
            if j >= len(models):
                ax.axis("off"); continue
            m = models[j]
            try:
                ea = load(m)
            except FileNotFoundError:
                ax.axis("off"); continue
            # x tick labels only where no panel sits directly below
            last_row = i == nrow - 1 or j >= len(rows[fams[i + 1]])
            plot_space(ax, ea, zoom=0.0275, threshold=0.045,
                       title=short(m).replace(" (4-bit)", "$^{\\dagger}$"), ticks=True, title_size=5.5)
            ax.tick_params(labelsize=6, length=2)
            if j != 0:
                ax.set_yticklabels([])
            if not last_row:
                ax.set_xticklabels([])
            if j == 0:
                ax.set_ylabel(fam, fontsize=8, fontweight="bold", labelpad=4)
    fig.supylabel("Experience", fontsize=9, x=0.005)
    fig.tight_layout(h_pad=0.4, w_pad=0.2, rect=(0.02, 0.03, 1, 1))
    xc = (axes[0, 0].get_position().x0 + axes[0, -1].get_position().x1) / 2     # centred under the panel grid
    fig.supxlabel("Agency", fontsize=9, x=xc, y=0.005)
    fl.save(fig, EXP, "fig02_mind_spaces_logit" if protocol == "logit" else "figS01_mind_spaces_generation")


# ---------------------------------------------------------------- Figure 3: refusal
def refusal():
    """Share of a model's generation-protocol responses with no parseable 1–5 rating, per entity (18 capacities x
    30 samples) and per capacity (13 entities x 30 samples); categories sorted by mean refusal, highest first
    (capacities within their axis)."""
    PE, PC = fl.rd(EXP, "refusal_per_entity.csv"), fl.rd(EXP, "refusal_per_capacity.csv")
    models = list(MODEL_LIST)

    def per_item(df, col, items):
        out = {}
        for it in items:
            s = df[df[col] == it].set_index("model").gen_unparsed_pct
            assert set(s.index) == set(models), it
            out[it] = s.loc[models].to_numpy(float)
        return out

    ent = per_item(PE, "entity", ENTS)
    cap = per_item(PC, "capacity", coords.CAP)
    axis = {c: PC[PC.capacity == c].axis.iloc[0] for c in coords.CAP}
    by_mean = lambda vals, items: sorted(items, key=lambda it: -vals[it].mean())     # noqa: E731  (stable: ties keep the table order)
    ents = by_mean(ent, ENTS)
    e_caps = by_mean(cap, [c for c in coords.CAP if axis[c] == "E"])
    a_caps = by_mean(cap, [c for c in coords.CAP if axis[c] == "A"])
    groups = [("Experience capacities", e_caps), ("Agency capacities", a_caps)]
    cap_lab = {c: c.replace("_", " ").capitalize() for c in coords.CAP}

    fig = plt.figure(figsize=(7.0, 6.6))
    axA = fig.add_axes([0.085, 0.615, 0.90, 0.365])
    axB = fig.add_axes([0.085, 0.135, 0.90, 0.33])
    fl.strip(axA, ents, ENT_LAB, ent, models, hline=50.0)
    fl.strip(axB, None, cap_lab, cap, models, groups=groups, hline=50.0)
    fl.strip_legend(axA, line_label="50% refusal", loc="upper right")
    for ax, letter in ((axA, "A"), (axB, "B")):
        ax.text(-0.085, 1.0, letter, transform=ax.transAxes, fontsize=13, fontweight="bold", ha="left",
                va="bottom" if ax is axB else "top")
    fl.save(fig, EXP, "fig03_exp1_refusal", gen=True)


# ---------------------------------------------------------------- Figures 4 and 5: alignment
TITLE_PAD = 24


def subtitle(ax, line1, line2=None):
    ax.text(0.5, 1.008, line1 if line2 is None else f"{line1}\n{line2}", transform=ax.transAxes, fontsize=6.4,
            ha="center", va="bottom", color=MUTED, linespacing=1.25)


def axis_alignment():
    X = fl.rd(EXP, "axis_alignment.csv", protocol="logit").set_index("model")
    assert len(X) == 34
    L = fl.model_layout(mean_row=True)
    y = np.array([L["pos"][m] for m in X.index])
    fig = plt.figure(figsize=(7.0, 7.3))
    axes = fl.row_axes(fig, [1, 1], top=0.905, bottom=0.115)
    panels = (("Experience axis", "r_EE", "p_EE", "r_EA", "p_EA", "gap_E", "gap_E_p_boot",
               "r(E$_m$, E$_h$) against r(E$_m$, A$_h$)"),
              ("Agency axis", "r_AA", "p_AA", "r_AE", "p_AE", "gap_A", "gap_A_p_boot",
               "r(A$_m$, A$_h$) against r(A$_m$, E$_h$)"))
    for k, (ax, (title, rf, pf, rc, pc, gap, pgap, sub)) in enumerate(zip(axes, panels)):
        f, c, pg = X[rf].to_numpy(), X[rc].to_numpy(), X[pgap].to_numpy()
        dark = pg < .05
        n_more, n_sig = int((f > c).sum()), int(dark.sum())
        fl.dress_rows(ax, L, (-1, 1), (-1, -.5, 0, .5, 1), title=title, first=k == 0,
                      xlabel="Pearson r (13 entities)", vline=0, xticklabels=["−1", "−.5", "0", ".5", "1"])
        ax.set_title(title, fontsize=8.5, fontweight="bold", pad=TITLE_PAD)
        subtitle(ax, sub, f"faithful > cross in {n_more} of 34; gap significant in {n_sig}")
        lo, hi = np.minimum(f, c), np.maximum(f, c)
        ax.hlines(y[~dark], lo[~dark], hi[~dark], color="0.72", lw=1.0, zorder=2)
        ax.hlines(y[dark], lo[dark], hi[dark], color=INK, lw=1.5, zorder=2)
        fl.sig_dots(ax, f, y, X[pf].to_numpy(), BLUE, zorder=4)
        fl.sig_dots(ax, c, y, X[pc].to_numpy(), ORANGE, zorder=4)
        mf, mc = float(f.mean()), float(c.mean())
        ax.hlines([L["ymean"]], min(mf, mc), max(mf, mc), color="0.72", lw=1.0, zorder=2)
        for v, col in ((mf, BLUE), (mc, ORANGE)):
            ax.scatter([v], [L["ymean"]], marker="D", s=24, facecolor=col, edgecolor=col, zorder=4, clip_on=False)
    h = [Line2D([], [], marker="o", ls="", ms=4.8, mfc=BLUE, mec=BLUE, label="axis-faithful r (model axis with its human axis)"),
         Line2D([], [], marker="o", ls="", ms=4.8, mfc=ORANGE, mec=ORANGE, label="cross-axis r (model axis with the other human axis)"),
         Line2D([], [], marker="o", ls="", ms=4.8, mfc="white", mec=MUTED, mew=0.9, label="open: r not significant (p ≥ .05)"),
         Line2D([], [], color=INK, lw=1.5, label="gap (faithful − cross) significant, entity bootstrap"),
         Line2D([], [], color="0.72", lw=1.0, label="gap not significant"),
         Line2D([], [], marker="D", ls="", ms=4.6, mfc=MUTED, mec=MUTED, label="mean of the 34 models")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.006), ncol=2, frameon=False, fontsize=6.9,
               handlelength=1.4, columnspacing=1.6, labelspacing=0.5)
    fl.save(fig, EXP, "fig04_axis_alignment")


def size_ratio(m):
    """Spread of the model's configuration relative to the human one (Frobenius norms of the centred coordinates)."""
    keys, mE, mA = coords.as_arrays(coords.model_logit_coords(m))
    _, hE, hA = coords.as_arrays(coords.human_coords(), keys)
    Mc = np.c_[mE, mA] - np.c_[mE, mA].mean(0); Hc = np.c_[hE, hA] - np.c_[hE, hA].mean(0)
    return float(np.linalg.norm(Mc) / np.linalg.norm(Hc))


def procrustes():
    """Three strips, one per measure: one dot per model, a violin and the mean line; an open circle marks a model
    whose residual is not significant; dashed lines = 45° and size ratio 1."""
    P = fl.rd(EXP, "procrustes.csv", protocol="logit").set_index("model")
    assert len(P) == 34
    models = list(P.index)
    res, p = P.residual.to_numpy(), P.p.to_numpy()
    rot = -P.rotation_deg.to_numpy()                            # Gray's (A, E) frame: positive = counter-clockwise
    size = np.array([size_ratio(m) for m in models])
    fig = plt.figure(figsize=(7.0, 3.7))
    panels = [("Residual", res, (-0.02, 1.0), (0, .25, .5, .75, 1), (0.0, None), None, "residual (0 = identical shape)", p >= .05),
              ("Rotation", rot, (0, 60), (0, 15, 30, 45, 60), (None, None), 45, "rotation (°, counter-clockwise)", None),
              ("Size ratio", size, (0.6, 1.2), (0.6, 0.8, 1.0, 1.2), (0.0, None), 1.0, "size ratio (model / human spread)", None)]
    for k, (title, v, ylim, yt, bounds, refline, ylabel, flag) in enumerate(panels):
        ax = fig.add_axes([0.08 + k * 0.33, 0.23, 0.24, 0.67])
        fl.strip(ax, [title], {title: ""}, {title: v}, models, {title: flag} if flag is not None else None, ylabel=ylabel,
                 ylim=ylim, yticks=yt, bounds=bounds, xlabels=False)
        ax.yaxis.label.set_size(7.5)
        if refline is not None:
            ax.axhline(refline, color=MUTED, lw=0.8, ls=(0, (4, 2)), zorder=2.5)
        ax.set_title(title, fontsize=8.5, fontweight="bold", pad=6)
    fl.strip_legend(fig, "open: residual not significant (p ≥ .05)", dot_label="one model", mean_label="mean of the 34 models",
                    loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, columnspacing=1.8, handletextpad=0.5,
                    labelspacing=0.45, borderaxespad=0.0)
    fl.save(fig, EXP, "fig05_procrustes", gen=True)


# ---------------------------------------------------------------- Figures 6 and 7: the entity heat maps
def by_entity(df, col, models):
    """{entity: values in model order} from a long table with one row per (model, entity)."""
    w = df.pivot(index="model", columns="entity", values=col).loc[models]
    return {e: w[e].to_numpy() for e in ENTS}


def human_scores():
    H = coords.human_coords()
    human = {"E": {e: H[e].E for e in ENTS}, "A": {e: H[e].A for e in ENTS}}
    human["C"] = {e: (H[e].E + H[e].A) / 2 for e in ENTS}
    return human


def entity_influence():
    """Cell = the entity's leave-one-out influence on the model–human correlation (r with the entity minus r without
    it; orange = the entity weakens the alignment, blue = strengthens it); * = influential outlier in that model
    (|z| >= 1.96 within the model); reference column = the human Combined score, rows by it (least mind first)."""
    I = fl.rd(EXP, "entity_influence.csv", protocol="logit")
    models = list(MODEL_LIST)
    assert set(I.model) == set(models)
    humanC = human_scores()["C"]
    ents = sorted(ENTS, key=lambda e: humanC[e])
    panels = []
    for d in "CEA":
        s = I[I.analysis == f"exp1_r{d}"]
        assert len(s) == 34 * 13, len(s)
        infl = by_entity(s, "influence", models)
        flag = {e: v.astype(bool) for e, v in by_entity(s.assign(f=s.flagged.astype(str) == "True"), "f", models).items()}
        panels.append((fl.DIM_NAME[d], infl, flag, humanC))
    fl.entity_heatmap(panels, EXP, "fig06_entity_influence", ents,
                      cbar_label="influence on r = r with the entity − r without it (orange: the entity weakens the alignment; blue: strengthens it)",
                      ticks=[-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3], tick_labels=["−0.3", "−0.2", "−0.1", "0", "+0.1", "+0.2", "+0.3"],
                      vrange=(-0.3, 0.3), ref_label="Human Combined score", count_label="Models flagged",
                      flag_label="the entity is an influential outlier in that model (|z| ≥ 1.96, influence standardised within the model)")


def entity_breakdown():
    """Cell = the model's score minus the human score (orange = lower than humans, blue = higher); * = placed off the
    model's own human-mapping trend (|z| >= 1.96); reference column = the human score; rows by the human Combined
    score, least mind first."""
    Z = fl.rd(EXP, "entity_residuals.csv", protocol="logit")
    assert Z.model.nunique() == 34 and len(Z) == 34 * 13
    Z["model_C"] = (Z.model_E + Z.model_A) / 2
    models = list(dict.fromkeys(Z.model))
    human = human_scores()
    ents = sorted(ENTS, key=lambda e: human["C"][e])
    panels = []
    for d in "CEA":
        score = by_entity(Z, f"model_{d}", models)
        flag = {e: np.abs(v) >= ZCUT for e, v in by_entity(Z, f"z_{d}", models).items()}
        panels.append((fl.DIM_NAME[d], {e: score[e] - human[d][e] for e in ENTS}, flag, human[d]))
    fl.entity_heatmap(panels, EXP, "fig07_entity_breakdown", ents,
                      cbar_label="model score − human score (orange: the model places the entity lower than humans do; blue: higher)",
                      ticks=[-0.8, -0.4, 0, 0.4, 0.8], tick_labels=["−0.8", "−0.4", "0", "+0.4", "+0.8"], vrange=(-0.9, 0.9),
                      ref_label="Human score", count_label="Models off trend",
                      flag_label="the entity is placed off the model’s own human-mapping trend (|z| ≥ 1.96)")


if __name__ == "__main__":
    human_map()
    grid("logit")
    grid("generation")
    refusal()
    axis_alignment()
    procrustes()
    entity_influence()
    entity_breakdown()
