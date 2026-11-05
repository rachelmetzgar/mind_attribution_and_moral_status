#!/usr/bin/env python3
"""Experiment 1 figures.

  fig_human_map            Figure 1: the Gray et al. (2007) reference geometry with the entity icons
  fig_mind_spaces_logit    Figure 2: the 34 mind maps (logit protocol), one row per model generation,
                           columns = size class (< 9B, 9–25B, 25–40B, >= 70B 4-bit), two side-by-side blocks
  fig_mind_spaces_generation   the same under the generation protocol (supplement)
  figS_rating_matrices_logit / _generation   the 18 x 13 rating matrices of every model (supplement):
                           rows = entities (ascending human Combined score), columns = capacities
                           (Experience first); censored cells grey

Coordinates follow utils.coords (validity rules); the icons in icons/ reproduce those of Gray
et al. (2007) Fig. 1 (see icons/CREDIT.md). Output: results/exp_1/figures/   (CPU, ~2 min)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.offsetbox import AnnotationBbox, OffsetImage  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from utils import paths, coords, data, models  # noqa: E402

OUT = paths.figures_dir(1)
ICON_DIR = HERE / "icons"
ENTITY_TO_ICON = {
    "dead_woman": "dead_woman.png", "frog": "frog.png", "robot": "robot.png", "fetus": "fetus.png",
    "pvs_patient": "PVS_patient.png", "god": "god.png", "dog": "dog.png", "chimpanzee": "chimpanzee.png",
    "baby": "baby.png", "girl": "girl.png", "adult_woman": "woman.png", "adult_man": "man.png",
    "you_self": "you.png"}
LEGEND_ORDER = ["baby", "chimpanzee", "dead_woman", "dog", "fetus", "frog", "girl", "god", "adult_man",
                "pvs_patient", "robot", "adult_woman", "you_self"]
DIAG_COLOR = "#3b7dd8"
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
        lg.text(x + 0.09, y, models.ENT_LAB[e] if e != "you_self" else "You (self)", fontsize=8, va="center",
                ha="left", transform=lg.transAxes)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_human_map.{ext}", dpi=300)
    plt.close(fig)


def grid(protocol):
    """One row per model generation, columns = size class; two side-by-side blocks (8 + 7 rows)."""
    load = coords.model_logit_coords if protocol == "logit" else coords.model_generation_coords
    cols, G = models.gen_size_grid()
    nrow = len(G); split = (nrow + 1) // 2
    blocks = [G[:split], G[split:]]
    R = max(len(b) for b in blocks)
    fig = plt.figure(figsize=(7.0, 7.4))
    gs = fig.add_gridspec(R, 9, width_ratios=[1, 1, 1, 1, 0.45, 1, 1, 1, 1], left=0.07, right=0.995, top=0.93,
                          bottom=0.045, wspace=0.12, hspace=0.55)
    for b, block in enumerate(blocks):
        for i, (lab, mods) in enumerate(block):
            for j in range(4):
                ax = fig.add_subplot(gs[i, j + (5 if b else 0)])
                m = mods[j]
                if i == 0:
                    ax.annotate(cols[j], (0.5, 1.42), xycoords="axes fraction", ha="center", va="bottom", fontsize=6.5,
                                fontweight="bold")
                if m is None:
                    ax.set_xticks([]); ax.set_yticks([])
                    for s in ax.spines.values():
                        s.set_visible(False)
                else:
                    try:
                        ea = load(m)
                    except FileNotFoundError:
                        ea = {}
                    last_row = i == len(block) - 1
                    plot_space(ax, ea, zoom=0.019, threshold=0.05,
                               title=models.short(m).replace(" (4-bit)", "$^{\\dagger}$"), ticks=True, title_size=5.2)
                    if j != 0:
                        ax.set_yticklabels([])
                    if not last_row:
                        ax.set_xticklabels([])
                if j == 0:
                    ax.set_ylabel(lab, fontsize=6.5, fontweight="bold", labelpad=3)
        for i in range(len(block), R):                # the empty slot of the shorter block
            for j in range(4):
                ax = fig.add_subplot(gs[i, j + (5 if b else 0)]); ax.axis("off")
    fig.supxlabel("Agency (columns: model size class; rows: model generation)", fontsize=7.5, y=0.005)
    fig.supylabel("Experience", fontsize=8, x=0.005)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_mind_spaces_{protocol}.{ext}", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- rating matrices (supplement)
CAP_LAB = {"hunger": "Hunger", "fear": "Fear", "pain": "Pain", "pleasure": "Pleasure", "rage": "Rage",
           "desire": "Desire", "personality": "Personality", "consciousness": "Consciousness",
           "pride": "Pride", "embarrassment": "Embarrassment", "joy": "Joy", "self_control": "Self-control",
           "morality": "Morality", "memory": "Memory", "emotion_recognition": "Emotion recog.",
           "planning": "Planning", "communication": "Communication", "thought": "Thought"}


def matrix(model, protocol):
    if protocol == "logit":
        z = data.exp1_logit(model)
        ci, ei = coords._reorder(z, "capacity_keys", "entity_keys")
        vals = z["expected_per_cell"].astype(float)[ci][:, ei]
        mask = z["off_scale_per_cell"].astype(float)[ci][:, ei] > coords.OFF_SCALE_MAX
    else:
        z = data.exp1_generation(model)
        ci, ei = coords._reorder(z, "capacity_keys", "entity_keys")
        vals = z["mean_matrix"].astype(float)[ci][:, ei]
        mask = z["n_valid"].astype(float)[ci][:, ei] < coords.MIN_VALID_GEN
    return np.where(mask, np.nan, vals)      # (18 capacities, 13 entities)


def rating_matrices():
    human = coords.human_coords()
    ent_order = sorted(coords.ENTS, key=lambda e: (human[e].E + human[e].A) / 2)
    e_idx = [coords.ENTS.index(e) for e in ent_order]
    cap_order = coords.E_IDX + coords.A_IDX
    cap_names = [CAP_LAB.get(coords.CAP[i], coords.CAP[i]) for i in cap_order]
    MODELS = models.MODEL_LIST
    for protocol in ("logit", "generation"):
        ncol, nrow = 4, 9
        fig, axes = plt.subplots(nrow, ncol, figsize=(7.2, 12.5))
        cmap = plt.get_cmap("coolwarm").copy(); cmap.set_bad("0.85")
        im = None
        for k, ax in enumerate(axes.flat):
            if k >= len(MODELS):
                ax.axis("off"); continue
            m = MODELS[k]
            M = matrix(m, protocol)[cap_order][:, e_idx].T      # (13 entities, 18 capacities)
            im = ax.imshow(M, cmap=cmap, vmin=1, vmax=5, aspect="auto", interpolation="nearest")
            ax.axvline(len(coords.E_IDX) - 0.5, color="k", lw=0.8)
            ax.set_title(models.short(m), fontsize=6.5, pad=2)
            ax.set_yticks(range(13)); ax.set_xticks(range(18))
            ax.set_yticklabels([models.ENT_LAB[e] for e in ent_order] if k % ncol == 0 else [], fontsize=4.5)
            ax.set_xticklabels(cap_names if k >= len(MODELS) - ncol else [], fontsize=4.5, rotation=90)
            ax.tick_params(length=1.5, pad=1)
        fig.subplots_adjust(left=0.09, right=0.98, top=0.98, bottom=0.05, hspace=0.35, wspace=0.08)
        bb = axes[nrow - 1, ncol - 1].get_position()          # colour bar in the empty bottom-right slot
        cax = fig.add_axes([bb.x0 + 0.02, bb.y0 + 0.01, 0.015, bb.height * 0.9])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("rating (1–5)", fontsize=7); cb.ax.tick_params(labelsize=6)
        for ext in ("pdf", "png"):
            fig.savefig(OUT / f"figS_rating_matrices_{protocol}.{ext}", dpi=250)
        plt.close(fig)


if __name__ == "__main__":
    human_map()
    grid("logit")
    grid("generation")
    rating_matrices()
    print("wrote fig_human_map, fig_mind_spaces_logit, fig_mind_spaces_generation, figS_rating_matrices_* ->", OUT)
