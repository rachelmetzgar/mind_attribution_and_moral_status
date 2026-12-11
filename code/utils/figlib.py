"""Shared drawing code of the paper's figures (code/exp*/N_figures.py). Nothing to run here.

Three kinds of figure:
  strip()          one column per category (entity, capacity, judgment, family): one dot per model, spread
                   sideways only (deterministic swarm; y is never moved), a violin of the 34 values and the
                   mean as a black line; optionally a dashed reference line and an open circle for flagged
                   models. Dots are coloured by model GENERATION (15 colours; a family's generations side by
                   side on the colour wheel) and sized by model SIZE (three dot areas; GEN below), and
                   save(gen=True) adds the colour-and-size key under the figure (gen_legend).
  model rows       one row per model grouped by family, as in the tables (model_layout / dress_rows), any
                   number of side-by-side panels sharing the rows, a "Mean (34)" row at the bottom.
  entity_heatmap   model x entity heat maps (x = the 34 models by family, y = the entities, panels stacked).

Palette: BLUE is the one colour of a figure with one kind of data (layer-wise RSA, correlations, counts);
where two kinds share a figure Experience = BLUE and Agency = ORANGE; GREEN is the third colour (the three
RSA models of Experiment 4). Diverging maps run orange (low / below) -> neutral -> blue (high / above).
The three are the Gemma-3 / Llama-3.2 / OLMo-2 colours of the generation palette (check_palette), so the
two cannot drift apart. Reference marks stay neutral: black mean lines, grey n.s. marks, the dashed red
50 % line of the refusal figures. Fonts are matplotlib's defaults; 7 in wide = a full page.
"""
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from . import paths  # noqa: E402
from .models import (MODEL_LIST, MODEL_RANK, FAMILY_OF, GEN_OF, FAMILIES, GENERATIONS, _FAM, SIZE_OF,  # noqa: E402
                     ENT_LAB, short)

ENTS = list(ENT_LAB)                                 # the entity order of the tables

# ------------------------------------------------------------------ palette
BLUE, ORANGE, GREEN = "#7056e4", "#fb5e17", "#28c54c"


def _rgb(c):
    return tuple(int(c[i:i + 2], 16) / 255 for i in (1, 3, 5))


def _mix(c, to, f):
    """c moved the fraction f of the way towards the colour `to` (both hex)."""
    a, b = _rgb(c), _rgb(to)
    return "#%02x%02x%02x" % tuple(int(round(255 * (x + (y - x) * f))) for x, y in zip(a, b))


def tint(c, f):
    """Towards white: f = 0 the colour itself, 1 white."""
    return _mix(c, "#ffffff", f)


def shade(c, f):
    """Towards black."""
    return _mix(c, "#000000", f)


BLUES = (tint(BLUE, 0.62), tint(BLUE, 0.35), BLUE, shade(BLUE, 0.3))     # sequential: low -> medium -> high -> perfect


def diverging(mid="#f5f5f2"):
    """Orange (low) -> `mid` -> blue (high), five stops."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("orange_blue", [shade(ORANGE, 0.35), ORANGE, mid, BLUE, shade(BLUE, 0.35)])


INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e4e3df"
REF = "#d62728"                    # dashed reference line (the 50 % mark)
REF_DASH = (0, (4, 2.5))
DIM = {"C": BLUE, "E": BLUE, "A": ORANGE}      # Combined / Experience / Agency (C and E never share a panel)
DIM_NAME = {"C": "Combined", "E": "Experience", "A": "Agency"}
HALF = 0.37                        # half-width of a category's swarm, in slots
NEUTRAL = "#8d8c87"                # the "one model" swatch of a legend whose dots carry the generation colours
VIOLIN, VIOLIN_EDGE = "#efeeea", "#c6c5bf"      # neutral violin under coloured dots

# ------------------------------------------------------------------ the generation palette and dot sizes
# colour  one per generation (15): equal perceptual steps round the colour wheel (arc length weighted by the
#         chroma sRGB can show at each hue; a plain HSV wheel bunches the greens), the families in the order
#         WHEEL_FAMILIES and a family's generations in order of age, the wheel turned (WHEEL_START) so that Gemma
#         lands on blue and Qwen on purple. Lightness = the L in GEN["light"] at which the hue shows the most
#         chroma (blues go dark, yellows light); chroma GEN["chroma"], never more than MC_FRAC of what sRGB shows.
# size    dot area (points^2) by parameters: small < 9B, medium 9–25B, large >= 25B (the size classes of the tables)
GEN = dict(light=(0.50, 0.73), chroma=0.205, sizes=(12, 26, 48), size_edges=(9, 25), size_labels=("< 9B", "9–25B", "≥ 25B"))
MC_FRAC = 0.96
WHEEL_CHROMA, WHEEL_START = 0.26, 339.5
WHEEL_FAMILIES = ("LLaMA", "Phi", "OLMo", "Mistral", "Gemma", "Qwen")
_PAL = {}


def _oklch_linear(L, C, h):
    """Linear sRGB of an OKLCH colour (Ottosson 2020); outside [0, 1] = not displayable."""
    a, b = C * np.cos(np.radians(h)), C * np.sin(np.radians(h))
    l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3
    return np.array([4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
                     -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
                     -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s])


def _chroma_max(L, h):
    """Largest chroma sRGB can show at this lightness and hue (bisection)."""
    lo, hi = 0.0, 0.4
    for _ in range(30):
        mid = (lo + hi) / 2
        r = _oklch_linear(L, mid, h)
        if np.all(r >= -1e-4) and np.all(r <= 1 + 1e-4):
            lo = mid
        else:
            hi = mid
    return lo


def _chroma(L, h, cap):
    return min(cap, MC_FRAC * _chroma_max(L, h))


def _oklch_hex(L, C, h):
    r = np.clip(_oklch_linear(L, C, h), 0, 1)
    v = np.where(r <= 0.0031308, 12.92 * r, 1.055 * r ** (1 / 2.4) - 0.055)
    return "#%02x%02x%02x" % tuple(int(round(255 * x)) for x in v)


def wheel_hues():
    """{generation: hue in degrees}: the 15 family-generations at equal perceptual steps round the wheel."""
    slots = [g for f in WHEEL_FAMILIES for g in GENERATIONS if _FAM[g] == f]
    assert len(slots) == len(GENERATIONS) == 15
    hs = np.arange(0.0, 360.0, 0.5)
    c = np.array([np.mean([_chroma(L, h, WHEEL_CHROMA) for L in (0.78, 0.62, 0.46)]) for h in hs])
    arc = np.concatenate([[0.0], np.cumsum(c * np.radians(0.5))])
    grid = np.append(hs, 360.0)
    p0 = float(np.interp(WHEEL_START, grid, arc))
    return {g: float(np.interp((p0 + k * arc[-1] / len(slots)) % arc[-1], arc, grid)) for k, g in enumerate(slots)}


def gen_lch():
    """{generation: (L, C, h)}."""
    hue, out = wheel_hues(), {}
    for g in GENERATIONS:
        h = hue[g]
        lo, hi = GEN["light"]
        Ls = np.round(np.arange(lo, hi + 1e-9, 0.01), 2)
        cs = np.array([_chroma(L, h, GEN["chroma"]) for L in Ls])
        best = np.where(cs >= cs.max() - 1e-6)[0]              # the vivid range; its middle
        L = float(Ls[best[len(best) // 2]])
        out[g] = (L, _chroma(L, h, GEN["chroma"]), h)
    return out


def gen_palette():
    """{generation: hex colour}; computed once."""
    if not _PAL:
        pal = {g: _oklch_hex(*x) for g, x in gen_lch().items()}
        assert len(set(pal.values())) == len(GENERATIONS) == 15
        _PAL.update(pal)
    return _PAL


def check_palette():
    """BLUE / ORANGE / GREEN are the Gemma-3 / Llama-3.2 / OLMo-2 colours of the generation palette; run by
    every figure script through save(), so the two can never drift apart."""
    p = gen_palette()
    assert (BLUE, ORANGE, GREEN) == (p["Gemma-3"], p["Llama-3.2"], p["OLMo-2"]), (BLUE, ORANGE, GREEN, p)


def model_params(m):
    """Parameters in billions, read from the model's label (e.g. 'Phi-3-mini-3.8B' -> 3.8)."""
    b = float(re.search(r"(\d+(?:\.\d+)?)B", short(m)).group(1))
    assert (b < 9) == (SIZE_OF[m] == "< 9B") and (b >= 25) == (SIZE_OF[m] == "25B+"), (m, b)
    return b


def size_class3(m):
    """0 / 1 / 2 = small / medium / large by parameters (GEN["size_edges"])."""
    b, (lo, hi) = model_params(m), GEN["size_edges"]
    return 0 if b < lo else (1 if b < hi else 2)


def dot_area(m):
    """Scatter area (points^2) of a model's dot."""
    return GEN["sizes"][size_class3(m)]


def _measure(fig, text, size, weight="normal"):
    """Width in inches of a string at this font size."""
    t = fig.text(0, 0, text, fontsize=size, fontweight=weight)
    w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    t.remove()
    return w


def gen_legend(fig):
    """Make the figure taller and draw the colour-and-size key in the new strip at the bottom: one column per
    family listing its generations (a dot in the generation's colour) and a Size column with the three dot sizes.
    Everything already drawn keeps its size and its place below the top edge."""
    pal = gen_palette()
    w, h = fig.get_size_inches()
    FS, ROW, HEAD, MARK, PAD = 6.3, 0.135, 0.165, 0.13, 0.085
    note = ("Colour = generation: every generation of a family has its own hue, a family's generations side by side "
            "on the colour wheel. Dot size = model size: " + ", ".join(GEN["size_labels"]) + " parameters.")
    note_fs = 6.3
    lines = [""]
    for part in re.split(r"(?<=[;,:.]) ", note):
        trial = (lines[-1] + " " + part).strip()
        if lines[-1] and _measure(fig, trial, note_fs) > w - 0.3:
            lines.append(part)
        else:
            lines[-1] = trial
    note = "\n".join(lines)
    note_h = 0.13 * (1 + note.count("\n"))
    cols = {f: [g for g in GENERATIONS if _FAM[g] == f] for f in FAMILIES}
    cols["Size"] = list(GEN["size_labels"])
    width = {f: MARK + max([_measure(fig, f, FS + 0.7, "bold") - MARK] + [_measure(fig, x, FS) for x in xs])
             for f, xs in cols.items()}
    avail = w - 0.30
    names = list(cols)
    per_row = len(cols) if sum(width.values()) + 0.10 * (len(cols) - 1) <= avail else 4
    rows = [names[i:i + per_row] for i in range(0, len(cols), per_row)]
    block = [HEAD + ROW * max(len(cols[f]) for f in r) for r in rows]
    extra = 0.10 + note_h + 0.07 + sum(block) + 0.10 * (len(rows) - 1) + PAD

    H = h + extra
    up = lambda y: (y * h + extra) / H  # noqa: E731
    inv = fig.transFigure.inverted()
    boxes = [leg.get_bbox_to_anchor().transformed(inv) for leg in fig.legends]      # before the figure grows
    for ax in fig.axes:
        b = ax.get_position()
        ax.set_position([b.x0, up(b.y0), b.width, b.height * h / H])
    for t in fig.texts:
        x, y = t.get_position()
        t.set_position((x, up(y)))
    fig.set_size_inches(w, H)
    from matplotlib.transforms import Bbox
    for leg, b in zip(fig.legends, boxes):
        leg.set_bbox_to_anchor(Bbox.from_extents(b.x0, up(b.y0), b.x1, up(b.y1)), transform=fig.transFigure)

    ax = fig.add_axes([0, 0, 1, extra / H])                    # the key, in inches
    ax.set_xlim(0, w); ax.set_ylim(0, extra); ax.axis("off")
    ax.plot([0.35, w - 0.35], [extra - 0.035] * 2, color=GRID, lw=0.6)
    y = extra - 0.10
    ax.text(w / 2, y, note, fontsize=note_fs, color=MUTED, ha="center", va="top", linespacing=1.25)
    y -= note_h + 0.07
    colw = [max(width[r[j]] for r in rows if j < len(r)) for j in range(per_row)]      # rows share the columns
    gap = min(0.42, (avail - sum(colw)) / max(per_row - 1, 1))
    left = (w - sum(colw) - gap * (per_row - 1)) / 2
    for r, bh in zip(rows, block):
        x = left
        for j, f in enumerate(r):
            ax.text(x, y - 0.03, f, fontsize=FS + 0.7, fontweight="bold", color=INK, ha="left", va="top")
            for k, lab in enumerate(cols[f]):
                yy = y - HEAD - ROW * k - ROW / 2 + 0.02
                if f == "Size":
                    ax.scatter([x + 0.05], [yy], s=GEN["sizes"][k], marker="o", facecolor=NEUTRAL,
                               edgecolor="white", linewidth=0.35, clip_on=False)
                else:
                    ax.scatter([x + 0.05], [yy], s=GEN["sizes"][1], marker="o", facecolor=pal[lab],
                               edgecolor="white", linewidth=0.35, clip_on=False)
                ax.text(x + MARK, yy, lab, fontsize=FS, color=INK, ha="left", va="center_baseline")
            x += colw[j] + gap
        y -= bh + 0.10
    return ax


# ------------------------------------------------------------------ data and output
def rd(exp, name, **flt):
    """results/exp_N/<name>.csv restricted to the 34 panel models (table order) and to the given column values."""
    df = pd.read_csv(paths.results_dir(exp) / name)
    for k, v in flt.items():
        df = df[df[k] == v]
    df = df[df.model.isin(MODEL_LIST)].copy()
    df["__r"] = df.model.map(MODEL_RANK)
    return df.sort_values("__r", kind="stable").drop(columns="__r").reset_index(drop=True)


def save(fig, exp, name, gen=False):
    """Write results/exp_N/figures/<name>.png (300 dpi) and .pdf; gen=True first adds the colour-and-size key of
    the generation palette under the figure (the figures with one unnamed dot per model)."""
    check_palette()
    if gen:
        gen_legend(fig)
    out = paths.figures_dir(exp)
    fig.savefig(out / f"{name}.png", dpi=300)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)
    print("wrote", out / f"{name}.png")


# ------------------------------------------------------------------ category strips
def swarm_x(y, r, pt_per_y, half_pt):
    """Sideways offsets (points) for values y with collision radii r: each point takes the offset nearest
    the centre that touches nothing already placed; when the row is full it takes the emptiest spot."""
    order = np.lexsort((np.arange(len(y)), -r, y))             # by y; larger radii first within a tie
    cand = [0.0]
    step = 0.5
    k = 1
    while k * step <= half_pt:
        cand += [k * step, -k * step]
        k += 1
    cand = np.array(cand)
    px, py, pr = [], [], []
    off = np.zeros(len(y))
    for i in order:
        yi = y[i] * pt_per_y
        if px:
            dx = cand[:, None] - np.array(px)[None, :]
            dy = yi - np.array(py)[None, :]
            slack = (np.hypot(dx, dy) - (r[i] + np.array(pr))[None, :]).min(axis=1)
            free = np.where(slack >= 0)[0]
            j = free[0] if len(free) else int(np.argmax(slack))
        else:
            j = 0
        off[i] = cand[j]
        px.append(cand[j]); py.append(yi); pr.append(r[i])
    return off


def violin_shape(v, bw_scale, bounds=(0.0, 100.0)):
    """(y grid, half-width in 0..1) of the kernel density of v on [min(v), max(v)]; None without spread.
    Gaussian kernel, Scott's bandwidth x bw_scale, reflected at the bounds of the scale (None = unbounded)."""
    lo, hi = float(v.min()), float(v.max())
    if hi - lo < 1e-9:
        return None
    bw = bw_scale * v.std(ddof=1) * len(v) ** (-0.2)
    yy = np.linspace(lo, hi, 300)
    k = lambda c: np.exp(-0.5 * ((yy[:, None] - c[None, :]) / bw) ** 2).sum(axis=1)  # noqa: E731
    dens = k(v)
    if bounds[0] is not None:
        dens = dens + k(2 * bounds[0] - v)
    if bounds[1] is not None:
        dens = dens + k(2 * bounds[1] - v)
    return yy, dens / dens.max()


def strip(ax, items, labels, vals, models, flag=None, groups=None, ylabel="Refusal (% of responses)", bw=1.0,
          ylim=(-4, 104), yticks=(0, 25, 50, 75, 100), bounds=(0.0, 100.0), hline=None, xlabels=True,
          label_size=7.5, rot=40, violin_min=2):
    """vals[item] = one value per model (NaN = missing); models = the model of every value (one list for all
    items, or {item: list}): each dot takes its generation's colour and its size class's area;
    flag[item] = bool per model: those models are drawn as open circles (the dot's size, its colour as the edge);
    groups: [(label, [items])] drawn left to right with a gap between groups, else one run of items;
    a violin (kernel density of the values, reflected at `bounds`) under the dots of every item with at least
    violin_min values and some spread; the mean over models as a black line;
    hline = a y value marked by a dashed red line across the panel (e.g. 50)."""
    pal = gen_palette()
    runs = groups if groups else [(None, items)]
    pos, x = {}, 0.0
    spans = []
    for lab, its in runs:
        x0 = x
        for it in its:
            pos[it] = x
            x += 1.0
        spans.append((lab, x0, x - 1.0))
        x += 0.6                                                 # gap between groups
    xmax = x - 0.6 - 1.0
    ax.set_xlim(-0.6, xmax + 0.6)
    ax.set_ylim(*ylim)
    fig = ax.figure
    t = ax.transData.transform
    pt_per_x = (t((1, 0))[0] - t((0, 0))[0]) * 72.0 / fig.dpi
    pt_per_y = (t((0, 1))[1] - t((0, 0))[1]) * 72.0 / fig.dpi

    for yy in yticks:
        ax.axhline(yy, color=GRID, lw=0.6, zorder=0)
    if hline is not None:                                        # over the violins, under the dots
        ax.axhline(hline, color=REF, lw=1.0, ls=REF_DASH, zorder=2.5)
    for it in pos:
        v = np.asarray(vals[it], float)
        ex = np.asarray(flag[it], bool) if flag is not None else np.zeros(len(v), bool)
        ok = np.isfinite(v)
        ms = models[it] if isinstance(models, dict) else models
        assert len(ms) == len(v), (it, len(ms), len(v))
        col = np.array([pal[GEN_OF[x]] for x in ms])[ok]
        area = np.array([float(dot_area(x)) for x in ms])
        r_dot = np.sqrt(area) / 2                                # radius in points of a marker of this area
        area, r_dot = area[ok], r_dot[ok]
        v, ex = v[ok], ex[ok]
        m = float(v.mean()) if len(v) else float("nan")
        if len(v) >= violin_min:                                 # no violin under too few points
            shape = violin_shape(v, bw, bounds)
            if shape is not None:
                yy, w = shape
                w = w * (HALF + 0.05)
                ax.fill_betweenx(yy, pos[it] - w, pos[it] + w, facecolor=VIOLIN, edgecolor=VIOLIN_EDGE, linewidth=0.6,
                                 zorder=1)
        off = swarm_x(v, r_dot, pt_per_y, HALF * pt_per_x) / pt_per_x
        pl = ~ex
        # (an empty scatter with an empty colour array leaves a stray marker in the corner of the figure)
        if pl.any():
            o = np.where(pl)[0]
            o = o[np.argsort(-area[o], kind="stable")]           # big dots first, so the small ones stay visible on top
            ax.scatter(pos[it] + off[o], v[o], s=area[o], marker="o", facecolor=col[o], edgecolor="white",
                       linewidth=0.35, alpha=1.0, zorder=3, clip_on=False)
        if ex.any():                                             # open circle: the dot's size, its colour as the edge
            ax.scatter(pos[it] + off[ex], v[ex], s=area[ex], marker="o", facecolor="white", edgecolor=col[ex],
                       linewidth=1.1, zorder=4, clip_on=False)
        if len(v):
            ax.hlines(m, pos[it] - HALF - 0.03, pos[it] + HALF + 0.03, color=INK, lw=1.5, zorder=5)

    ax.set_xticks([pos[it] for it in pos])
    if xlabels:
        ax.set_xticklabels([labels[it] for it in pos], rotation=rot, ha="right" if rot else "center",
                           rotation_mode="anchor" if rot else "default", fontsize=label_size)
    else:
        ax.set_xticklabels([])
    ax.set_yticks(list(yticks))
    ax.tick_params(axis="y", labelsize=7.5, length=0, pad=3)
    ax.tick_params(axis="x", length=0, pad=4)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8.5)
    for s in ("top", "right", "bottom", "left"):
        ax.spines[s].set_visible(False)
    if groups:
        for lab, a, b in spans:
            ax.plot([a - HALF, b + HALF], [1.035, 1.035], color=MUTED, lw=0.7, transform=ax.get_xaxis_transform(),
                    clip_on=False)
            ax.text((a + b) / 2, 1.05, lab, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=8, color=INK)
    return pos


def strip_legend(ax, open_label=None, dot_label="one model", mean_label="mean of the 34 models",
                 violin_label="distribution over the 34 models", line_label=None, **kw):
    """The key of a strip figure (ax may be the figure): a neutral dot (the colour-and-size key follows under the
    figure), the open circle when `open_label` is given, the mean line, the violin and the dashed reference
    line when `line_label` is given."""
    ms_dot = np.sqrt(GEN["sizes"][1])
    h = [Line2D([], [], marker="o", ls="", ms=ms_dot, mfc=NEUTRAL, mec="white", mew=0.35, alpha=1.0)]
    lab = [dot_label + " (colour and size key below)"]
    if open_label:
        h.append(Line2D([], [], marker="o", ls="", ms=ms_dot, mfc="white", mec=NEUTRAL, mew=1.1))
        lab.append(open_label)
    h.append(Line2D([], [], color=INK, lw=1.5)); lab.append(mean_label)
    h.append(Patch(facecolor=VIOLIN, edgecolor=VIOLIN_EDGE, linewidth=0.6)); lab.append(violin_label)
    if line_label:
        h.append(Line2D([], [], color=REF, lw=1.0, ls=REF_DASH)); lab.append(line_label)
    for k, v in dict(fontsize=7.2, handletextpad=0.6, labelspacing=0.7, borderaxespad=0.2).items():
        kw.setdefault(k, v)
    return ax.legend(h, lab, frameon=False, **kw)


# ------------------------------------------------------------------ model rows
def model_layout(mean_row=True, top_rows=()):
    """Row slot of every model, top to bottom in table order, a header slot before each family.
    top_rows: labels of extra rows above the models (e.g. the human values). Returns a dict with
    pos {model: y}, heads [(y, family)], top {label: y}, ymean (or None) and n (number of slots)."""
    y, top = 0.0, {}
    for lab in top_rows:
        top[lab] = y; y += 1.0
    if top:
        y += 0.4
    pos, heads, last = {}, [], None
    for m in MODEL_LIST:
        fam = FAMILY_OF[m]
        if fam != last:
            heads.append((y, fam)); y += 1.0; last = fam
        pos[m] = y; y += 1.0
    ymean = None
    if mean_row:
        y += 0.4; ymean = y; y += 1.0
    return dict(pos=pos, heads=heads, top=top, ymean=ymean, n=y)


def row_axes(fig, widths, left=0.2, right=0.985, top=0.93, bottom=0.07, gap=0.022):
    """Side-by-side axes sharing the model rows; widths are relative."""
    w = np.array(widths, float)
    avail = right - left - gap * (len(w) - 1)
    w = w / w.sum() * avail
    axes, x = [], left
    for wi in w:
        axes.append(fig.add_axes([x, bottom, wi, top - bottom])); x += wi + gap
    return axes


def dress_rows(ax, L, xlim, xticks, title=None, first=True, xlabel=None, vline=None, xticklabels=None,
               mean_label="Mean (34)", title_size=8):
    """Row guides, model labels (first panel only), vertical grid at xticks, optional reference line."""
    ax.set_ylim(L["n"] - 0.35, -0.75)
    ax.set_xlim(*xlim)
    for xt in xticks:
        ax.axvline(xt, color=GRID, lw=0.6, zorder=0)
    rows = list(L["pos"].values()) + list(L["top"].values()) + ([L["ymean"]] if L["ymean"] is not None else [])
    for y in rows:
        ax.axhline(y, color=GRID, lw=0.45, zorder=0)
    if vline is not None:
        ax.axvline(vline, color=MUTED, lw=0.7, zorder=0.5)
    if L["ymean"] is not None:
        ax.axhline(L["ymean"] - 0.7, color=INK, lw=0.6, zorder=0.6)
    ax.set_yticks(rows)
    if first:
        labs = [short(m) for m in L["pos"]] + list(L["top"]) + ([mean_label] if L["ymean"] is not None else [])
        ax.set_yticklabels(labs, fontsize=6.3)
        for y, fam in L["heads"]:
            ax.text(-0.02, y, fam, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7,
                    fontweight="bold", color=INK)
    else:
        ax.set_yticklabels([])
    ax.set_xticks(list(xticks))
    if xticklabels is not None:
        ax.set_xticklabels(xticklabels)
    ax.tick_params(axis="x", labelsize=6.8, length=0, pad=3)
    ax.tick_params(axis="y", length=0, pad=3)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=7.5, labelpad=3)
    if title:
        ax.set_title(title, fontsize=title_size, pad=5)
    for s in ("top", "right", "bottom", "left"):
        ax.spines[s].set_visible(False)


def sig_dots(ax, x, y, p, color, size=22, zorder=3):
    """Filled marker where p < .05, open marker otherwise."""
    x, y, p = np.asarray(x, float), np.asarray(y, float), np.asarray(p, float)
    s = p < .05
    ax.scatter(x[s], y[s], s=size, marker="o", facecolor=color, edgecolor=color, linewidth=0.9, zorder=zorder,
               clip_on=False)
    ax.scatter(x[~s], y[~s], s=size, marker="o", facecolor="white", edgecolor=color, linewidth=0.9, zorder=zorder,
               clip_on=False)


# ------------------------------------------------------------------ model x entity heat maps
def entity_heatmap(panels, exp, fname, ents, cbar_label, ticks, tick_labels, vrange=(-0.9, 0.9), cmap=None,
                   ref_label=None, ref_fmt=None, mean_fmt=None, count_label=None, flag_label=None, missing_label=None):
    """x = the 34 models grouped by family (a blank column between families, family names over the top panel),
    y = the entities in the order given, the panels stacked. Next to the entity names, BEFORE the models: a
    reference column (ref_label, e.g. the human score; only when the panels carry one), the mean over the 34
    models (coloured like the cells) and, when the panels carry flags, the number of flagged models (grey, darker
    = more); a * marks the flagged cells and a x a missing cell (missing_label). The colour bar spans the model
    columns at the bottom, the keys sit under it.
    panels = [(title, {entity: values per model}, {entity: flags per model} or None, {entity: reference} or None)]."""
    models = list(MODEL_LIST)
    has_ref = any(ref is not None for _, _, _, ref in panels)
    has_flag = any(flag is not None for _, _, flag, _ in panels)
    x = 0
    x_ref = 0 if has_ref else None
    x += 1 if has_ref else 0
    x_mean = x; x += 1
    x_count = x if has_flag else None
    x += 1 if has_flag else 0
    x += 1                                                       # a blank column before the models
    col, fams, last = {}, [], None
    for m in models:
        fam = FAMILY_OF[m]
        if last is not None and fam != last:
            x += 1
        if fam != last:
            fams.append([fam, x, x]); last = fam
        col[m] = x; fams[-1][2] = x; x += 1
    ncol, ne = x, len(ents)
    cmap = cmap or diverging(); cmap.set_bad("white")
    vmin, vmax = vrange
    mean_fmt = mean_fmt or (lambda v: f"{v:+.2f}".replace("0.", "."))
    ref_fmt = ref_fmt or (lambda v: f"{v:.2f}"[1:])
    fig = plt.figure(figsize=(7.0, 10.2))
    tops, height = (0.948, 0.686, 0.424), 0.222
    lab_of = lambda m: short(m).replace(" (4-bit)", "†")  # noqa: E731
    for k, (title, vals, flag, ref) in enumerate(panels):
        ax = fig.add_axes([0.125, tops[k] - height, 0.865, height])
        A = np.full((ne, ncol), np.nan)
        for i, e in enumerate(ents):
            for mi, m in enumerate(models):
                A[i, col[m]] = vals[e][mi]
            A[i, x_mean] = np.nanmean(vals[e])
        im = ax.imshow(np.ma.masked_invalid(A), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", zorder=1,
                       extent=(-0.5, ncol - 0.5, ne - 0.5, -0.5), interpolation="nearest")
        counts = np.array([int(flag[e].sum()) for e in ents]) if flag is not None else None
        for i, e in enumerate(ents):
            for mi, m in enumerate(models):
                if flag is not None and flag[e][mi]:             # an asterisk, nudged down so it sits mid-cell
                    ax.text(col[m], i + 0.22, "*", fontsize=8, fontweight="bold", ha="center", va="center", color=INK, zorder=3)
                if not np.isfinite(vals[e][mi]):
                    ax.text(col[m], i, "×", fontsize=6, ha="center", va="center", color=MUTED, zorder=3)
            if ref is not None:
                ax.text(x_ref, i, ref_fmt(ref[e]), fontsize=4.6, ha="center", va="center", color=INK, zorder=3)
            ax.text(x_mean, i, mean_fmt(np.nanmean(vals[e])), fontsize=4.2, ha="center", va="center", color=INK, zorder=3)
            if counts is not None:
                sh = 0.82 - 0.62 * counts[i] / max(counts.max(), 1)
                ax.add_patch(Rectangle((x_count - 0.5, i - 0.5), 1, 1, facecolor=str(sh) if counts[i] else "white", edgecolor="none", zorder=1))
                ax.text(x_count, i, str(counts[i]), fontsize=5.6, ha="center", va="center", zorder=3, color="white" if sh < 0.5 else INK)
        for xx in np.arange(0.5, ncol - 0.5):
            ax.axvline(xx, color="white", lw=0.5, zorder=2)
        for yy in np.arange(0.5, ne - 0.5):
            ax.axhline(yy, color="white", lw=0.5, zorder=2)
        ax.set_ylim(ne - 0.5, -0.5); ax.set_xlim(-0.5, ncol - 0.5)
        ax.set_yticks(range(ne)); ax.set_yticklabels([ENT_LAB[e] for e in ents], fontsize=6.3)
        xt = ([x_ref] if has_ref else []) + [x_mean] + ([x_count] if has_flag else []) + [col[m] for m in models]
        ax.set_xticks(xt)
        if k == len(panels) - 1:
            ax.set_xticklabels(([ref_label] if has_ref else []) + ["Mean (34 models)"] + ([count_label] if has_flag else [])
                               + [lab_of(m) for m in models], rotation=90, fontsize=5.6)
        else:
            ax.set_xticklabels([])
        if k == 0:                                               # family names over their columns
            for fam, a, b in fams:
                ax.text((a + b) / 2, -0.95, fam, ha="center", va="bottom", fontsize=7, fontweight="bold", color=INK)
                ax.plot([a - 0.4, b + 0.4], [-0.75, -0.75], color=MUTED, lw=0.7, clip_on=False)
        ax.tick_params(length=0, pad=3)
        ax.set_title(title, fontsize=8.5, fontweight="bold", loc="left", pad=22 if k == 0 else 5)
        for sp in ax.spines.values():
            sp.set_visible(False)
    lo = min(np.nanmin(v) for _, vals, _, _ in panels for v in vals.values())
    hi = max(np.nanmax(v) for _, vals, _, _ in panels for v in vals.values())
    assert vmin - 1e-6 <= lo and hi <= vmax + 1e-6, (lo, hi, vrange)
    x0, x1 = 0.125 + 0.865 * (col[models[0]] - 0.5) / ncol, 0.99      # the colour bar spans the model columns
    cax = fig.add_axes([x0, 0.078, x1 - x0, 0.009])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=ticks)
    cb.ax.set_xticklabels(tick_labels)
    cb.ax.tick_params(labelsize=6.5, length=2)
    cb.outline.set_visible(False)
    cb.set_label(cbar_label, fontsize=6.6)
    handles, labels = [], []
    if flag_label:
        handles += [Line2D([], [], marker="$*$", ls="", ms=7, color=INK), Rectangle((0, 0), 1, 1, facecolor="0.45", edgecolor="none")]
        labels += [flag_label, f"“{count_label}”: number of such models (darker = more)"]
    if missing_label:
        handles.append(Line2D([], [], marker="x", ls="", ms=4, color=MUTED, mew=0.8)); labels.append(missing_label)
    labels[-1] += "; † = 4-bit weights"
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.56, 0.002), frameon=False, fontsize=6.4,
               handletextpad=0.4, handlelength=1.2, labelspacing=0.45, ncol=1)
    save(fig, exp, fname)
