"""Helpers for the per-experiment table scripts (code/exp*/N_tables.py).

Each table script rebuilds the tables of the paper from the analysis CSVs and writes them as
CSV files to results/exp_N/tables/<name>.csv, with the captions in captions.json and every
statistic quoted in the paper's prose in numbers.json (keyed as in the manuscript source).

Cell texts use a small markup (_{x} subscript, ^{x} superscript, *x* italic, **x** bold) that is
flattened to plain text for CSV; a two-line cell (a statistic with its p-value, or a mean with its SD,
underneath) becomes "r (p)" / "mean (SD)". captions.json records, for every table, its caption and where
it appears in the paper (PAPER below: Tables 1-6 of the main text, Supplementary Tables S1-S33, or the
data drawn in one of Figures 3-26).
Conventions: rows ordered family -> generation (oldest -> newest) -> size (utils.models);
significance = raw p < .05, one-tailed where directional, no correction; means reported with
medians; the stimulus set is always the verbatim Gray et al. descriptions.
"""
import csv
import json
import re

import numpy as np
import pandas as pd

from . import paths
from .models import (MODEL_LIST, MODEL_RANK, SHORT, SIZE_OF, QUANT4, FAMILY_GEN_ROWS, SIZE_HEADERS, FAMILY_OF,
                     GEN_OF, FAMILIES, GENERATIONS, SIZE_LAB, ENT_LAB, JUDG_LAB, ordered, short, gen_size_grid,
                     by_rank)

MODELS = list(MODEL_LIST)
RANK = dict(MODEL_RANK)
ENT_ORDER = list(ENT_LAB)
# entity names as they read inside a sentence
PROSE = {"dead_woman": "the dead woman", "frog": "the frog", "robot": "the robot", "fetus": "the fetus",
         "pvs_patient": "the PVS patient", "god": "God", "dog": "the dog", "chimpanzee": "the chimpanzee",
         "baby": "the baby", "girl": "the girl", "adult_woman": "the adult woman", "adult_man": "the adult man",
         "you_self": "the self"}
HUMAN_SELF = (0.76, 0.92)
GRAY_R = {("E", "harm"): 0.85, ("A", "harm"): 0.26, ("E", "punishment"): 0.22, ("A", "punishment"): 0.82}
STARS_NOTE = "^{*}p < .05, ^{**}p < .01, ^{***}p < .001"
BIT = "(4-bit) marks 70B-class models run with 4-bit weights."
# notes shared by the four mean-rating tables of the supplement (S1, S2, S21, S22)
RATING_NOTE_N = "a superscript gives the number of models contributing when fewer than 34"
RATING_ORDER_NOTE = ("Rows are ordered by the human Combined mind score (Gray et al. 2007), ascending, as in the entity heat "
                     "maps of the main text.")

# Where each generated table appears in the paper (V5 numbering: Tables 1-6 in the main text, Supplementary
# Tables S1-S33, Figures 1-26). "Figure n" = the CSV holds the numbers drawn in that figure; a table listed with
# a figure only is not printed as a table anywhere in the paper.
PAPER = {
    "exp1_refusal_overview": "Table 1",
    "moral_prompts": "Table 2",
    "exp3_refusal_overview": "Table 3",
    "exp4_stimuli": "Table 4",
    "rsa_models": "Table 5",
    "exp4_size": "Table 6",
    "expS1_ratings_logit": "Supplementary Table S1",
    "expS1_ratings_generation": "Supplementary Table S2",
    "exp1_refusal_by_entity": "Supplementary Table S3; data of Figure 3A",
    "exp1_refusal_by_capacity": "Supplementary Table S4; data of Figure 3B",
    "expS1_refusal_entity_matrix": "Supplementary Table S5",
    "expS1_refusal_capacity_matrix": "Supplementary Table S6",
    "expS1_axis_generation": "Supplementary Table S7",
    "expS1_procrustes_generation": "Supplementary Table S8",
    "exp1_axis_logit": "Supplementary Table S9; data of Figure 4",
    "exp1_procrustes_logit": "Supplementary Table S10; data of Figure 5",
    "exp1_influence": "Supplementary Table S11",
    "exp1_entity_influence_avg": "Supplementary Table S12; data of Figure 6",
    "exp1_entity_flagged": "Supplementary Table S13",
    "exp1_entity_summary": "Supplementary Table S14; data of Figure 7",
    "expS1_zmatrix_C": "Supplementary Table S15",
    "expS1_zmatrix_E": "Supplementary Table S16",
    "expS1_zmatrix_A": "Supplementary Table S17",
    "exp1_self_logit": "Supplementary Table S18",
    "expS1_self_generation": "Supplementary Table S19",
    "exp2_rsa": "Supplementary Table S20",
    "expS3_ratings_logit": "Supplementary Table S21",
    "expS3_ratings_generation": "Supplementary Table S22",
    "exp3_refusal_by_entity": "Supplementary Table S23; data of Figure 9A",
    "exp3_refusal_by_judgment": "Supplementary Table S24; data of Figure 9B",
    "expS3_refusal_entity_matrix": "Supplementary Table S25",
    "expS3_refusal_judgment_matrix": "Supplementary Table S26",
    "exp3_composite_human": "Supplementary Table S27; data of Figure 10A",
    "exp3_composite": "Supplementary Table S28; data of Figure 10B",
    "expS3_moral_grid": "Supplementary Table S29",
    "exp3_typology": "Supplementary Table S30; data of Figure 11",
    "exp3_human": "Supplementary Table S31; data of Figure 12",
    "exp3_entity_means": "Supplementary Table S32; data of Figure 13",
    "expS4_entities120": "Supplementary Table S33",
    "exp4_dist_best": "data of Figure 14 (not printed as a table)",
    "exp4_llm_best": "data of Figure 15 (not printed as a table)",
    "exp4_moral_best": "data of Figure 16 (not printed as a table)",
    "exp4_family": "data of Figure 17 (not printed as a table)",
    "exp4_dist_gray": "data of Figure 18 (not printed as a table)",
    "exp4_moral_gray": "data of Figure 19 (not printed as a table)",
    "exp4_llm_gray": "data of Figure 20 (not printed as a table)",
    "exp4_dist_noself": "data of Figure 21 (not printed as a table)",
    "exp4_moral_noself": "data of Figure 22 (not printed as a table)",
    "exp4_llm_noself": "data of Figure 23 (not printed as a table)",
    "exp4_dist_set120": "data of Figure 24 (not printed as a table)",
    "exp4_moral_set120": "data of Figure 25 (not printed as a table)",
    "exp4_llm_set120": "data of Figure 26 (not printed as a table)",
}


def oxford(items, conj="and"):
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + f" {conj} " + items[-1]


def rd(name, exp, **flt):
    """Read results/exp_N/<name>, filter on column == value, order rows by the canonical model order."""
    df = pd.read_csv(paths.results_dir(exp) / name)
    for k, v in flt.items():
        df = df[df[k] == v]
    if "model" in df.columns:
        df = df[df.model.isin(MODELS)].copy()
        df["__r"] = df.model.map(RANK)
        df = df.sort_values("__r", kind="mergesort").drop(columns="__r")   # stable: file order within a model
    return df.reset_index(drop=True)


def models_of(df):
    return ordered(df.model.unique())


def mean_median(s, nd=2, signed=True):
    return fnum(s.mean(), nd, signed), fnum(s.median(), nd, signed)


def mean_sd_n(x, min_n=20):
    """Mean, SD (n − 1) and n over the finite values of x (the model dimension of a rating cell)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    assert len(x) >= min_n, len(x)
    return float(x.mean()), float(x.std(ddof=1)), int(len(x))


def sup_n(n, total=None):
    """Superscript with the number of contributing models when fewer than all of them."""
    return f"^{{{n}}}" if n < (total or len(MODELS)) else ""


def human_order():
    """The 13 entities by the human Combined mind score (Gray et al. 2007), ascending."""
    from . import coords
    h = coords.human_coords()
    return sorted(coords.ENTS, key=lambda e: (h[e].E + h[e].A) / 2)


# ------------------------------------------------------------------ formatting
MINUS = "−"


def fnum(v, nd=2, signed=False):
    if v is None or v == "" or (isinstance(v, float) and np.isnan(v)):
        return "—"
    v = float(v)
    s = f"{v:+.{nd}f}" if signed else f"{v:.{nd}f}"
    return s.replace("-", MINUS)


def fp(p):
    """p-value text: 'p < .001' / 'p = .###'."""
    if p is None or p == "" or (isinstance(p, float) and np.isnan(p)):
        return ""
    p = float(p)
    return "p < .001" if p < .001 else f"p = {p:.3f}".replace("0.", ".")


def stars(p):
    if p is None or p == "" or (isinstance(p, float) and np.isnan(p)):
        return ""
    p = float(p)
    return "^{***}" if p < .001 else "^{**}" if p < .01 else "^{*}" if p < .05 else ""


def is_sig(p):
    try:
        return float(p) < .05
    except (TypeError, ValueError):
        return False


def pct(n, d, nd=0):
    return f"{100 * n / d:.{nd}f}%" if d else "—"


# shading colours of the Word tables; kept so the table code reads the same, ignored in CSV
GREEN = "C6EFCE"
RED = "FFC7CE"
GREY = "EBEBEB"


class Cell(dict):
    """t = text (markup), bg = fill, fg = text colour, p = small second line, span = columns spanned,
    align = l/c/r override, bold/italic. Only t, p and span matter for the CSV output."""

    def __init__(self, t="", bg=None, p=None, fg=None, span=1, align=None, bold=False, italic=False):
        super().__init__(t=str(t), bg=bg, p=p, fg=fg, span=span, align=align, bold=bold, italic=italic)


def cell(text, color=None):
    return Cell(text, bg=color) if color else Cell(text)


def rcell(r, p, nd=2, signed=True, show_p=True, color_if_sig=GREEN, stacked=True):
    """Statistic with its p underneath (stacked) or significance stars inline."""
    body = fnum(r, nd, signed)
    sub = None
    if show_p and p not in ("", None) and not (isinstance(p, float) and np.isnan(p)):
        if stacked:
            sub = fp(p)
        else:
            body = body + stars(p)
    return Cell(body, bg=color_if_sig if (is_sig(p) and color_if_sig) else None, p=sub)


def rpcell(r, p, bg=None, nd=2, signed=True):
    """Statistic with its p in parentheses on the same line: '−0.66 (p = .984)'."""
    body = fnum(r, nd, signed)
    if p not in ("", None) and not (isinstance(p, float) and np.isnan(p)):
        body += f" ({fp(p)})"
    return Cell(body, bg=bg)


def shade_cell(v, vmax, text=None, hue="green", nd=0):
    """Count cell (shaded proportionally in the Word tables; plain text here)."""
    if v is None or v == "" or (isinstance(v, float) and np.isnan(v)):
        return Cell("—")
    txt = text if text is not None else (f"{float(v):.{nd}f}" if nd else f"{int(round(float(v)))}")
    return Cell(txt)


# ------------------------------------------------------------------ markup -> plain text
_TOK = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|_\{[^}]*\}|\^\{[^}]*\})")


def markup_to_text(text):
    """Left-to-right tokenizer: **x** -> x, *x* -> x, _{x} -> _x, ^{x} -> ^x (stars stay bare)."""
    out = []
    for tok in _TOK.split(str(text)):
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            out.append(tok[2:-2])
        elif tok.startswith("*") and tok.endswith("*"):
            out.append(tok[1:-1])
        elif tok.startswith("_{"):
            out.append("_" + tok[2:-1])
        elif tok.startswith("^{"):
            inner = tok[2:-1]
            out.append(inner if set(inner) <= {"*"} else "^" + inner)
        else:
            out.append(tok)
    return "".join(out)


def _cell_text(c):
    c = c if isinstance(c, Cell) else Cell(c)
    t = markup_to_text(c["t"])
    if c["p"]:
        t = f"{t} ({markup_to_text(c['p'])})"
    return t


def _flatten_header(header, ncol):
    """Header rows (cells may span columns) -> one column name per column, levels joined by ' / '."""
    hdr = header if (header and isinstance(header[0], list)) else [header]
    levels = []
    for h in hdr:
        labels, ci = [], 0
        for hc in h:
            c = hc if isinstance(hc, Cell) else Cell(hc)
            labels += [markup_to_text(c["t"])] * c["span"]
            ci += c["span"]
        labels += [""] * (ncol - len(labels))
        levels.append(labels[:ncol])
    names = []
    for j in range(ncol):
        parts = [lv[j] for lv in levels if lv[j]]
        names.append(" / ".join(dict.fromkeys(parts)))
    return names


CAPTIONS = {}


def write_table(name, caption, header, rows, align, widths=None, size=16, family_groups=None, gen_groups=None,
                notes=None, landscape=False, exp=None):
    """Write results/exp_N/tables/<name>.csv and register its caption and its place in the paper (PAPER).
    Row markers used by the Word layout ('__mid__' rules, '__group__' label rows) are dropped; family
    grouping is implicit in the model order."""
    assert exp in (1, 2, 3, 4), "write_table needs exp="
    assert name in PAPER, f"{name}: not in utils.tables.PAPER (where does it appear in the paper?)"
    ncol = len(align)
    out = [_flatten_header(header, ncol)]
    for r in rows:
        if r and r[0] in ("__mid__", "__group__"):
            continue
        cells, ci = [], 0
        for cc in r:
            c = cc if isinstance(cc, Cell) else Cell(cc)
            cells.append(_cell_text(c))
            cells += [""] * (c["span"] - 1)
            ci += c["span"]
        cells += [""] * (ncol - len(cells))
        out.append(cells[:ncol])
    path = paths.tables_dir(exp) / f"{name}.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(out)
    CAPTIONS.setdefault(exp, {})[name] = {"caption": markup_to_text(caption),
                                         "notes": markup_to_text(notes) if notes else None,
                                         "paper": PAPER[name]}
    return path


def write_captions(exp):
    path = paths.tables_dir(exp) / "captions.json"
    path.write_text(json.dumps(CAPTIONS.get(exp, {}), indent=1, ensure_ascii=False))
    return path


# ------------------------------------------------------------------ numbers.json
class Numbers:
    """Collects the statistics the paper's prose cites, keyed as in the manuscript source."""

    def __init__(self, exp):
        self.exp = exp
        self.items = {}

    def __call__(self, key, value):
        assert re.fullmatch(r"[A-Za-z0-9]+", key), key
        self.items[key] = str(value)

    def write(self):
        path = paths.tables_dir(self.exp) / "numbers.json"
        path.write_text(json.dumps(self.items, indent=1, ensure_ascii=False))
        return path
