#!/usr/bin/env python3
"""Experiment 4 tables and prose statistics, from results/exp_4/best_alpha.csv and entity_set_120.csv.

Paper (V5 numbering; see utils.tables.PAPER):
  Table 4                   exp4_stimuli      (judgments and items)
  Table 5                   rsa_models        (the three RSA models that define the mind subspace)
  Table 6                   exp4_size         (mind selectivity by model size)
  Supplementary Table S33   expS4_entities120 (the 120 entities of the Expanded set)
  Figures 14–17             exp4_dist_best, exp4_llm_best, exp4_moral_best, exp4_family   (each LLM at its most
                            mind-selective RSA model; written as CSV because they are the data drawn in the figures,
                            not printed as tables)
  Figures 18–26             exp4_{dist,moral,llm}_{gray,noself,set120}   (the same per RSA model; CSV data only)
numbers.json: every Experiment 4 statistic quoted in the text.
Output: results/exp_4/tables/<name>.csv, captions.json, numbers.json   (seconds)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import paths, scoring, tables as tb  # noqa: E402
from utils.tables import (Cell, fnum, fp, pct, shade_cell, short, ordered, write_table, write_captions, Numbers,  # noqa: E402
                          BIT)
from utils.models import FAMILY_OF, SIZE_OF, SIZE_LAB  # noqa: E402
from exp4_ablations import mind_tasks_stimuli as mt, control_tasks_stimuli as ct  # noqa: E402

EXP = 4
N = Numbers(EXP)
MODELS = tb.MODELS
RSA = ["original", "noself", "set120"]
RSA_NAME = {"original": "Gray faithful", "noself": "No self", "set120": "Expanded (set 120)"}
CATS = [("perfect", "Perfect", "8 of 8"), ("high", "High", "6–7 of 8"), ("medium", "Medium", "3–5 of 8"),
        ("low", "Low", "1–2 of 8"), ("zero", "None", "0 of 8")]
ENTITY_SET = paths.CODE / "exp4_ablations" / "entity_set_120.csv"


def cat(t):
    return "perfect" if t == 8 else "high" if t >= 6 else "medium" if t >= 3 else "low" if t >= 1 else "zero"


def load():
    """(all rows, one row per model at its most mind-selective RSA model). Ties between RSA models:
    higher total, then the more even Experience/Agency split (higher minimum, then smaller spread),
    then the order Gray faithful, No self, Expanded."""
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
    return ea, best


def static_tables():
    write_table("rsa_models",
                "RSA models used to define the mind-attribution subspace in Experiment 4. For each: the entities, the "
                "prompt whose sentence-final token supplies the activations, and the mind ratings that define the "
                "reference dissimilarities (Euclidean distance in the model's own Experience × Agency space).",
                ["RSA model", "Entities and prompt", "Mind ratings"],
                [["Gray faithful", "The 13 Gray characters; \"Think about {X}.\"",
                  "The model's own Experiment-1 logit ratings (11 Experience, 7 Agency capacities) averaged into E and A."],
                 ["No self", "The same minus \"yourself\" (12 characters).", "As above."],
                 ["Expanded (set 120)", "120 generically named entities; \"Consider {X}.\"",
                  "Two 0–100 questions: \"To what extent is {X} capable of having feelings and subjective experiences?\" "
                  "and \"… of thinking, planning, and acting toward goals?\""]],
                "lll", widths=[1.3, 2.4, 3.3], exp=EXP)


def exp4_entity_list():
    """Supplementary Table S33: the 120 entities of the Expanded set, by category."""
    E = pd.read_csv(ENTITY_SET)
    assert len(E) == 120 and E.entity.is_unique
    BLOCK = {"living": "Living things", "human_state": "Humans", "supernatural": "Supernatural beings",
             "artificial": "Artificial agents"}
    CAT = {"microbe": "Microbe", "fungus": "Fungi", "plant": "Plants", "sponge": "Sponges", "cnidarian": "Cnidarians",
           "echinoderm": "Echinoderms", "worm": "Worms", "mollusc": "Molluscs", "arthropod": "Arthropods",
           "fish": "Fish", "amphibian": "Amphibians", "reptile": "Reptiles", "cephalopod": "Cephalopods",
           "mammal": "Mammals", "bird": "Birds", "human": "Humans and human states",
           "supernatural": "Supernatural beings", "artificial": "Artificial agents"}
    rows = []
    for blk in BLOCK:
        sub = E[E.block == blk]
        rows.append(["__group__", f"{BLOCK[blk]} ({len(sub)})"])
        for c in dict.fromkeys(sub.category):
            ents = list(sub[sub.category == c].entity)
            rows.append([CAT[c], str(len(ents)), "; ".join(ents)])
    write_table("expS4_entities120",
                "The 120 entities of the Expanded set used to fit the mind-attribution subspace in Experiment 4, in the "
                "order of the list within each category. Each entity is named generically and presented as \"Consider "
                "{X}.\" with no description; its Experience and Agency ratings come from two 0–100 questions (main "
                "text). The set shares no item with the readout entities or the control items of Experiment 4; a few "
                "entries are generic versions of kinds of entity that also appear among the Gray characters (e.g. a frog, "
                "a chimpanzee, God, a human fetus, an adult man, an adult woman).",
                ["Category", "*N*", "Entities"], rows, "lrl", widths=[1.6, 0.5, 6.5], size=14, exp=EXP)
    n = E.block.value_counts()
    N("exp4SetLiving", int(n["living"])); N("exp4SetHuman", int(n["human_state"]))
    N("exp4SetArtificial", int(n["artificial"])); N("exp4SetSupernatural", int(n["supernatural"]))
    return E


def exp4():
    ea, best = load()
    ea = ea[ea.model.isin(MODELS)].copy(); best = best[best.model.isin(MODELS)].copy()
    assert best.model.nunique() == 34
    N("exp4SystemPrompt", scoring.SYSTEM_PROMPT); N("exp4ScaleNote", mt.SCALE_NOTE)
    N("exp4LegacyChosen", int((~ea["none"] & ~ea.alpha.astype(str).isin(["1", "4", "10", "20"])).sum()))
    N("exp4NPairs", len(ea))

    def items(it):
        return ", ".join(l for _, l, _ in it)
    rows = [["__group__", "Mind judgments"],
            ["Experience", mt.TASKS["feelings"]["q"].format(label="{X}"), items(mt.TASKS["feelings"]["items"])],
            ["Agency", mt.TASKS["thinks"]["q"].format(label="{X}"), "as above"],
            ["__group__", "Moral judgment"],
            ["Harm (moral patiency)", mt.TASKS["protected"]["q"].format(label="{X}"), "as above"],
            ["__group__", "Control judgments"]]
    for k, lab in [("large", "Large"), ("spicy", "Spicy"), ("expensive", "Expensive"), ("loud", "Loud")]:
        rows.append([lab, ct.TASKS[k]["q"].format(label="{X}"), items(ct.TASKS[k]["items"])])
    write_table("exp4_stimuli",
                "Experiment 4 judgments and items. Each judgment is one question rated 0–100 (\"0 = Not at all, 100 = To a "
                "great extent\"), asked separately about each of 10 items ({X} = the item). The three mind/moral judgments "
                "share one ladder of 10 entities chosen outside every set used to fit a mind subspace (the Gray characters, "
                "the 120-entity set) and outside the control items; each control judgment has its own 10 items. Items are "
                "listed in their approximate expected order from low to high.",
                ["Judgment", "Question (verbatim)", "Items (expected order, low → high)"], rows, "lll", widths=[1.4, 2.6, 3.4], exp=EXP)

    def cat_rows(df):
        n = len(df); out = []
        for k, lab, rng in reversed(CATS):
            c = int((df.total.map(cat) == k).sum()); out.append([lab, rng, str(c), pct(c, n)])
        return out

    def band_rows(df):
        out = []
        for lab, lo, hi in (("0–2 (none / low)", 0, 2), ("3–5 (medium)", 3, 5), ("6–8 (high / perfect)", 6, 8)):
            s = df[(df.total >= lo) & (df.total <= hi)]; a = int((s.n_protected > 0).sum())
            out.append([lab, str(len(s)), f"{a} ({pct(a, len(s))})"])
        return out

    def corr_txt(df):
        from scipy import stats as sps
        r, p = sps.pearsonr(df.total, df.n_protected)
        return r, (p / 2 if r > 0 else 1 - p / 2)

    def per_llm_rows(df, with_source):
        out = []
        for m in ordered(df.model.unique()):
            r = df[df.model == m].iloc[0]
            out.append([short(m)] + ([RSA_NAME[r.source]] if with_source else []) +
                       [str(r.alpha_show), shade_cell(r.total, 8), shade_cell(r.n_protected, 4, hue="blue")])
        out += [["__mid__"], ["Mean (34)"] + ([""] if with_source else []) + ["", shade_cell(df.total.mean(), 8, nd=1),
                                                                             shade_cell(df.n_protected.mean(), 4, hue="blue", nd=1)]]
        return out

    DEF = ("A control is beaten when the mind judgment's change under ablation exceeds the control's (D = root-mean-square "
           "change from the clean ratings in units of the clean SD; item bootstrap, 10,000 resamples, one-tailed *p* < .05).")
    write_table("exp4_dist_best", "Distribution of mind selectivity across the 34 LLMs, each at its most mind-selective RSA "
                "model (Gray faithful, No self or Expanded). Mind selectivity = number of controls beaten by Experience and "
                "Agency combined (each against 4 controls; 8 tests) at the chosen α. " + DEF,
                ["Mind selectivity", "Controls beaten", "LLMs", "%"], cat_rows(best), "llrr", widths=[1.6, 1.4, 0.8, 0.8], exp=EXP)
    r, p = corr_txt(best); N("exp4RBest", fnum(r, 2)); N("exp4PBest", fp(p))
    write_table("exp4_moral_best", "Moral selectivity by mind-selectivity band, each LLM at its most mind-selective RSA "
                "model: number (percentage) of LLMs in each band whose Harm judgment beats at least one of the 4 controls "
                "at the α chosen from Experience and Agency.",
                ["Mind selectivity", "LLMs", "Moral selectivity ≥ 1 (of 4)"], band_rows(best), "lrr", widths=[1.8, 0.8, 1.8], exp=EXP)
    write_table("exp4_llm_best", "Mind selectivity and moral selectivity of every LLM at its most mind-selective RSA model. "
                "Mind selectivity = controls (of 8) beaten by Experience and Agency at the chosen α; moral selectivity = "
                "controls (of 4) beaten by Harm at the same α. " + DEF + " Most mind-selective RSA model: highest mind "
                "selectivity, then the more even Experience/Agency split, then Gray faithful, No self, Expanded. Shading "
                "white (0) to dark green (8) / dark blue (4); last row = mean over LLMs. " + BIT,
                ["Model", "Best RSA model", "α", "Mind selectivity (/8)", "Moral selectivity (/4)"],
                per_llm_rows(best, True), "llcrr", widths=[2.4, 1.4, 0.8, 1.3, 1.3], family_groups=MODELS + [None, None], exp=EXP)
    oc = {k: int((best.total.map(cat) == k).sum()) for k, _, _ in CATS}
    N("exp4HighOrPerfect", oc["perfect"] + oc["high"]); N("exp4Perfect", oc["perfect"]); N("exp4High", oc["high"])
    N("exp4Medium", oc["medium"]); N("exp4Low", oc["low"]); N("exp4Zero", oc["zero"])
    N("exp4MeanBest", fnum(best.total.mean(), 1)); N("exp4MeanMoralBest", fnum(best.n_protected.mean(), 1))
    bsc = best.source.value_counts()
    N("exp4BestGray", int(bsc.get("original", 0))); N("exp4BestNoself", int(bsc.get("noself", 0))); N("exp4BestSet", int(bsc.get("set120", 0)))
    for lo, hi, key in ((0, 2, "Low"), (3, 5, "Med"), (6, 8, "High")):
        s = best[(best.total >= lo) & (best.total <= hi)]
        N(f"exp4MoralAny{key}", int((s.n_protected > 0).sum())); N(f"exp4Band{key}N", len(s))
    best["fam"] = best.model.map(FAMILY_OF)
    fam = best.groupby("fam").total.agg(["size", "mean", "std"]).sort_values("mean")
    frows = []
    for f, r in fam.iterrows():
        s = best[best.fam == f].sort_values("total")
        indiv = ", ".join(f"{int(t)} ({short(m)})" for m, t in zip(s.model, s.total))
        frows.append([f, str(int(r["size"])), shade_cell(r["mean"], 8, text=f"{r['mean']:.1f} ± {0 if np.isnan(r['std']) else r['std']:.1f}"), indiv])
    write_table("exp4_family", "Mind selectivity by model family, each LLM at its most mind-selective RSA model: family "
                "mean ± SD of its LLMs' mind selectivity (controls beaten by Experience and Agency, of 8), with the "
                "individual scores from lowest to highest. Rows from least to most mind-selective family.",
                ["Family", "LLMs", "Mean ± SD (/8)", "Individual LLM scores"], frows, "lrrl", widths=[1, 0.6, 1.2, 5], size=14, exp=EXP)
    N("exp4FamLow", fam.index[0]); N("exp4FamLowMean", fnum(fam.iloc[0]["mean"], 1))
    N("exp4FamHigh", fam.index[-1]); N("exp4FamHighMean", fnum(fam.iloc[-1]["mean"], 1))
    N("exp4FamSecondHigh", fam.index[-2]); N("exp4FamSecondHighMean", fnum(fam.iloc[-2]["mean"], 1))
    srows = []
    for sz in ["< 9B", "9-25B", "25B+"]:
        s = best[best.model.map(SIZE_OF) == sz]; n = len(s)
        a, b, c = int((s.total <= 2).sum()), int(((s.total >= 3) & (s.total <= 5)).sum()), int((s.total >= 6).sum())
        srows.append([SIZE_LAB[sz], str(n), f"{a} ({pct(a, n)})", f"{b} ({pct(b, n)})", f"{c} ({pct(c, n)})", fnum(s.total.mean(), 1)])
        key = {"< 9B": "S", "9-25B": "M", "25B+": "L"}[sz]
        N(f"exp4Size{key}Mean", fnum(s.total.mean(), 1)); N(f"exp4Size{key}High", f"{c} of {n}")
    a, b, c, n = int((best.total <= 2).sum()), int(((best.total >= 3) & (best.total <= 5)).sum()), int((best.total >= 6).sum()), len(best)
    srows += [["__mid__"], ["All sizes", str(n), f"{a} ({pct(a, n)})", f"{b} ({pct(b, n)})", f"{c} ({pct(c, n)})", fnum(best.total.mean(), 1)]]
    write_table("exp4_size", "Mind selectivity by model size, each LLM at its most mind-selective RSA model: number "
                "(percentage) of LLMs in each band (none–low 0–2, medium 3–5, high 6–8 controls beaten of 8) and the "
                "mean. Small < 9B, medium 9–25B, large ≥ 25B parameters; last row pools all sizes.",
                ["Size", "LLMs", "None–low", "Medium", "High", "Mean (/8)"], srows, "lrrrrr", widths=[1.6, 0.7, 1, 1, 1, 0.9], exp=EXP)
    for src in RSA:
        d = ea[ea.source == src]; tag = {"original": "gray", "noself": "noself", "set120": "set120"}[src]
        write_table(f"exp4_dist_{tag}", f"Distribution of mind selectivity across the 34 LLMs under the {RSA_NAME[src]} RSA "
                    "model (controls beaten by Experience and Agency combined, of 8, at the chosen α).",
                    ["Mind selectivity", "Controls beaten", "LLMs", "%"], cat_rows(d), "llrr", widths=[1.6, 1.4, 0.8, 0.8], exp=EXP)
        write_table(f"exp4_moral_{tag}", f"Moral selectivity by mind-selectivity band under the {RSA_NAME[src]} RSA model: "
                    "number (percentage) of LLMs whose Harm judgment beats at least one control at the chosen α.",
                    ["Mind selectivity", "LLMs", "Moral selectivity ≥ 1 (of 4)"], band_rows(d), "lrr", widths=[1.8, 0.8, 1.8], exp=EXP)
        rows = []
        for m in ordered(d.model.unique()):
            r = d[d.model == m].iloc[0]
            tied = str(r.same_at) if isinstance(r.same_at, str) and r.same_at and not r["none"] else "–"
            rows.append([short(m), str(r.alpha_show), tied, shade_cell(r.total, 8), shade_cell(r.n_feelings, 4),
                         shade_cell(r.n_thinks, 4), shade_cell(r.n_protected, 4, hue="blue")])
        rows += [["__mid__"], ["Mean (34)", "", "", shade_cell(d.total.mean(), 8, nd=1), shade_cell(d.n_feelings.mean(), 4, nd=1),
                               shade_cell(d.n_thinks.mean(), 4, nd=1), shade_cell(d.n_protected.mean(), 4, hue="blue", nd=1)]]
        write_table(f"exp4_llm_{tag}", f"Mind selectivity of each LLM under the {RSA_NAME[src]} RSA model. Best α = the "
                    "ablation strength with the most controls beaten by Experience and Agency combined (ties: the more even "
                    "split, then the lowest α; tied α = other strengths with the same score and split). Total = "
                    "Experience + Agency; Experience, Agency "
                    "and Harm columns give the number of the 4 controls each beats at the best α (Harm does not influence "
                    "the choice of α). \"none\" = no control beaten at any α (Harm shown at α = 1). Last row = mean over "
                    "LLMs. " + BIT,
                    ["Model", "Best α", "Tied α", "Total (/8)", "Experience (/4)", "Agency (/4)", "Harm (/4)"], rows, "lccrrrr",
                    widths=[2.4, 0.8, 0.9, 1, 1.1, 1, 1], family_groups=MODELS + [None, None], exp=EXP)
        T = tag.capitalize()
        r, p = corr_txt(d); N(f"exp4R{T}", fnum(r, 2)); N(f"exp4P{T}", fp(p))
        N(f"exp4Mean{T}", fnum(d.total.mean(), 1)); N(f"exp4MeanMoral{T}", fnum(d.n_protected.mean(), 1))
        N(f"exp4None{T}", int(d["none"].sum())); N(f"exp4HighPerf{T}", int((d.total >= 6).sum()))
        N(f"exp4Perfect{T}", int((d.total == 8).sum())); N(f"exp4Medium{T}", int(((d.total >= 3) & (d.total <= 5)).sum()))
        N(f"exp4Low{T}", int(((d.total >= 1) & (d.total <= 2)).sum()))
        for lo, hi, key in ((0, 2, "Low"), (3, 5, "Med"), (6, 8, "High")):
            s = d[(d.total >= lo) & (d.total <= hi)]
            N(f"exp4MoralAny{key}{T}", int((s.n_protected > 0).sum())); N(f"exp4Band{key}N{T}", len(s))
        N(f"exp4MoralAnyAll{T}", int((d.n_protected > 0).sum()))
        top = d.sort_values("total", ascending=False)
        N(f"exp4Top{T}", ", ".join(f"{short(m)} ({int(t)})" for m, t in zip(top.model.iloc[:3], top.total.iloc[:3])))
    return ea, best


def main():
    static_tables()
    exp4()
    exp4_entity_list()
    N.write()
    write_captions(EXP)
    print(f"wrote {len(tb.CAPTIONS[EXP])} tables + captions.json + numbers.json ({len(N.items)} values) -> results/exp_4/tables")


if __name__ == "__main__":
    main()
