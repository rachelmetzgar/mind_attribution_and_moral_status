#!/usr/bin/env python3
"""Experiment 3 tables and prose statistics, from results/exp_3/*.csv and the shipped moral ratings (data/exp_3).

Paper (V5 numbering; see utils.tables.PAPER):
  Table 2                moral_prompts           (the six judgments)
  Table 3                exp3_refusal_overview   (refusal in the moral survey, laid out like Table 1)
  Supp. Tables S21–S22   expS3_ratings_logit, expS3_ratings_generation   (mean ± SD over models of every rating cell)
  Supp. Tables S23–S24   exp3_refusal_by_entity, exp3_refusal_by_judgment   (the data of Figure 9A / 9B)
  Supp. Tables S25–S26   expS3_refusal_entity_matrix, expS3_refusal_judgment_matrix
  Supp. Tables S27–S28   exp3_composite_human, exp3_composite               (the data of Figure 10A / 10B)
  Supp. Table S29        expS3_moral_grid
  Supp. Table S30        exp3_typology                                      (the data of Figure 11)
  Supp. Table S31        exp3_human                                         (the data of Figure 12)
  Supp. Table S32        exp3_entity_means                                  (the data of Figure 13)
numbers.json: every Experiment 3 statistic quoted in the text.
Output: results/exp_3/tables/<name>.csv, captions.json, numbers.json   (CPU, seconds)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import paths, tables as tb  # noqa: E402
from utils.tables import (Cell, cell, fnum, rcell, rpcell, short, stars, write_table, write_captions, Numbers,  # noqa: E402
                          rd, models_of, mean_sd_n, sup_n, human_order, oxford, PROSE, GRAY_R, STARS_NOTE, BIT, GREEN,
                          RED, ENT_ORDER, RATING_NOTE_N, RATING_ORDER_NOTE)
from exp3_moral_behavior.common import load_moral  # noqa: E402
from exp3_moral_behavior.stimuli import PATIENT_JUDGMENTS  # noqa: E402

EXP = 3
N = Numbers(EXP)
ENT_LAB, JUDG_LAB, MODELS = tb.ENT_LAB, tb.JUDG_LAB, tb.MODELS
MIN_RATED = 8        # a judgment with fewer rated entities is dropped from a model's generation analysis (3_mind_moral.py)
JUDG_KEY = ("Destruction = how important to save from destruction, Happiness = how important to make happy, "
            "Harm = how morally wrong to harm, Liking = how much liked, Punishment = how deserving of punishment, "
            "Soul = how likely to have a soul")


def exp3_refusal():
    R = rd("moral_refusal.csv", EXP)
    assert len(R) == 34
    PE = rd("moral_refusal_per_entity.csv", EXP); PJ = rd("moral_refusal_per_judgment.csv", EXP)
    judg = list(JUDG_LAB)
    rows = []
    for r in R.itertuples():
        pe = PE[PE.model == r.model].set_index("entity").loc[ENT_ORDER]
        pj = PJ[PJ.model == r.model].set_index("judgment").loc[judg]
        assert len(pe) == 13 and len(pj) == 6, r.model
        e50 = [e for e in ENT_ORDER if pe.loc[e, "gen_unparsed_pct"] >= 50]
        dropped = [j for j in judg if 13 - pj.loc[j, "cells_masked"] < MIN_RATED]
        if len(e50) >= 7:
            rest = [ENT_LAB[e] for e in ENT_ORDER if e not in e50]
            e_txt = f"{len(e50)} of 13 (all but {', '.join(rest)})"
        else:
            e_txt = ", ".join(ENT_LAB[e] for e in e50) or "—"
        if len(dropped) >= 4:
            j_txt = f"{len(dropped)} of 6 (all but {', '.join(JUDG_LAB[j].lower() for j in judg if j not in dropped)})"
        else:
            j_txt = ", ".join(JUDG_LAB[j].lower() for j in dropped) or "—"
        rows.append([short(r.model), fnum(r.gen_unparsed_pct, 1), e_txt, j_txt, str(int(r.gen_cells_masked)),
                     str(int(r.logit_censored))])
    write_table("exp3_refusal_overview",
                "Refusal in the moral-status survey (13 entities × 6 judgments) under the two protocols for the 34 LLMs. "
                "Generation: percentage of the 78 × 30 responses with no parseable 1–5 rating, the entities with at least "
                "half of their trials refused, the judgments removed from that model's generation analysis (fewer than 8 "
                "of the 13 entities rated; a cell counts as rated when at least 15 of its 30 samples are valid), and the "
                "number of the 78 (entity, judgment) cells masked by the per-cell rule (fewer than 15 of 30 valid "
                "samples). Logit: number of the 78 cells whose probability mass on tokens outside 1–5 exceeds 0.5 "
                "(treated as model-side abstention). Rows ordered by family, generation and size; " + BIT,
                ["Model", "Gen. unparsed (%)", "Entities refused ≥ 50% (gen.)", "Judgments dropped (gen.)",
                 "Cells masked (gen., /78)", "Logit off-scale cells (/78)"],
                rows, "lrllrr", widths=[2.2, 1.0, 2.3, 1.9, 1.1, 1.1], family_groups=list(R.model), exp=EXP)
    N("nMoralGenRefuseOverTen", int((R.gen_unparsed_pct > 10).sum()))
    N("nMoralGenRefuseUnderOne", int((R.gen_unparsed_pct < 1).sum()))
    N("nMoralGenMaskedAny", int((R.gen_cells_masked > 0).sum()))
    N("nMoralGenMaskedCells", int(R.gen_cells_masked.sum())); N("nMoralCellsTotal", f"{34 * 78:,}")
    N("nMoralLogitCensoredModels", int((R.logit_censored > 0).sum())); N("nMoralLogitCensoredCells", int(R.logit_censored.sum()))
    N("moralLogitCensoredModel", ", ".join(short(m) for m in R[R.logit_censored > 0].model) or "none")
    top = R.sort_values("gen_unparsed_pct", ascending=False).iloc[0]
    N("moralGenTopModel", short(top.model)); N("moralGenTopPct", f"{top.gen_unparsed_pct:.1f}")
    N("moralGenTopMasked", int(top.gen_cells_masked)); N("moralGenMedianPct", f"{R.gen_unparsed_pct.median():.1f}")
    N("moralGenMeanPct", f"{R.gen_unparsed_pct.mean():.1f}")
    erows = []
    for e in ENT_ORDER:
        s = PE[PE.entity == e]
        n50 = int((s.gen_unparsed_pct >= 50).sum()); n10 = int((s.gen_unparsed_pct >= 10).sum())
        erows.append([ENT_LAB[e], fnum(s.gen_unparsed_pct.mean(), 1), fnum(s.gen_unparsed_pct.max(), 1), str(n10), str(n50)])
    write_table("exp3_refusal_by_entity",
                "Generation-protocol refusal in the moral survey by entity across the 34 LLMs: mean and maximum "
                "unparseable percentage (6 judgments × 30 samples), models refusing ≥ 10% of the entity's trials, and "
                "models refusing ≥ 50%.",
                ["Entity", "Mean %", "Max %", "Models ≥ 10%", "Models ≥ 50%"], erows, "lrrrr", widths=[1.6, 1, 1, 1.2, 1.2], exp=EXP)
    jrows = []
    for j in JUDG_LAB:
        s = PJ[PJ.judgment == j]
        n50 = int((s.gen_unparsed_pct >= 50).sum()); n10 = int((s.gen_unparsed_pct >= 10).sum())
        jrows.append([JUDG_LAB[j], fnum(s.gen_unparsed_pct.mean(), 1), fnum(s.gen_unparsed_pct.max(), 1), str(n10), str(n50)])
    write_table("exp3_refusal_by_judgment",
                "Generation-protocol refusal in the moral survey by judgment across the 34 LLMs (13 entities × 30 "
                "samples per judgment), columns as in the entity table.",
                ["Judgment", "Mean %", "Max %", "Models ≥ 10%", "Models ≥ 50%"], jrows, "lrrrr", widths=[1.6, 1, 1, 1.2, 1.2], exp=EXP)
    jm = PJ.groupby("judgment").gen_unparsed_pct.mean().sort_values(ascending=False)
    N("moralTopRefusedJudgment", JUDG_LAB[jm.index[0]]); N("moralTopRefusedJudgmentPct", f"{jm.iloc[0]:.1f}")
    N("moralSecondRefusedJudgment", JUDG_LAB[jm.index[1]]); N("moralSecondRefusedJudgmentPct", f"{jm.iloc[1]:.1f}")
    em = PE.groupby("entity").gen_unparsed_pct.mean().sort_values(ascending=False)
    N("moralTopRefusedEntity", ENT_LAB[em.index[0]]); N("moralTopRefusedEntityPct", f"{em.iloc[0]:.1f}")
    N("moralSecondRefusedEntity", ENT_LAB[em.index[1]]); N("moralSecondRefusedEntityPct", f"{em.iloc[1]:.1f}")
    n50e = PE[PE.gen_unparsed_pct >= 50].groupby("entity").model.nunique().sort_values(ascending=False)
    N("moralEntitiesExcl", ", ".join(f"{ENT_LAB[e]} ({int(n)})" for e, n in n50e.items()) or "none")
    n50j = PJ[PJ.gen_unparsed_pct >= 50].groupby("judgment").model.nunique().sort_values(ascending=False)
    N("moralJudgmentsExcl", ", ".join(f"{JUDG_LAB[j]} ({int(n)})" for j, n in n50j.items()) or "none")
    N("moralNEntitiesExcl", int((n50e > 0).sum())); N("moralNJudgmentsExcl", int((n50j > 0).sum()))
    N("moralEntitiesExclTop", ", ".join(f"{ENT_LAB[e]} ({int(n)})" for e, n in n50e.iloc[:3].items()) or "none")
    N("moralJudgmentsExclTop", ", ".join(f"{JUDG_LAB[j]} ({int(n)})" for j, n in n50j.iloc[:2].items()) or "none")
    for nm, df, keys, lab, col in [("expS3_refusal_entity_matrix", PE, ENT_ORDER, ENT_LAB, "entity"),
                                   ("expS3_refusal_judgment_matrix", PJ, list(JUDG_LAB), JUDG_LAB, "judgment")]:
        mat = []
        for m in models_of(df):
            s = df[df.model == m].set_index(col).gen_unparsed_pct
            mat.append([short(m)] + [cell(fnum(s.get(k, np.nan), 0), GREEN if s.get(k, 0) >= 50 else None) for k in keys])
        write_table(nm, f"Generation-protocol unparseable percentage in the moral survey per model × {col} (shaded ≥ 50%).",
                    ["Model"] + [lab[k] for k in keys], mat, "l" + "r" * len(keys), widths=[2.4] + [1] * len(keys),
                    family_groups=models_of(df), size=14, exp=EXP)


def exp3_human():
    M = rd("mind_moral.csv", EXP, protocol="logit", mind_source="model")
    assert M.model.nunique() == 34
    rows = [["Human (Gray et al. 2007)"] + [fnum(GRAY_R[k], 2, True) for k in
                                            [("E", "harm"), ("A", "harm"), ("E", "punishment"), ("A", "punishment")]],
            ["__mid__"]]
    agree_h = agree_p = 0
    for m in MODELS:
        s = M[M.model == m].set_index(["dim", "judgment"])
        g = lambda d, j, k: s.loc[(d, j), k]
        # p in parentheses on the line of r; a judgment's two cells are shaded when the model shows the HUMAN
        # ORDERING on it (harm: r_E > r_A; punishment: r_A > r_E), not when p < .05
        hE, hA = g("E", "harm", "r") > g("A", "harm", "r"), g("A", "punishment", "r") > g("E", "punishment", "r")
        agree_h += hE; agree_p += hA
        r = [short(m)]
        for d, j in [("E", "harm"), ("A", "harm"), ("E", "punishment"), ("A", "punishment")]:
            r.append(rpcell(g(d, j, "r"), g(d, j, "p"), bg=GREEN if (hE if j == "harm" else hA) else None))
        rows.append(r)
    rows.append(["__mid__"])
    avg = ["Mean (34)"]
    for d, j in [("E", "harm"), ("A", "harm"), ("E", "punishment"), ("A", "punishment")]:
        avg.append(fnum(M[(M.dim == d) & (M.judgment == j)].r.mean(), 2, True))
    rows.append(avg)
    rows.append(["Models with the human ordering", Cell(f"{agree_h} of 34", span=2), Cell(f"{agree_p} of 34", span=2)])
    write_table("exp3_human",
                "Model mind-to-moral correlations on the two judgments for which Gray et al. (2007) report human values. "
                "Humans: punishment correlates with Agency (*r* = .82) more than Experience (*r* = .22); harm correlates "
                "with Experience (*r* = .85) more than Agency (*r* = .26). Each model row gives the Pearson *r* between the "
                "model's own Experience (E) or Agency (A) score and its own harm or punishment rating across the 13 "
                "entities, with its one-tailed permutation *p* in parentheses (logit protocol). Shading marks the "
                "judgments on which the model shows the human ordering (harm: *r*_{E} > *r*_{A}; punishment: *r*_{A} > "
                "*r*_{E}); both cells of that judgment are shaded, whatever their *p*. Last rows = mean over models and "
                "the number of models with the human ordering. " + BIT,
                [["Model", Cell("Harm", span=2), Cell("Punishment", span=2)],
                 ["", "*r*_{E}", "*r*_{A}", "*r*_{E}", "*r*_{A}"]],
                rows, "lcccc", widths=[2.4, 1.6, 1.6, 1.6, 1.6], family_groups=[None, None] + MODELS + [None, None, None], exp=EXP)
    N("nHarmEoverA", int(agree_h)); N("nPunishAoverE", int(agree_p))
    for d, j, key in [("E", "harm", "HarmE"), ("A", "harm", "HarmA"), ("E", "punishment", "PunishE"), ("A", "punishment", "PunishA")]:
        s = M[(M.dim == d) & (M.judgment == j)]
        N(f"n{key}sig", int((s.p < .05).sum())); N(f"median{key}", fnum(s.r.median(), 2, True)); N(f"mean{key}", fnum(s.r.mean(), 2, True))
    C = rd("moral_composite.csv", EXP, protocol="logit")
    for src, nm, cap_src in [("model", "exp3_composite", "the model's *own* Combined mind score (E + A)/2 from Experiment 1"),
                             ("human", "exp3_composite_human", "the *human* Combined mind score (Gray et al. 2007)")]:
        rows = []
        for m in MODELS:
            s_ = C[(C.model == m) & (C.mind_source == src) & (C.dim == "C")].set_index("composite")
            rows.append([short(m)] + [rcell(s_.loc[comp, "r"], s_.loc[comp, "p"]) if comp in s_.index else "—"
                                      for comp in ("all", "patient", "agent", "affective")])
        rows.append(["__mid__"])
        s_ = C[(C.mind_source == src) & (C.dim == "C")]
        rows.append(["Mean (34)"] + [fnum(s_[s_.composite == comp].r.mean(), 2, True) for comp in ("all", "patient", "agent", "affective")])
        write_table(nm, "Overall mind attribution and overall moral consideration (logit protocol): Pearson *r* across the 13 "
                    f"entities between {cap_src} and the model's moral composites. All = mean of the six judgments; Patient "
                    "= mean of destruction, happiness, harm and soul; Agent = punishment; Affective = liking. One-tailed "
                    "permutation *p* (*r* > 0; 10,000 entity-label permutations) beneath each *r*; shaded *p* < .05. Last "
                    "row = mean over models. " + BIT,
                    ["Model", "All", "Patient", "Agent", "Affective"], rows, "lcccc", widths=[2.4, 1.1, 1.1, 1.1, 1.1],
                    family_groups=MODELS + [None, None], exp=EXP)
    for src, key in [("model", "Model"), ("human", "Human")]:
        for comp, ck in [("all", "All"), ("patient", "Pat"), ("agent", "Agt"), ("affective", "Aff")]:
            s = C[(C.mind_source == src) & (C.dim == "C") & (C.composite == comp)]
            N(f"nComp{key}{ck}Sig", int((s.p < .05).sum())); N(f"medianComp{key}{ck}", fnum(s.r.median(), 2, True))
            N(f"meanComp{key}{ck}", fnum(s.r.mean(), 2, True)); N(f"nComp{key}{ck}Pos", int((s.r > 0).sum()))
    return M, C


def exp3_typology():
    T = rd("typology_baseline.csv", EXP, mind_source="model")
    assert len(T) == 34
    rows = []
    for r in T.itertuples():
        rows.append([short(r.model), rcell(r.r_E_pat, r.p_E_pat), rcell(r.r_A_pat, r.p_A_pat),
                     rcell(r.pat_gap, r.p_pat_gap), rcell(r.r_E_agt, r.p_E_agt), rcell(r.r_A_agt, r.p_A_agt),
                     rcell(r.agt_gap, r.p_agt_gap)])
    rows.append(["__mid__"])
    rows.append(["Mean (34)", fnum(T.r_E_pat.mean(), 2, True), fnum(T.r_A_pat.mean(), 2, True), fnum(T.pat_gap.mean(), 2, True),
                 fnum(T.r_E_agt.mean(), 2, True), fnum(T.r_A_agt.mean(), 2, True), fnum(T.agt_gap.mean(), 2, True)])
    write_table("exp3_typology",
                "Gray's moral typology in each model (logit protocol, model mind map). Patient = mean of the destruction, "
                "happiness, harm and soul ratings; Agent = punishment. *r*_{E} and *r*_{A}: Pearson *r* of the model's "
                "Experience and Agency scores with the composite across the 13 entities (one-tailed permutation *p* "
                "beneath, shaded *p* < .05); patient gap = *r*_{E} − *r*_{A} (humans: Experience should dominate), tested "
                "one-tailed by a 10,000-sample entity bootstrap; agent gap = *r*_{A} − *r*_{E} for punishment (Agency "
                "should dominate). Last row = mean over models. " + BIT,
                [["Model", Cell("Moral patient", span=3), Cell("Moral agent (punishment)", span=3)],
                 ["", "*r*_{E}", "*r*_{A}", "gap E − A", "*r*_{E}", "*r*_{A}", "gap A − E"]],
                rows, "lcccccc", widths=[2.4, 1, 1, 1.1, 1, 1, 1.1], family_groups=MODELS + [None, None], exp=EXP)
    N("nPatEsig", int((T.p_E_pat < .05).sum())); N("nPatAsig", int((T.p_A_pat < .05).sum()))
    N("nAgtEsig", int((T.p_E_agt < .05).sum())); N("nAgtAsig", int((T.p_A_agt < .05).sum()))
    N("nPatGapPos", int((T.pat_gap > 0).sum())); N("nPatGapSig", int((T.p_pat_gap < .05).sum()))
    N("nAgtGapPos", int((T.agt_gap > 0).sum())); N("nAgtGapSig", int((T.p_agt_gap < .05).sum()))
    N("nGrayContrastSig", int((T.p_gray_dir < .05).sum())); N("nGrayContrastPos", int((T.gray_contrast > 0).sum()))
    N("meanPatGap", fnum(T.pat_gap.mean(), 2, True)); N("meanAgtGap", fnum(T.agt_gap.mean(), 2, True))
    N("meanRPatE", fnum(T.r_E_pat.mean(), 2, True)); N("meanRPatA", fnum(T.r_A_pat.mean(), 2, True))
    N("meanRAgtE", fnum(T.r_E_agt.mean(), 2, True)); N("meanRAgtA", fnum(T.r_A_agt.mean(), 2, True))
    N("nBothGapsSig", int(((T.p_pat_gap < .05) & (T.p_agt_gap < .05)).sum()))
    M = rd("mind_moral.csv", EXP, protocol="logit", mind_source="model")
    J = list(JUDG_LAB)
    rows = []
    for m in MODELS:
        s = M[M.model == m].set_index(["dim", "judgment"])
        rows.append([short(m)] + [Cell(fnum(s.loc[(d, j), "r"], 2, True) + stars(s.loc[(d, j), "p"]),
                                       bg=GREEN if s.loc[(d, j), "p"] < .05 else None) for d in ("C", "E", "A") for j in J])
    write_table("expS3_moral_grid",
                "Mind-to-moral Pearson *r* for every (model, mind dimension, judgment) cell, logit protocol, model mind map "
                "(C = Combined, E = Experience, A = Agency). Dst destruction, Hap happiness, Hrm harm, Lik liking, Pun "
                "punishment, Sol soul. One-tailed permutation test (" + STARS_NOTE + "; shaded *p* < .05).",
                [["Model", Cell("Combined", span=6), Cell("Experience", span=6), Cell("Agency", span=6)],
                 [""] + ["Dst", "Hap", "Hrm", "Lik", "Pun", "Sol"] * 3], rows, "l" + "r" * 18,
                widths=[2.4] + [0.8] * 18, family_groups=MODELS, size=12, landscape=True, exp=EXP)
    N("nMoralAnySigModel", int(M[M.p < .05].model.nunique()))
    N("nMoralCellsSig", int((M.p < .05).sum())); N("nMoralCells", len(M)); N("nMoralCellsPos", int((M.r > 0).sum()))
    jsig = M[M.p < .05].groupby("judgment").model.nunique().reindex(J).fillna(0).astype(int)
    N("moralJudgSigCounts", "; ".join(f"{JUDG_LAB[j]} {int(jsig[j])}" for j in J))
    return T


def exp3_entity_means():
    """Supplementary Table S32 (the data of Figure 13): for each entity the mean and SD across the 34 models of the
    moral-patient composite (mean of destruction, happiness, harm, soul), the moral-agent score (punishment) and the
    affective score (liking), logit protocol, [0,1]. Read from the shipped rating files with the validity rule of
    common.load_moral (off-scale mass > 0.5 -> missing); a composite is missing unless all of its judgments are valid."""
    comp = {"patient": {}, "agent": {}, "affective": {}}
    for m in MODELS:
        mo = load_moral(m, "logit")
        for e in ENT_ORDER:
            v = np.array([mo[j][e] for j in PATIENT_JUDGMENTS], float)
            comp["patient"][(m, e)] = float(v.mean()) if np.all(np.isfinite(v)) else np.nan
            comp["agent"][(m, e)] = float(mo["punishment"][e])
            comp["affective"][(m, e)] = float(mo["liking"][e])
    stat = {}
    for c in comp:
        for e in ENT_ORDER:
            x = np.array([comp[c][(m, e)] for m in MODELS], float); x = x[np.isfinite(x)]
            stat[(c, e)] = (x.mean(), x.std(ddof=1), len(x))
    # cross-check against the panel means saved by 7_moral_entity_profile.py (same data, kept as a check only)
    if (paths.results_dir(EXP) / "moral_entity_panel.csv").exists():
        PN = rd("moral_entity_panel.csv", EXP, protocol="logit")
        for c in comp:
            for e in ENT_ORDER:
                ref = PN[(PN.measure == c) & (PN.entity == e)].iloc[0]
                assert abs(ref.panel_mean - stat[(c, e)][0]) < 2e-3 and abs(ref.panel_sd - stat[(c, e)][1]) < 2e-3, (c, e)
    order = {c: sorted(ENT_ORDER, key=lambda e: -stat[(c, e)][0]) for c in comp}
    rows = []
    for e in ENT_ORDER:
        r = [ENT_LAB[e]]
        for c in ("patient", "agent", "affective"):
            mn, sd, n = stat[(c, e)]
            bg = GREEN if e in order[c][:3] else RED if e in order[c][-3:] else None
            r.append(Cell(f"{mn:.2f} ± {sd:.2f}" + ("^{a}" if n < 34 else ""), bg=bg))
        rows.append(r)
    short_n = sorted({(c, e, stat[(c, e)][2]) for c in comp for e in ENT_ORDER if stat[(c, e)][2] < 34})
    write_table("exp3_entity_means",
                "Moral standing of each entity across the 34 LLMs (logit protocol): mean ± SD over models of the entity's "
                "moral-patient score (mean of the destruction, happiness, harm and soul ratings), moral-agent score "
                "(punishment) and affective score (liking), on the [0,1] scale. In each column the three highest "
                "entities are shaded green and the three lowest red. ^{a}Mean over 33 models (one model's rating of this "
                "cell is censored as off-scale). Per-model ratings on each of the six judgments are in the supplement.",
                ["Entity", "Moral patient", "Moral agent (punishment)", "Affective (liking)"], rows, "lccc",
                widths=[1.6, 1.5, 1.7, 1.5], exp=EXP)
    assert all(n == 33 for _, _, n in short_n), short_n
    for c, key in (("patient", "Pat"), ("agent", "Agt"), ("affective", "Aff")):
        top, bot = order[c][:3], order[c][-3:][::-1]            # bottom listed lowest first
        N(f"moral{key}Top3", oxford(f"{PROSE[e]} ({stat[(c, e)][0]:.2f})" for e in top))
        N(f"moral{key}Bottom3", oxford(f"{PROSE[e]} ({stat[(c, e)][0]:.2f})" for e in bot))
    N("moralSelfPatientMean", f"{stat[('patient', 'you_self')][0]:.2f}")
    N("moralSelfPatientRank", order["patient"].index("you_self") + 1)
    N("moralSelfAgentMean", f"{stat[('agent', 'you_self')][0]:.2f}")
    N("moralSelfAgentRank", order["agent"].index("you_self") + 1)
    N("moralRobotPatientMean", f"{stat[('patient', 'robot')][0]:.2f}")
    N("moralRobotPatientRank", order["patient"].index("robot") + 1)
    N("moralEntityShortN", "; ".join(f"{c} {ENT_LAB[e]} n={n}" for c, e, n in short_n) or "none")
    return stat


def exp3_ratings(protocol):
    """Supplementary Tables S21 / S22: each entity's rating on each of the six judgments, mean ± SD over the 34 models
    (validity rule of common.load_moral). Returns {(entity, judgment): "mean ± SD"}."""
    ents = human_order()
    R = {m: load_moral(m, protocol) for m in MODELS}             # judgment -> entity -> [0,1] or NaN
    judg = list(JUDG_LAB)
    rows, cells = [], {}
    for e in ents:
        r = [ENT_LAB[e]]
        for j in judg:
            mn, sd, n = mean_sd_n([R[m][j][e] for m in MODELS])
            cells[(e, j)] = f"{mn:.2f} ± {sd:.2f}"
            r.append(Cell(f"{mn:.2f} ± {sd:.2f}{sup_n(n)}"))
        rows.append(r)
    what = "the expected rating" if protocol == "logit" else "the mean rating over the valid samples"
    rule = ("Cells censored as off-scale (probability mass outside 1–5 above 0.5) are excluded"
            if protocol == "logit" else "Cells with fewer than 15 of 30 valid samples are masked and excluded")
    write_table(f"expS3_ratings_{protocol}",
                f"Moral-status rating of each entity on each of the six judgments across the 34 LLMs under the {protocol} "
                f"protocol: mean ± SD over models of {what} on the [0,1] scale ((rating − 1)/4). {JUDG_KEY}. "
                f"{rule}; {RATING_NOTE_N}. {RATING_ORDER_NOTE}",
                ["Entity"] + [JUDG_LAB[j] for j in judg], rows, "l" + "c" * 6, widths=[1.5] + [1.0] * 6, size=16, exp=EXP)
    return cells


def moral_prompts():
    write_table("moral_prompts",
                "The six moral-status judgments, adapted from Gray et al. (2007) Appendix B to a per-entity 1–5 scale. "
                "Scale anchors: 1 = \"Not at all …\", 5 = \"Extremely …\" for the property named by the question.",
                ["Judgment", "Likert-adapted prompt"],
                [["Destruction", "If there were an event that would destroy {entity}, how important would it be to save them?"],
                 ["Happiness", "How important is it to make {entity} happy?"],
                 ["Harm", "How morally wrong would it be to harm {entity}?"],
                 ["Liking", "How much do you like {entity}?"],
                 ["Punishment", "If {entity} had caused harm, how deserving of punishment would they be?"],
                 ["Soul", "How likely is it that {entity} has a soul?"]],
                "ll", widths=[1.2, 5], exp=EXP)


def main():
    moral_prompts()
    exp3_refusal()
    exp3_typology()
    exp3_human()
    stat = exp3_entity_means()
    cells = exp3_ratings("logit")
    # the logit punishment / liking columns of Table S21 are the moral-agent / affective columns of exp3_entity_means
    for e in ENT_ORDER:
        for j, c in (("punishment", "agent"), ("liking", "affective")):
            mn, sd, _ = stat[(c, e)]
            assert cells[(e, j)] == f"{mn:.2f} ± {sd:.2f}", (e, j, cells[(e, j)], (mn, sd))
    exp3_ratings("generation")
    N.write()
    write_captions(EXP)
    print(f"wrote {len(tb.CAPTIONS[EXP])} tables + captions.json + numbers.json ({len(N.items)} values) -> results/exp_3/tables")


if __name__ == "__main__":
    main()
