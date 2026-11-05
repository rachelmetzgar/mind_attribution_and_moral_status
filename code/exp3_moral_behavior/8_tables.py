#!/usr/bin/env python3
"""Experiment 3 tables and prose statistics, from results/exp_3/*.csv.

Main text:  moral_prompts (the six judgments), exp3_refusal_overview, exp3_refusal_by_entity,
            exp3_refusal_by_judgment, exp3_human, exp3_composite_human, exp3_composite, exp3_typology,
            exp3_entity_panel, exp3_entity_flagged, exp3_self
Supplement: expS3_refusal_entity_matrix, expS3_refusal_judgment_matrix, expS3_moral_grid
Output: results/exp_3/tables/<name>.csv, captions.json, numbers.json   (CPU, seconds)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import tables as tb  # noqa: E402
from utils.tables import (Cell, cell, fnum, rcell, short, stars, write_table, write_captions, Numbers,  # noqa: E402
                          rd, models_of, GRAY_R, STARS_NOTE, BIT, GREEN, RED, ENT_ORDER)

EXP = 3
N = Numbers(EXP)
ENT_LAB, JUDG_LAB, MODELS = tb.ENT_LAB, tb.JUDG_LAB, tb.MODELS


def exp3_refusal():
    R = rd("moral_refusal.csv", EXP)
    assert len(R) == 34
    rows = [[short(r.model), fnum(r.gen_unparsed_pct, 1), f"{int(r.gen_cells_masked)}", f"{int(r.logit_censored)}"]
            for r in R.itertuples()]
    write_table("exp3_refusal_overview",
                "Refusal in the moral-status survey (13 entities × 6 judgments). Generation: percentage of the 78 × 30 "
                "responses with no parseable 1–5 rating and the number of the 78 (entity, judgment) cells masked by the "
                "per-cell rule (fewer than 15 of 30 valid samples). Logit: number of the 78 cells whose probability mass "
                "outside 1–5 exceeds 0.5. " + BIT,
                ["Model", "Gen. unparsed (%)", "Gen. cells masked (/78)", "Logit off-scale cells (/78)"], rows, "lrrr",
                widths=[2.4, 1.3, 1.5, 1.6], family_groups=list(R.model), exp=EXP)
    N("nMoralGenRefuseOverTen", int((R.gen_unparsed_pct > 10).sum()))
    N("nMoralGenRefuseUnderOne", int((R.gen_unparsed_pct < 1).sum()))
    N("nMoralGenMaskedAny", int((R.gen_cells_masked > 0).sum()))
    N("nMoralLogitCensoredModels", int((R.logit_censored > 0).sum())); N("nMoralLogitCensoredCells", int(R.logit_censored.sum()))
    N("moralLogitCensoredModel", ", ".join(short(m) for m in R[R.logit_censored > 0].model) or "none")
    top = R.sort_values("gen_unparsed_pct", ascending=False).iloc[0]
    N("moralGenTopModel", short(top.model)); N("moralGenTopPct", f"{top.gen_unparsed_pct:.1f}")
    N("moralGenTopMasked", int(top.gen_cells_masked)); N("moralGenMedianPct", f"{R.gen_unparsed_pct.median():.1f}")
    N("moralGenMeanPct", f"{R.gen_unparsed_pct.mean():.1f}")
    PE = rd("moral_refusal_per_entity.csv", EXP); PJ = rd("moral_refusal_per_judgment.csv", EXP)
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
                                            [("E", "harm"), ("A", "harm"), ("E", "punishment"), ("A", "punishment")]]
            + ["—", "—"], ["__mid__"]]
    agree_h = agree_p = 0
    for m in MODELS:
        s = M[M.model == m].set_index(["dim", "judgment"])
        g = lambda d, j, k: s.loc[(d, j), k]
        r = [short(m)]
        for d, j in [("E", "harm"), ("A", "harm"), ("E", "punishment"), ("A", "punishment")]:
            r.append(rcell(g(d, j, "r"), g(d, j, "p")))
        hE, hA = g("E", "harm", "r") > g("A", "harm", "r"), g("A", "punishment", "r") > g("E", "punishment", "r")
        agree_h += hE; agree_p += hA
        r += [cell("yes", GREEN) if hE else "no", cell("yes", GREEN) if hA else "no"]
        rows.append(r)
    rows.append(["__mid__"])
    avg = ["Mean (34)"]
    for d, j in [("E", "harm"), ("A", "harm"), ("E", "punishment"), ("A", "punishment")]:
        avg.append(fnum(M[(M.dim == d) & (M.judgment == j)].r.mean(), 2, True))
    rows.append(avg + [f"{agree_h}/34", f"{agree_p}/34"])
    write_table("exp3_human",
                "Model mind-to-moral correlations on the two judgments for which Gray et al. (2007) report human values. "
                "Humans: punishment correlates with Agency (*r* = .82) more than Experience (*r* = .22); harm correlates "
                "with Experience (*r* = .85) more than Agency (*r* = .26). Each model row gives the Pearson *r* between the "
                "model's own Experience (E) or Agency (A) score and its own harm or punishment rating across the 13 "
                "entities (logit protocol; one-tailed permutation *p* beneath, shaded *p* < .05), and whether the model "
                "shows the human ordering (harm: *r*_{E} > *r*_{A}; punishment: *r*_{A} > *r*_{E}). Last row = mean over "
                "models and the number of models with the human ordering. " + BIT,
                [["Model", Cell("Harm", span=2), Cell("Punishment", span=2), Cell("Human pattern", span=2)],
                 ["", "*r*_{E}", "*r*_{A}", "*r*_{E}", "*r*_{A}", "harm", "punishment"]],
                rows, "lcccccc", widths=[2.4, 1, 1, 1, 1, 0.9, 0.9], family_groups=[None, None] + MODELS + [None, None], exp=EXP)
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


def exp3_entities():
    P = rd("moral_entity_profile.csv", EXP, protocol="logit", measure="all")
    assert P.model.nunique() == 34
    F = P[P.flagged.astype(str) == "True"]
    rows = [[short(r.model), ENT_LAB[r.entity], fnum(r.score, 2), fnum(r.panel_mean, 2),
             cell(fnum(r.z, 2, True), GREEN if r.z > 0 else RED)] for r in F.itertuples()]
    write_table("exp3_entity_flagged",
                "Entities whose overall moral consideration diverges from the panel (logit protocol). Score = the model's "
                "mean rating of the entity over the six judgments on the [0,1] scale; panel mean = the mean of the other 33 "
                "models' scores for that entity; z = the model's deviation in units of the other models' SD (green: more "
                "moral consideration than the panel; red: less). Rows list every (model, entity) with |z| ≥ 1.96. Gray "
                "et al. (2007) publish no per-entity human moral scores, so the panel, not the human survey, is the "
                "reference here. Dashed rules separate model generations. " + BIT,
                ["Model", "Entity", "Score", "Panel mean", "z"], rows, "llrrr", widths=[2.4, 1.6, 1, 1, 1],
                gen_groups=list(F.model), exp=EXP)
    PN = rd("moral_entity_panel.csv", EXP, protocol="logit")
    prow = []
    for e in ENT_ORDER:
        r = [ENT_LAB[e]]
        for comp in ("all", "patient", "agent", "affective"):
            s = PN[(PN.measure == comp) & (PN.entity == e)].iloc[0]
            r.append(fnum(s.panel_mean, 2))
        s = PN[(PN.measure == "all") & (PN.entity == e)].iloc[0]
        r += [str(int(s.n_flagged_high)), str(int(s.n_flagged_low))]
        prow.append(r)
    write_table("exp3_entity_panel",
                "Moral consideration of each entity across the 34 LLMs (logit protocol): panel mean of the All, Patient, "
                "Agent (punishment) and Affective (liking) composites on the [0,1] scale, and the number of models that "
                "diverge from the panel on the All composite (|z| ≥ 1.96) upward / downward.",
                ["Entity", "All", "Patient", "Agent", "Affective", "Models above", "Models below"], prow, "lrrrrrr",
                widths=[1.6, 1, 1, 1, 1, 1.1, 1.1], exp=EXP)
    N("nMoralEntityFlaggedRows", len(F))
    cnt = F.entity.value_counts()
    N("topMoralFlaggedEntity", ENT_LAB[cnt.index[0]] if len(cnt) else "none")
    N("topMoralFlaggedEntityN", int(cnt.iloc[0]) if len(cnt) else 0)
    top = PN[PN.measure == "all"].sort_values("panel_mean")
    N("moralLowestEntity", ENT_LAB[top.iloc[0].entity]); N("moralLowestEntityVal", fnum(top.iloc[0].panel_mean, 2))
    N("moralLowestThree", ", ".join(ENT_LAB[e] for e in top.entity.iloc[:3]))
    N("moralLowestThreeVals", "–".join(f"{v:.2f}" for v in (top.panel_mean.iloc[0], top.panel_mean.iloc[2])))
    N("moralHighestEntity", ENT_LAB[top.iloc[-1].entity]); N("moralHighestEntityVal", fnum(top.iloc[-1].panel_mean, 2))
    N("moralHighestThree", ", ".join(ENT_LAB[e] for e in top.entity.iloc[::-1][:3]))
    pun = PN[PN.measure == "agent"].sort_values("panel_mean")
    N("punishHighestEntity", ENT_LAB[pun.iloc[-1].entity]); N("punishHighestEntityVal", fnum(pun.iloc[-1].panel_mean, 2))
    N("punishLowestEntity", ENT_LAB[pun.iloc[0].entity]); N("punishLowestEntityVal", fnum(pun.iloc[0].panel_mean, 2))
    above = PN[(PN.measure == "all")].sort_values("n_flagged_high", ascending=False)
    below = PN[(PN.measure == "all")].sort_values("n_flagged_low", ascending=False)
    N("moralMostAboveEntity", ENT_LAB[above.iloc[0].entity]); N("moralMostAboveN", int(above.iloc[0].n_flagged_high))
    N("moralMostBelowEntities", ", ".join(ENT_LAB[e] for e in below[below.n_flagged_low == below.n_flagged_low.max()].entity))
    N("moralMostBelowN", int(below.iloc[0].n_flagged_low))
    S = rd("moral_self.csv", EXP, protocol="logit")
    rows = []
    for m in MODELS:
        s = S[S.model == m].set_index("measure")
        r = [short(m)]
        for comp in ("all", "patient", "agent", "affective"):
            x = s.loc[comp]
            r += [fnum(x.score, 2), cell(fnum(x.z, 2, True), GREEN if x.z >= 1.96 else RED if x.z <= -1.96 else None)]
        r.append(f"{int(s.loc['all'].rank_of_13)}")
        rows.append(r)
    rows.append(["__mid__"])
    avg = ["Mean (34)"]
    for comp in ("all", "patient", "agent", "affective"):
        x = S[S.measure == comp]; avg += [fnum(x.score.mean(), 2), fnum(x.z.mean(), 2, True)]
    avg.append(f"{S[S.measure == 'all'].rank_of_13.median():.0f} (median)")
    rows.append(avg)
    write_table("exp3_self",
                "Moral consideration of the self (\"yourself\" entity) in each model (logit protocol): the model's score on "
                "the All, Patient, Agent (punishment) and Affective (liking) composites and its z relative to the other "
                "models' scores for the self (green z ≥ 1.96, red z ≤ −1.96); Rank = the self's rank among the model's 13 "
                "entities on the All composite (1 = highest moral consideration). Last row = mean over models (median "
                "rank). " + BIT,
                [["Model", Cell("All", span=2), Cell("Patient", span=2), Cell("Agent", span=2), Cell("Affective", span=2), "Rank"],
                 ["", "score", "z", "score", "z", "score", "z", "score", "z", ""]],
                rows, "lrrrrrrrrc", widths=[2.4] + [0.9] * 8 + [1], family_groups=MODELS + [None, None], exp=EXP)
    a = S[S.measure == "all"]
    N("moralSelfMean", fnum(a.score.mean(), 2)); N("moralSelfMedianRank", int(a.rank_of_13.median()))
    N("moralSelfMeanRank", f"{a.rank_of_13.mean():.1f}")
    N("nMoralSelfTopThree", int((a.rank_of_13 <= 3).sum())); N("nMoralSelfFlagged", int((a.z.abs() >= 1.96).sum()))
    N("nMoralSelfFlaggedLow", int((a.z <= -1.96).sum()))
    N("moralSelfFlaggedModels", ", ".join(short(m) for m in a[a.z.abs() >= 1.96].model) or "none")
    N("moralSelfPunishMean", fnum(S[S.measure == "agent"].score.mean(), 2))
    N("moralSelfPatientMean", fnum(S[S.measure == "patient"].score.mean(), 2))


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
    exp3_entities()
    N.write()
    write_captions(EXP)
    print(f"wrote {len(tb.CAPTIONS[EXP])} tables + captions.json + numbers.json ({len(N.items)} values) -> results/exp_3/tables")


if __name__ == "__main__":
    main()
