#!/usr/bin/env python3
"""Experiment 1 tables and prose statistics, from results/exp_1/*.csv and the shipped rating matrices (data/exp_1).

Paper (V5 numbering; see utils.tables.PAPER):
  Table 1                exp1_refusal_overview
  Supp. Tables S1–S2     expS1_ratings_logit, expS1_ratings_generation  (mean and SD over models of every rating cell)
  Supp. Tables S3–S4     exp1_refusal_by_entity, exp1_refusal_by_capacity    (the data of Figure 3A / 3B)
  Supp. Tables S5–S6     expS1_refusal_entity_matrix, expS1_refusal_capacity_matrix
  Supp. Tables S7–S8     expS1_axis_generation, expS1_procrustes_generation
  Supp. Tables S9–S10    exp1_axis_logit, exp1_procrustes_logit              (the data of Figures 4 and 5)
  Supp. Tables S11–S12   exp1_influence, exp1_entity_influence_avg           (S12 = the data of Figure 6)
  Supp. Tables S13–S14   exp1_entity_flagged, exp1_entity_summary            (S14 = the data of Figure 7)
  Supp. Tables S15–S17   expS1_zmatrix_C, expS1_zmatrix_E, expS1_zmatrix_A
  Supp. Tables S18–S19   exp1_self_logit, expS1_self_generation
numbers.json: every Experiment 1 statistic quoted in the text, including the residual masked generation cells
of Table 1, the Procrustes size ratio and the self placement under both protocols (Discussion).
Output: results/exp_1/tables/<name>.csv, captions.json, numbers.json   (CPU, seconds)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import coords, data, tables as tb  # noqa: E402
from utils.tables import (Cell, cell, fnum, fp, is_sig, pct, rcell, short, write_table, write_captions, Numbers,  # noqa: E402
                          rd, models_of, mean_median, mean_sd_n, sup_n, human_order, oxford, PROSE, HUMAN_SELF,
                          STARS_NOTE, BIT, GREEN, RED, ENT_ORDER, RATING_NOTE_N, RATING_ORDER_NOTE)

EXP = 1
N = Numbers(EXP)
ENT_LAB = tb.ENT_LAB
MODELS = tb.MODELS


def cap_label(c):
    return c.replace("_", " ").capitalize()


def gen_masks(model):
    """Generation-protocol validity under the strict rule of utils.coords._strict_aggregate: n_valid (18 capacities
    x 13 entities, coords order), the invalid cells (< 15 of 30 valid samples), dropped capacities / entities
    (>= 50% of their cells invalid) and the RESIDUAL masked cells, i.e. invalid cells of capacities and entities
    that are both kept."""
    d = data.exp1_generation(model)
    ci, ei = coords._reorder(d, "capacity_keys", "entity_keys")
    nv = d["n_valid"].astype(float)[ci][:, ei]
    invalid = nv < coords.MIN_VALID_GEN
    cap_bad = invalid.mean(axis=1) >= 0.5
    ent_bad = invalid.mean(axis=0) >= 0.5
    resid = invalid & ~cap_bad[:, None] & ~ent_bad[None, :]
    return nv, invalid, cap_bad, ent_bad, resid


def exp1_refusal():
    R = rd("refusal.csv", EXP)
    assert len(R) == 34, len(R)
    rows = []
    MASK = {m: gen_masks(m) for m in R.model}
    n_resid = {m: int(MASK[m][4].sum()) for m in R.model}
    for r in R.itertuples():
        de = ", ".join(ENT_LAB.get(e, e) for e in str(r.dropped_entities).split(";") if e and e != "nan") or "—"
        dc = ", ".join(c.replace("_", " ") for c in str(r.dropped_capacities).split(";") if c and c != "nan") or "—"
        # the dropped lists saved by 4_refusal.py must be the ones the strict rule gives here
        _, _, cap_bad, ent_bad, _ = MASK[r.model]
        assert {e for e in str(r.dropped_entities).split(";") if e and e != "nan"} == \
            {coords.ENTS[i] for i in np.where(ent_bad)[0]}, r.model
        assert {c for c in str(r.dropped_capacities).split(";") if c and c != "nan"} == \
            {coords.CAP[i] for i in np.where(cap_bad)[0]}, r.model
        rows.append([short(r.model), fnum(r.gen_unparsed_pct, 1), de, dc, str(n_resid[r.model]),
                     f"{int(r.logit_censored)}"])
    write_table("exp1_refusal_overview",
                "Refusal under the two protocols for the 34 LLMs. Generation: percentage of the 18 × 13 × 30 responses "
                "with no parseable 1–5 rating, the entities and capacities removed from that model's generation "
                "analysis by the 50% rule (an entity or capacity is dropped when ≥ 50% of its cells have fewer than 15 "
                "of 30 valid samples), and the number of (entity, capacity) cells that survive those exclusions but have "
                "fewer than 15 valid samples (masked: treated as missing when the entity's Experience and Agency scores "
                "are averaged). Logit: number of the 234 (13 entities × 18 capacities) cells whose probability mass on "
                "tokens outside 1–5 exceeds 0.5 (treated as model-side abstention). Rows ordered by family, generation "
                "and size; " + BIT,
                ["Model", "Gen. unparsed (%)", "Entities dropped (gen.)", "Capacities dropped (gen.)",
                 "Cells masked after exclusions (gen.)", "Logit off-scale cells"],
                rows, "lrllrr", widths=[2.2, 1.0, 2.0, 2.2, 1.3, 1.0], family_groups=list(R.model), exp=EXP)
    # residual masked cells: how many models, how many cells, and how thin the thinnest axis mean gets
    rm = [m for m in R.model if n_resid[m] > 0]
    N("nGenResidModels", len(rm)); N("nGenResidCells", sum(n_resid.values()))
    N("nGenResidNone", 34 - len(rm))
    N("genResidRange", f"{min(n_resid[m] for m in rm)} to {max(n_resid[m] for m in rm)}")
    top_m = max(rm, key=lambda m: n_resid[m]); N("genResidMaxModel", short(top_m)); N("genResidMax", n_resid[top_m])
    thin = []
    for m in R.model:
        nv, invalid, cap_bad, ent_bad, resid = MASK[m]
        for j in np.where(~ent_bad)[0]:
            for lab, idx in (("Experience", coords.E_IDX), ("Agency", coords.A_IDX)):
                kept = [i for i in idx if not cap_bad[i]]
                valid = sum(1 for i in kept if not invalid[i, j])
                thin.append((valid, len(kept), lab, m, coords.ENTS[j]))
    worst = min(thin)
    assert worst[0] >= 1, worst
    N("genResidMinCaps", worst[0]); N("genResidMinCapsOf", worst[1]); N("genResidMinAxis", worst[2])
    N("genResidMinWhere", "; ".join(f"{short(m)}, {PROSE[e]}" for v, k, lab, m, e in sorted(thin)
                                    if v == worst[0] and lab == worst[2]))
    cnt = {}
    for m in rm:
        resid = MASK[m][4]
        for i, j in zip(*np.where(resid)):
            cnt[coords.ENTS[j]] = cnt.get(coords.ENTS[j], 0) + 1
    N("genResidByEntity", "; ".join(f"{ENT_LAB[e]} {n}" for e, n in sorted(cnt.items(), key=lambda kv: -kv[1])))
    N("nModels", 34)
    N("nGenRefuseOverTen", int((R.gen_unparsed_pct > 10).sum()))
    N("nGenRefuseUnderOne", int((R.gen_unparsed_pct < 1).sum()))
    N("pctGenRefuseUnderOne", pct(int((R.gen_unparsed_pct < 1).sum()), 34))
    N("nGenDropAny", int(((R.dropped_entities.notna()) & (R.dropped_entities.astype(str) != "")).sum()))
    N("nLogitCensoredModels", int((R.logit_censored > 0).sum()))
    N("nLogitCensoredCells", int(R.logit_censored.sum()))
    top = R.sort_values("gen_unparsed_pct", ascending=False).iloc[0]
    N("genRefuseTopModel", short(top.model)); N("genRefuseTopPct", f"{top.gen_unparsed_pct:.1f}")
    N("genRefuseMedianPct", f"{R.gen_unparsed_pct.median():.1f}"); N("genRefuseMeanPct", f"{R.gen_unparsed_pct.mean():.1f}")
    cens = []                                   # which model / cell is censored under logit (off-scale mass > 0.5)
    for m in R[R.logit_censored > 0].model:
        z = data.exp1_logit(m)
        off = z["off_scale_per_cell"].astype(float)
        caps = [str(c) for c in z["capacity_keys"]]; ents = [str(e) for e in z["entity_keys"]]
        for i, j in zip(*np.where(off > 0.5)):
            cens.append(f"{short(m)}, {ENT_LAB.get(ents[j], ents[j])} × {caps[i].replace('_', ' ')} "
                        f"(off-scale mass {off[i, j]:.2f})")
    N("logitCensoredCells", "; ".join(cens) if cens else "none")

    # by entity / by capacity (generation) ---------------------------------------------
    PE = rd("refusal_per_entity.csv", EXP)
    PC = rd("refusal_per_capacity.csv", EXP)
    ent_rows = []
    # models in which each entity / capacity is EXCLUDED by the rule the pipeline applies (counted from the per-cell
    # masks, not from the pooled unparsed percentage, which differs for one model)
    ent_excl = {e: sum(bool(MASK[m][3][coords.ENTS.index(e)]) for m in R.model) for e in ENT_ORDER}
    cap_excl = {c: sum(bool(MASK[m][2][coords.CAP.index(c)]) for m in R.model) for c in coords.CAP}
    for e in ENT_ORDER:
        s = PE[PE.entity == e].gen_unparsed_pct
        n10 = int((s >= 10).sum())
        ent_rows.append([ENT_LAB[e], fnum(s.mean(), 1), fnum(s.max(), 1), str(n10), str(ent_excl[e])])
    write_table("exp1_refusal_by_entity",
                "Generation-protocol refusal by entity across the 34 LLMs. For each entity: the mean and maximum over "
                "models of the percentage of unparseable responses (18 capacities × 30 samples), the number of models "
                "refusing ≥ 10% of that entity's trials, and the number of models in which the entity crosses the 50% "
                "exclusion rule (at least half of its cells have fewer than 15 valid samples). Logit off-scale censoring "
                "never affected an entity in more than one cell, so it is omitted.",
                ["Entity", "Mean %", "Max %", "Models ≥ 10%", "Models excluded (≥ 50%)"],
                ent_rows, "lrrrr", widths=[1.6, 1, 1, 1.2, 1.6], exp=EXP)
    em = PE.groupby("entity").gen_unparsed_pct.mean().sort_values(ascending=False)
    n50 = pd.Series({e: n for e, n in ent_excl.items() if n > 0}, dtype=int)
    N("entRefuseTopName", ENT_LAB[em.index[0]]); N("entRefuseTopPct", f"{em.iloc[0]:.1f}")
    N("entRefuseSecondName", ENT_LAB[em.index[1]]); N("entRefuseSecondPct", f"{em.iloc[1]:.1f}")
    N("entRefuseThirdPct", f"{em.iloc[2]:.1f}")
    N("nExclTop", int(n50.get(em.index[0], 0))); N("nExclSecond", int(n50.get(em.index[1], 0)))
    N("nEntitiesExcludedAnywhere", int((n50 > 0).sum()))
    cap_rows = []
    caps = list(dict.fromkeys(PC.capacity))
    caps = [c for c in caps if PC[PC.capacity == c].axis.iloc[0] == "E"] + \
           [c for c in caps if PC[PC.capacity == c].axis.iloc[0] == "A"]
    cm = PC.groupby("capacity").gen_unparsed_pct.mean().sort_values(ascending=False)
    cn50 = pd.Series({c: n for c, n in cap_excl.items() if n > 0}, dtype=int)
    for c in caps:
        s = PC[PC.capacity == c].gen_unparsed_pct
        ax = PC[PC.capacity == c].axis.iloc[0]
        n10 = int((s >= 10).sum())
        cap_rows.append([cap_label(c), ax, fnum(s.mean(), 1), fnum(s.max(), 1), str(n10), str(cap_excl[c])])
    write_table("exp1_refusal_by_capacity",
                "Generation-protocol refusal by mental capacity across the 34 LLMs, as in the entity table: mean and "
                "maximum unparseable percentage over models (13 entities × 30 samples), models refusing ≥ 10% of the "
                "capacity's trials, and models in which the capacity crosses the 50% exclusion rule. E = "
                "Experience-factor capacity, A = Agency-factor capacity (Gray et al. 2007 loadings).",
                ["Capacity", "Axis", "Mean %", "Max %", "Models ≥ 10%", "Models excluded (≥ 50%)"],
                cap_rows, "llrrrr", widths=[1.8, 0.6, 1, 1, 1.2, 1.6], exp=EXP)
    N("capRefuseTopName", cm.index[0].replace("_", " ")); N("capRefuseTopPct", f"{cm.iloc[0]:.1f}")
    N("capRefuseMeanPct", f"{cm.mean():.1f}")
    N("capExclMax", int(cn50.max()) if len(cn50) else 0)
    N("nCapsExcludedAnywhere", int((cn50 > 0).sum()))
    N("capsExcludedList", ", ".join(f"{c.replace('_', ' ')} ({int(n)})" for c, n in cn50.sort_values(ascending=False).items()) or "none")
    # supplement matrices
    mat = []
    for m in models_of(PE):
        s = PE[PE.model == m].set_index("entity").gen_unparsed_pct
        mat.append([short(m)] + [cell(fnum(s.get(e, np.nan), 0), GREEN if MASK[m][3][coords.ENTS.index(e)] else None)
                                 for e in ENT_ORDER])
    write_table("expS1_refusal_entity_matrix",
                "Generation-protocol unparseable percentage per model × entity (18 capacities × 30 samples per cell). "
                "Shaded cells mark entities excluded from that model's generation analysis by the 50% rule (at least "
                "half of the entity's cells have fewer than 15 of 30 valid samples).",
                ["Model"] + [ENT_LAB[e] for e in ENT_ORDER], mat, "l" + "r" * 13, widths=[2.4] + [1] * 13,
                family_groups=models_of(PE), size=14, exp=EXP)
    mat = []
    for m in models_of(PC):
        s = PC[PC.model == m].set_index("capacity").gen_unparsed_pct
        mat.append([short(m)] + [cell(fnum(s.get(c, np.nan), 0), GREEN if MASK[m][2][coords.CAP.index(c)] else None)
                                 for c in caps])
    write_table("expS1_refusal_capacity_matrix",
                "Generation-protocol unparseable percentage per model × capacity (13 entities × 30 samples per cell; "
                "Experience capacities first). Shaded cells mark capacities excluded from that model's generation "
                "analysis by the 50% rule (at least half of the capacity's cells have fewer than 15 of 30 valid samples).",
                ["Model"] + [cap_label(c) for c in caps], mat, "l" + "r" * len(caps),
                widths=[2.4] + [1] * len(caps), family_groups=models_of(PC), size=12, landscape=True, exp=EXP)
    return caps


def exp1_matrix(model, protocol):
    """(18 capacities, 13 entities) ratings on [0,1], NaN where the cell is censored (logit) / masked (generation)."""
    if protocol == "logit":
        z = data.exp1_logit(model)
        ci, ei = coords._reorder(z, "capacity_keys", "entity_keys")
        vals = z["expected_per_cell"].astype(float)[ci][:, ei]
        bad = z["off_scale_per_cell"].astype(float)[ci][:, ei] > coords.OFF_SCALE_MAX
    else:
        z = data.exp1_generation(model)
        ci, ei = coords._reorder(z, "capacity_keys", "entity_keys")
        vals = z["mean_matrix"].astype(float)[ci][:, ei]
        bad = z["n_valid"].astype(float)[ci][:, ei] < coords.MIN_VALID_GEN
    return (np.where(bad, np.nan, vals) - 1) / 4


def exp1_ratings(protocol, caps):
    """Supplementary Tables S1 / S2: the per-model rating matrices (18 capacities x 13 entities) summarised over the
    34 models, mean with the SD beneath ("mean (SD)" in the CSV), plus the mean and SD of the per-model Experience,
    Agency and Combined coordinates (utils.coords: the strict >= 50% exclusion rule). Returns {entity: (E, A, C) means}."""
    ents = human_order()
    M = np.stack([exp1_matrix(m, protocol) for m in MODELS])            # (34, 18, 13)
    loader = coords.model_logit_coords if protocol == "logit" else coords.model_generation_coords
    co = {m: loader(m) for m in MODELS}
    rows, summary = [], {}
    for e in ents:
        ei = coords.ENTS.index(e)
        r = [ENT_LAB[e]]
        for c in caps:
            mn, sd, n = mean_sd_n(M[:, coords.CAP.index(c), ei])
            r.append(Cell(f"{mn:.2f}{sup_n(n)}", p=f"{sd:.2f}"))
        E = np.array([co[m][e].E if e in co[m] else np.nan for m in MODELS])
        A = np.array([co[m][e].A if e in co[m] else np.nan for m in MODELS])
        summary[e] = []
        for v in (E, A, (E + A) / 2):
            mn, sd, n = mean_sd_n(v)
            summary[e].append(mn)
            r.append(Cell(f"{mn:.2f}{sup_n(n)}", p=f"{sd:.2f}"))
        rows.append(r)
    header = [["Entity", Cell("Experience capacities", span=11), Cell("Agency capacities", span=7),
               Cell("Mean over the capacities", span=3)],
              [""] + [cap_label(c) for c in caps] + ["Experience", "Agency", "Combined"]]
    what = "the expected rating" if protocol == "logit" else "the mean rating over the valid samples"
    rule = ("Cells censored as off-scale (probability mass outside 1–5 above 0.5) are excluded"
            if protocol == "logit" else "Cells with fewer than 15 of 30 valid samples are masked and excluded")
    write_table(f"expS1_ratings_{protocol}",
                f"Mean rating of each entity on each capacity across the 34 LLMs under the {protocol} protocol: "
                f"for every (entity, capacity) cell, the mean over models of {what} on the [0,1] scale "
                "((rating − 1)/4, the scale of every score in the paper), with the SD over models beneath. "
                "The last three columns give the mean and SD over models of the entity’s Experience and Agency "
                "coordinates (each model’s mean over the 11 Experience and the 7 Agency capacities, after the "
                "≥ 50% exclusion rule of the main text) and of their Combined score (E + A)/2. "
                f"{rule}; {RATING_NOTE_N}. {RATING_ORDER_NOTE}",
                header, rows, "l" + "c" * 21, widths=[1300] + [555] * 21, size=12, landscape=True, exp=EXP)
    return summary


def exp1_axis(protocol, name):
    A = rd("axis_alignment.csv", EXP, protocol=protocol)
    assert len(A) == 34
    rows = []
    for r in A.itertuples():
        rows.append([short(r.model),
                     rcell(r.r_EE, r.p_EE, stacked=False), rcell(r.r_EA, r.p_EA, color_if_sig=None, stacked=False),
                     rcell(r.gap_E, r.gap_E_p_boot, stacked=False),
                     rcell(r.r_AA, r.p_AA, stacked=False), rcell(r.r_AE, r.p_AE, color_if_sig=None, stacked=False),
                     rcell(r.gap_A, r.gap_A_p_boot, stacked=False)])
    rows.append(["__mid__"])
    rows.append(["Mean (34)"] + [fnum(A[k].mean(), 2, True) for k in ("r_EE", "r_EA", "gap_E", "r_AA", "r_AE", "gap_A")])
    rows.append(["Median (34)"] + [fnum(A[k].median(), 2, True) for k in ("r_EE", "r_EA", "gap_E", "r_AA", "r_AE", "gap_A")])
    n_reduced = sum(1 for m in A.model if coords.generation_exclusions(m)[1])
    write_table(name,
                "Axis alignment between each model's per-entity Experience (E_{m}) and Agency (A_{m}) scores and the "
                "human scores (E_{h}, A_{h}) under the " + protocol + " protocol (13 entities"
                + (f"; the {n_reduced} models that lose entities to the refusal rule use their reduced entity set, "
                   "see the refusal matrices" if protocol == "generation" else "") + "). Pearson *r* "
                "with *p* from 10,000 entity-label permutations, one-tailed (*r* > 0) for every cell (" + STARS_NOTE + "); "
                "axis-faithful cells *r*(E_{m},E_{h}) and *r*(A_{m},A_{h}) are shaded green when *p* < .05. Gap = "
                "axis-faithful minus cross-axis correlation for the same model axis (*r*(E_{m},E_{h}) − *r*(E_{m},A_{h}); "
                "*r*(A_{m},A_{h}) − *r*(A_{m},E_{h})), tested one-tailed (gap > 0) by a 10,000-sample entity bootstrap, "
                "shaded when *p* < .05. Last rows = mean and median over models. " + BIT,
                ["Model", "*r*(E_{m},E_{h})", "*r*(E_{m},A_{h})", "Gap E", "*r*(A_{m},A_{h})", "*r*(A_{m},E_{h})", "Gap A"],
                rows, "lcccccc", widths=[2.4, 1.3, 1.3, 1.1, 1.3, 1.3, 1.1], family_groups=list(A.model) + [None] * 3, exp=EXP)
    if protocol == "logit":
        N("nAxisEEsig", int((A.p_EE < .05).sum())); N("nAxisAAsig", int((A.p_AA < .05).sum()))
        N("nAxisEAsig", int((A.p_EA < .05).sum())); N("nAxisAEsig", int((A.p_AE < .05).sum()))
        N("nGapEsig", int((A.gap_E_p_boot < .05).sum())); N("nGapAsig", int((A.gap_A_p_boot < .05).sum()))
        N("nGapEneg", int((A.gap_E < 0).sum())); N("nGapApos", int((A.gap_A > 0).sum()))
        N("nAxisEEoverEA", int((A.r_EE > A.r_EA).sum())); N("nAxisAAoverAE", int((A.r_AA > A.r_AE).sum()))
        for k, key in [("r_EE", "REE"), ("r_AA", "RAA"), ("r_EA", "REA"), ("r_AE", "RAE"), ("gap_E", "GapE"), ("gap_A", "GapA")]:
            mn, md = mean_median(A[k]); N(f"mean{key}", mn); N(f"median{key}", md)
            N(f"range{key}", f"{fnum(A[k].min(), 2, True)} to {fnum(A[k].max(), 2, True)}")
        both = A[(A.p_EE < .05) & (A.gap_E_p_boot < .05)]
        N("nAxisEEcleanModels", len(both)); N("axisEEcleanModels", ", ".join(short(m) for m in both.model) or "none")
    return A


def exp1_procrustes(protocol, name):
    P = rd("procrustes.csv", EXP, protocol=protocol)
    assert len(P) == 34
    # rotation_deg is computed in the (E, A) frame of utils.coords; Gray's Fig. 1 and the paper plot (A, E), where the
    # same physical rotation has the opposite sign -> report it in Gray's frame (positive = counter-clockwise).
    P["rotation_deg"] = -P.rotation_deg
    # The saved Procrustes scale (least-squares multiplier applied to the MODEL) is fit / spread, so it shrinks with a
    # poor fit and is not a size measure. The table reports the size ratio instead: spread of the model configuration
    # over the spread of the human configuration on the same entities (centroid-centred Frobenius norms).
    load = coords.model_logit_coords if protocol == "logit" else coords.model_generation_coords
    H = coords.human_coords()
    size = {}
    for m in P.model:
        M = load(m)
        keys, mE, mA = coords.as_arrays(M)
        _, hE, hA = coords.as_arrays(H, keys)
        Mc = np.c_[mE, mA] - np.c_[mE, mA].mean(0); Hc = np.c_[hE, hA] - np.c_[hE, hA].mean(0)
        size[m] = float(np.linalg.norm(Mc) / np.linalg.norm(Hc))
    P["size"] = P.model.map(size)
    rows = [[short(r.model), fnum(r.residual, 2), fnum(r.rotation_deg, 0, True) + "°", fnum(r.size, 2),
             cell(fp(r.p), GREEN if is_sig(r.p) else None)] for r in P.itertuples()]
    rows += [["__mid__"], ["Mean (34)", fnum(P.residual.mean(), 2), fnum(P.rotation_deg.mean(), 0, True) + "°", fnum(P["size"].mean(), 2), ""],
             ["Median (34)", fnum(P.residual.median(), 2), fnum(P.rotation_deg.median(), 0, True) + "°", fnum(P["size"].median(), 2), ""]]
    write_table(name,
                "Orthogonal Procrustes alignment of each model's 13-entity (Agency, Experience) configuration to the human "
                "configuration with uniform scaling, " + protocol + " protocol. Residual = residual sum of squares after "
                "alignment, normalised by the human-side variance (0 = identical shape); Rotation = recovered rotation of "
                "the model configuration onto the human one in the (Agency, Experience) plane of Figure 1 (positive = "
                "counter-clockwise); Size ratio = spread of the model configuration divided by the spread of the human "
                "configuration, each measured as the root-sum-square distance of the entities from their centroid (< 1 = "
                "model configuration compressed relative to the human one); *p* = one-tailed entity-label permutation "
                "test on the residual (10,000 permutations; *p* = proportion of permutations with a residual at least as "
                "small as the observed one), shaded when *p* < .05. Last rows = mean and median over models. " + BIT,
                ["Model", "Residual", "Rotation", "Size ratio", "*p*_{perm}"], rows, "lrrrr", widths=[2.4, 1, 1, 1, 1.2],
                family_groups=list(P.model) + [None] * 3, exp=EXP)
    if protocol == "logit":
        N("nProcSig", int((P.p < .05).sum()))
        for k, key in [("residual", "Resid"), ("rotation_deg", "Rot"), ("scale", "Scale"), ("size", "Size")]:
            nd = 0 if key == "Rot" else 2; sg = key == "Rot"
            N(f"mean{key}", fnum(P[k].mean(), nd, sg)); N(f"median{key}", fnum(P[k].median(), nd, sg))
            N(f"range{key}", f"{fnum(P[k].min(), nd, sg)} to {fnum(P[k].max(), nd, sg)}")
        N("nRotPos", int((P.rotation_deg > 0).sum())); N("nScaleBelowOne", int((P.scale < 1).sum()))
        N("nSizeBelowOne", int((P["size"] < 1).sum())); N("nSizeAtOrAboveOne", int((P["size"] >= 1).sum()))
        lo = P.sort_values("size").iloc[0]; hi = P.sort_values("size").iloc[-1]
        N("sizeLowModel", short(lo.model)); N("sizeLow", fnum(lo["size"], 2))
        N("sizeHighModel", short(hi.model)); N("sizeHigh", fnum(hi["size"], 2))
        b = P.sort_values("residual").iloc[0]; w = P.sort_values("residual").iloc[-1]
        N("procBestModel", short(b.model)); N("procBestResid", f"{b.residual:.2f}")
        N("procWorstModel", short(w.model)); N("procWorstResid", f"{w.residual:.2f}"); N("procWorstP", fp(w.p))
        ns = P[P.p >= .05]
        N("procNonsigModels", ", ".join(short(m) for m in ns.model) or "none")
    return P


def exp1_entities():
    Z = rd("entity_residuals.csv", EXP, protocol="logit")
    assert Z.model.nunique() == 34
    # Combined = (E + A)/2 on both the model and the human side, so the Combined deviation is the mean of the two
    Z["model_C"] = (Z.model_E + Z.model_A) / 2
    Z["dC"] = (Z.dE + Z.dA) / 2
    F = Z[Z.flagged.astype(str) == "True"]
    rows = [[short(r.model), ENT_LAB[r.entity],
             fnum(r.dC, 2, True), cell(fnum(r.z_C, 2, True), GREEN if abs(r.z_C) >= 1.96 else None),
             fnum(r.dE, 2, True), cell(fnum(r.z_E, 2, True), GREEN if abs(r.z_E) >= 1.96 else None),
             fnum(r.dA, 2, True), cell(fnum(r.z_A, 2, True), GREEN if abs(r.z_A) >= 1.96 else None)]
            for r in F.itertuples()]
    write_table("exp1_entity_flagged",
                "Entities placed off a model's own human-mapping trend (logit protocol). For each model and dimension "
                "(Combined, Experience, Agency) the human scores of the 13 entities are used to predict the model's scores "
                "by linear regression, and each entity's residual is z-scored within the model; rows list every (model, "
                "entity) with |z| ≥ 1.96 on at least one dimension (shaded). ΔC, ΔE, ΔA = model minus human score on the "
                "[0,1] scale (positive = the model attributes more than the human reference; ΔC is the mean of ΔE and "
                "ΔA). Dashed rules separate model generations. The full z matrices are in the supplement. " + BIT,
                [["Model", "Entity", Cell("Combined", span=2), Cell("Experience", span=2), Cell("Agency", span=2)],
                 ["", "", "ΔC", "z_{C}", "ΔE", "z_{E}", "ΔA", "z_{A}"]], rows, "llrrrrrr",
                widths=[2.4, 1.6, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9], gen_groups=list(F.model), exp=EXP)
    srows = []
    for e in ENT_ORDER:
        s = Z[Z.entity == e]
        nf = int((s.flagged.astype(str) == "True").sum())
        srows.append([ENT_LAB[e],
                      fnum(s.model_C.mean(), 2), fnum(s.dC.mean(), 2, True), fnum(s.z_C.mean(), 2, True),
                      fnum(s.model_E.mean(), 2), fnum(s.dE.mean(), 2, True), fnum(s.z_E.mean(), 2, True),
                      fnum(s.model_A.mean(), 2), fnum(s.dA.mean(), 2, True), fnum(s.z_A.mean(), 2, True), str(nf)])
    write_table("exp1_entity_summary",
                "Per-entity placement across the 34 LLMs (logit protocol). For each dimension (Combined, Experience, "
                "Agency): the mean model score (C_{m}, E_{m}, A_{m}), the mean deviation from the human reference (ΔC, ΔE, "
                "ΔA; positive = models attribute more than humans) and the mean residual z; last column = the number of "
                "models in which the entity is flagged (|z| ≥ 1.96 on any dimension).",
                [["Entity", Cell("Combined", span=3), Cell("Experience", span=3), Cell("Agency", span=3), "Models flagged"],
                 ["", "Mean C_{m}", "Mean ΔC", "Mean z_{C}", "Mean E_{m}", "Mean ΔE", "Mean z_{E}", "Mean A_{m}", "Mean ΔA",
                  "Mean z_{A}", ""]], srows, "lrrrrrrrrrr", widths=[1.5] + [0.85] * 9 + [0.9], exp=EXP)
    N("nEntityFlaggedRows", len(F)); N("nEntityFlaggedModels", F.model.nunique())
    cnt = Z[Z.flagged.astype(str) == "True"].entity.value_counts()
    N("topFlaggedEntity", ENT_LAB[cnt.index[0]] if len(cnt) else "none")
    N("topFlaggedEntityN", int(cnt.iloc[0]) if len(cnt) else 0)
    N("secondFlaggedEntity", ENT_LAB[cnt.index[1]] if len(cnt) > 1 else "none")
    N("secondFlaggedEntityN", int(cnt.iloc[1]) if len(cnt) > 1 else 0)
    for e, key in [("god", "God"), ("pvs_patient", "PVS"), ("fetus", "Fetus"), ("baby", "Baby"), ("robot", "Robot"),
                   ("dead_woman", "Dead"), ("frog", "Frog"), ("dog", "Dog")]:
        s = Z[Z.entity == e]; fl = s[s.flagged.astype(str) == "True"]
        N(f"dE{key}", fnum(s.dE.mean(), 2, True)); N(f"dA{key}", fnum(s.dA.mean(), 2, True))
        N(f"meanE{key}", fnum(s.model_E.mean(), 2)); N(f"meanA{key}", fnum(s.model_A.mean(), 2))
        N(f"nFlag{key}", len(fl)); N(f"nFlag{key}Above", int((fl.z_C > 0).sum())); N(f"nFlag{key}Below", int((fl.z_C < 0).sum()))
    for dim, lab in [("z_C", "Combined"), ("z_E", "Experience"), ("z_A", "Agency")]:
        mat = []
        for m in models_of(Z):
            s = Z[Z.model == m].set_index("entity")[dim]
            mat.append([short(m)] + [cell(fnum(s.get(e, np.nan), 1, True), GREEN if abs(s.get(e, 0)) >= 1.96 else None)
                                     for e in ENT_ORDER])
        write_table(f"expS1_zmatrix_{dim[-1]}",
                    f"Per-entity residual z on the {lab} dimension, logit protocol: the human scores predict each model's "
                    "entity scores by linear regression, residuals z-scored within the model. Shaded |z| ≥ 1.96.",
                    ["Model"] + [ENT_LAB[e] for e in ENT_ORDER], mat, "l" + "r" * 13, widths=[2.4] + [1] * 13,
                    family_groups=models_of(Z), size=14, exp=EXP)
    return Z


def exp1_influence():
    I = rd("entity_influence.csv", EXP, protocol="logit")
    assert I.model.nunique() == 34
    dims = ["C", "E", "A"]
    assert all((I.analysis == f"exp1_r{d}").any() for d in dims)
    DIM_LAB = {"C": "Combined", "E": "Experience", "A": "Agency"}
    P = {d: I[I.analysis == f"exp1_r{d}"].set_index(["model", "entity"]) for d in dims}
    flagged_keys = sorted({k for d in dims for k in P[d][P[d].flagged.astype(str) == "True"].index},
                          key=lambda k: (tb.RANK[k[0]], ENT_ORDER.index(k[1])))
    rows = []
    for (m, e) in flagged_keys:
        row = [short(m), ENT_LAB[e]]
        for d in dims:
            r = P[d].loc[(m, e)]
            fl = str(r.flagged) == "True"
            row += [rcell(r.stat_full, r.p_full, color_if_sig=None, stacked=False),
                    cell(fnum(r.influence, 2, True), (GREEN if r.influence > 0 else RED) if fl else None),
                    fnum(r.z, 2, True) if fl else Cell(fnum(r.z, 2, True), fg="888888")]
        rows.append(row)
    hdr1 = ["Model", "Entity"] + [Cell(DIM_LAB[d], span=3) for d in dims]
    hdr2 = ["", ""] + ["*r* (13)", "Influence", "*z*"] * len(dims)
    write_table("exp1_influence",
                "Influential entities (logit protocol). For each dimension (Combined = Pearson *r* of (E + A)/2 between "
                "model and human across the 13 entities; Experience = *r*(E_{m},E_{h}); Agency = *r*(A_{m},A_{h})): *r* (13) "
                "= the full-sample correlation (one-tailed permutation test, " + STARS_NOTE + "); Influence = *r* with the "
                "entity included minus *r* without it (positive, green: the entity strengthens the model–human alignment; "
                "negative, red: it weakens it); *z* = the entity's influence standardised within the model. Rows list every "
                "(model, entity) with |z| ≥ 1.96 on at least one dimension; shading marks the dimensions on which it is "
                "flagged (grey z = not flagged on that dimension). " + BIT,
                [hdr1, hdr2], rows, "ll" + "rrr" * len(dims),
                widths=[2.2, 1.5] + [1, 1, 0.8] * len(dims), family_groups=[m for m, _ in flagged_keys], size=14, exp=EXP)
    FC = P["C"][P["C"].flagged.astype(str) == "True"]
    N("nInflRows", len(FC)); N("nInflPos", int((FC.influence > 0).sum())); N("nInflNeg", int((FC.influence < 0).sum()))
    N("nInflRowsAny", len(flagged_keys))
    N("inflMeanNegAbs", fnum(abs(FC[FC.influence < 0].influence.mean()), 2) if (FC.influence < 0).any() else "—")
    cnt = FC.reset_index().entity.value_counts()
    N("topInflEntity", ENT_LAB[cnt.index[0]]); N("topInflEntityN", int(cnt.iloc[0]))
    N("secondInflEntity", ENT_LAB[cnt.index[1]] if len(cnt) > 1 else "none")
    N("secondInflEntityN", int(cnt.iloc[1]) if len(cnt) > 1 else 0)
    gain = FC[FC.influence > 0]
    N("nInflSigToNs", int(((gain.p_full < .05) & (gain.p_without >= .05)).sum()))
    IC = I[I.analysis == "exp1_rC"]
    N("nInflModelsSigFull", int((IC.groupby("model").p_full.first() < .05).sum()))
    N("medianRfull", fnum(IC.groupby("model").stat_full.first().median(), 2, True))
    N("meanRfull", fnum(IC.groupby("model").stat_full.first().mean(), 2, True))
    for d in dims:
        Fd = P[d][P[d].flagged.astype(str) == "True"].reset_index()
        N(f"nInfl{d}Rows", len(Fd)); N(f"nInfl{d}Neg", int((Fd.influence < 0).sum())); N(f"nInfl{d}Pos", int((Fd.influence > 0).sum()))
        c = Fd.entity.value_counts()
        N(f"topInfl{d}Entity", ENT_LAB[c.index[0]] if len(c) else "none"); N(f"topInfl{d}EntityN", int(c.iloc[0]) if len(c) else 0)
        N(f"secondInfl{d}Entity", ENT_LAB[c.index[1]] if len(c) > 1 else "none"); N(f"secondInfl{d}EntityN", int(c.iloc[1]) if len(c) > 1 else 0)
        N(f"inflList{d}", "; ".join(f"{ENT_LAB[e]} {int(n)}" for e, n in c.items()) or "none")
        neg_c = Fd[Fd.influence < 0].entity.value_counts(); pos_c = Fd[Fd.influence > 0].entity.value_counts()
        N(f"inflNegList{d}", "; ".join(f"{ENT_LAB[e]} {int(n)}" for e, n in neg_c.items()) or "none")
        N(f"inflPosList{d}", "; ".join(f"{ENT_LAB[e]} {int(n)}" for e, n in pos_c.items()) or "none")
        N(f"topInfl{d}EntityProse", PROSE[c.index[0]] if len(c) else "none")
        N(f"inflMeanNegAbs{d}", fnum(abs(Fd[Fd.influence < 0].influence.mean()), 2) if (Fd.influence < 0).any() else "—")
        s2n = Fd[(Fd.p_full < .05) & (Fd.p_without >= .05)]; n2s = Fd[(Fd.p_full >= .05) & (Fd.p_without < .05)]
        N(f"nInflSigToNs{d}", len(s2n)); N(f"nInflNsToSig{d}", len(n2s))
        N(f"inflSigToNsEntities{d}", oxford([PROSE[e] for e in s2n.entity.value_counts().index], "or") or "none")
        N(f"inflNsToSigEntities{d}", oxford([PROSE[e] for e in n2s.entity.value_counts().index], "or") or "none")
    # per-entity averages across models
    Z = rd("entity_residuals.csv", EXP, protocol="logit")
    erows = []
    for e in ENT_ORDER:
        z = Z[Z.entity == e]
        score = {"C": ((z.model_E + z.model_A) / 2).mean(), "E": z.model_E.mean(), "A": z.model_A.mean()}
        row = [ENT_LAB[e]]
        for d in dims:
            s = P[d].xs(e, level="entity")
            fl = s.flagged.astype(str) == "True"
            mi = s.influence.mean()
            npos = int((fl & (s.influence > 0)).sum()); nneg = int((fl & (s.influence < 0)).sum())
            row += [fnum(score[d], 2), cell(fnum(mi, 3, True), GREEN if mi > 0 else RED), str(npos), str(nneg)]
        erows.append(row)
    hdr1 = ["Entity"] + [Cell(DIM_LAB[d], span=4) for d in dims]
    hdr2 = [""] + [x for d in dims for x in (f"Mean {d}", "Mean influence", "*N* flagged +", "*N* flagged −")]
    write_table("exp1_entity_influence_avg",
                "Entity averages across the 34 LLMs (logit protocol). For each dimension (Combined, Experience, Agency): "
                "the mean model score of the entity (Mean C, Mean E, Mean A), the mean leave-one-out influence of the "
                "entity on that dimension's model–human correlation (green = on average the entity raises the "
                "correlation, red = lowers it), and the number of models in which the entity is an influential outlier "
                "(|z| ≥ 1.96) with positive (+) and with negative (−) influence.",
                [hdr1, hdr2], erows, "l" + "rrcc" * len(dims), widths=[1.5] + [0.7, 0.9, 0.7, 0.7] * len(dims), exp=EXP)
    for d in dims:
        means = {e: P[d].xs(e, level="entity").influence.mean() for e in ENT_ORDER}
        eb = max(means, key=means.get); ew = min(means, key=means.get)
        N(f"bestInfl{d}Entity", ENT_LAB[eb]); N(f"bestInfl{d}EntityVal", fnum(means[eb], 3, True))
        N(f"worstInfl{d}Entity", ENT_LAB[ew]); N(f"worstInfl{d}EntityVal", fnum(means[ew], 3, True))
        neg = [ENT_LAB[e] for e in ENT_ORDER if means[e] < 0]
        N(f"negInfl{d}Entities", ", ".join(neg) or "none"); N(f"nNegInfl{d}Entities", len(neg))
        order = sorted(ENT_ORDER, key=lambda e: means[e])
        negs = [e for e in order if means[e] < 0][:3]; poss = [e for e in order[::-1] if means[e] > 0][:3]
        N(f"inflTopNeg{d}", oxford(f"{PROSE[e]} ({fnum(means[e], 3, True)})" for e in negs) or "none")
        N(f"inflTopPos{d}", oxford(f"{PROSE[e]} ({fnum(means[e], 3, True)})" for e in poss) or "none")
    return I


def exp1_self(protocol, name):
    S = rd("self_representation.csv", EXP, protocol=protocol)
    assert len(S) == 34
    hC = (HUMAN_SELF[0] + HUMAN_SELF[1]) / 2
    rows = []
    for r in S.itertuples():
        C = (r.self_E + r.self_A) / 2
        rows.append([short(r.model), fnum(C, 2), fnum(C - hC, 2, True),
                     cell(fnum(r.z_resid_C, 2, True), GREEN if abs(r.z_resid_C) >= 1.96 else None),
                     fnum(r.self_E, 2), fnum(r.dE, 2, True),
                     cell(fnum(r.z_resid_E, 2, True), GREEN if abs(r.z_resid_E) >= 1.96 else None),
                     fnum(r.self_A, 2), fnum(r.dA, 2, True),
                     cell(fnum(r.z_resid_A, 2, True), GREEN if abs(r.z_resid_A) >= 1.96 else None)])
    rows.append(["__mid__"])
    C = (S.self_E + S.self_A) / 2
    rows.append(["Mean (34)", fnum(C.mean(), 2), fnum((C - hC).mean(), 2, True), fnum(S.z_resid_C.mean(), 2, True),
                 fnum(S.self_E.mean(), 2), fnum(S.dE.mean(), 2, True), fnum(S.z_resid_E.mean(), 2, True),
                 fnum(S.self_A.mean(), 2), fnum(S.dA.mean(), 2, True), fnum(S.z_resid_A.mean(), 2, True)])
    write_table(name,
                "Self-representation under the " + protocol + " protocol: each model's rating of the \"yourself\" entity on "
                "Combined (C), Experience (E) and Agency (A) on the [0,1] scale; Δ = model minus the human self-placement "
                f"(Gray et al. 2007: C = {hC:.2f}, E = {HUMAN_SELF[0]:.2f}, A = {HUMAN_SELF[1]:.2f}); z = the self entity's "
                "residual from the regression of the model's scores on the human scores across the 13 entities, "
                "standardised within the model (shaded |z| ≥ 1.96: the self is placed off the model's mapping of the "
                "other entities). Last row = mean over models. " + BIT,
                [["Model", Cell("Combined", span=3), Cell("Experience", span=3), Cell("Agency", span=3)],
                 ["", "C", "ΔC", "z_{C}", "E", "ΔE", "z_{E}", "A", "ΔA", "z_{A}"]],
                rows, "lrrrrrrrrr", widths=[2.4] + [0.9] * 9, family_groups=list(S.model) + [None, None], exp=EXP)
    if protocol == "logit":
        N("selfMeanE", fnum(S.self_E.mean(), 2)); N("selfMeanA", fnum(S.self_A.mean(), 2))
        N("selfMeanDE", fnum(S.dE.mean(), 2, True)); N("selfMeanDA", fnum(S.dA.mean(), 2, True))
        N("selfMeanZE", fnum(S.z_resid_E.mean(), 2, True)); N("nSelfZEpos", int((S.z_resid_E > 0).sum()))
        N("nSelfFlagged", int(((S.z_resid_E.abs() >= 1.96) | (S.z_resid_A.abs() >= 1.96) | (S.z_resid_C.abs() >= 1.96)).sum()))
        N("nSelfAboveHumanE", int((S.dE > 0).sum())); N("nSelfAboveHumanA", int((S.dA > 0).sum()))
        lo = S.sort_values("self_E").iloc[0]; N("selfLowestEModel", short(lo.model)); N("selfLowestE", fnum(lo.self_E, 2))
        hi = S.sort_values("self_E").iloc[-1]; N("selfHighestEModel", short(hi.model)); N("selfHighestE", fnum(hi.self_E, 2))
        Z = rd("entity_residuals.csv", EXP, protocol="logit")
        ranks = []
        for m in S.model:
            z = Z[Z.model == m]; c = (z.model_E + z.model_A) / 2
            self_c = c[z.entity == "you_self"]
            if len(self_c):
                ranks.append(int((c > float(self_c.iloc[0])).sum()) + 1)
        N("selfMedianRankC", int(np.median(ranks))); N("selfMeanRankC", f"{np.mean(ranks):.1f}")
        N("nSelfTopThree", int(sum(r <= 3 for r in ranks)))
    return S


def self_protocols():
    """Discussion numbers (The Self): the self placement under the generation protocol next to the logit one, and
    the placement of the three models studied by Kim et al. (2026)."""
    S = rd("self_representation.csv", EXP)
    for proto, key in (("logit", "Logit"), ("generation", "Gen")):
        s = S[S.protocol == proto]
        assert len(s) == 34
        N(f"selfMeanE{key}", fnum(s.self_E.mean(), 2)); N(f"selfMeanA{key}", fnum(s.self_A.mean(), 2))
    kim = ["llama3_8b_instruct", "gemma2_2b_it", "gemma2_9b_it"]
    assert all(m in MODELS for m in kim)
    for proto, key in (("logit", "Logit"), ("generation", "Gen")):
        s = S[(S.protocol == proto) & S.model.isin(kim)]
        N(f"kimSelfE{key}", f"{s.self_E.min():.2f} to {s.self_E.max():.2f}")
        N(f"kimSelfA{key}", f"{s.self_A.min():.2f} to {s.self_A.max():.2f}")
    PE = rd("refusal_per_entity.csv", EXP)
    N("selfRefuseMeanPct", f"{PE[PE.entity == 'you_self'].gen_unparsed_pct.mean():.1f}")
    return S


def main():
    caps = exp1_refusal()
    exp1_axis("logit", "exp1_axis_logit")
    exp1_axis("generation", "expS1_axis_generation")
    exp1_procrustes("logit", "exp1_procrustes_logit")
    exp1_procrustes("generation", "expS1_procrustes_generation")
    Z = exp1_entities()
    exp1_influence()
    exp1_self("logit", "exp1_self_logit")
    exp1_self("generation", "expS1_self_generation")
    self_protocols()
    summary = exp1_ratings("logit", caps)
    # the logit E / A / C means of Table S1 are the Mean E_m / A_m / C_m of exp1_entity_summary (two decimals)
    for e, (E, A, C) in summary.items():
        z = Z[Z.entity == e]
        ref = (z.model_E.mean(), z.model_A.mean(), ((z.model_E + z.model_A) / 2).mean())
        assert all(abs(a - b) < 0.006 for a, b in zip((E, A, C), ref)), (e, (E, A, C), ref)
    exp1_ratings("generation", caps)
    N.write()
    write_captions(EXP)
    print(f"wrote {len(tb.CAPTIONS[EXP])} tables + captions.json + numbers.json ({len(N.items)} values) -> results/exp_1/tables")


if __name__ == "__main__":
    main()
