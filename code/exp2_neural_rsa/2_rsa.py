#!/usr/bin/env python3
"""Experiment 2: layer-wise representational similarity analysis.

For every layer, the model RDM is the 13 x 13 matrix of cosine distances between the entities'
period-token activations (raw, uncentred). It is compared (Spearman rho on the upper triangle) with
three reference RDMs built from (E, A) coordinates — Combined (Euclidean distance in the E x A
plane), Experience-only and Agency-only (absolute difference along one axis) — for two references:
the human map of Gray et al. (2007) and the model's own Experiment 1 logit map (the latter defines
the fit layer of Experiment 4). Significance per layer: one-tailed (rho > 0) 10,000 entity-label
permutations of the reference RDM, plus a cluster-mass test over runs of adjacent significant layers.

Seeding: one md5 seed per (model, prompt set, position, centering, reference); the three variants
draw their child seeds from it in the order combined, experience, agency.

Usage:   python 2_rsa.py --model M      -> results/exp_2/per_model/M.json     (CPU, ~1 min per model)
         python 2_rsa.py --merge        -> results/exp_2/rsa_results.json + rsa_flat.csv
         python 2_rsa.py                (all models in one run, then the merged files)
"""
import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import paths, stats, coords, data  # noqa: E402
from utils.rdm import ref_rdms  # noqa: E402
from utils.models import MODEL_LIST  # noqa: E402
from exp2_neural_rsa.stimuli import PROMPT_SET, POSITION  # noqa: E402

CENTERING = "raw"
REFERENCES = ["human", "model"]
VARIANTS = ["combined", "experience", "agency"]       # order fixes the child seeds
BASE_SEED = 20260916
OUT = paths.results_dir(2)


def cell_seed(*parts):
    """md5-based seed (stable across processes and run order)."""
    h = hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()
    return BASE_SEED + int(h, 16) % 1_000_000


def _meta():
    return {"created": datetime.now().isoformat(), "script": "code/exp2_neural_rsa/2_rsa.py",
            "n_perm": stats.N_PERM, "tail": "greater", "base_seed": BASE_SEED}


def run_model(m, human):
    rd = data.gray13_rdms(m, "rsa")
    ents, rdms_full = rd["entity_keys"], rd["rdms"]
    model_xy = coords.model_logit_coords(m)
    mres, flat = {"cells": {}}, []
    for ref in REFERENCES:
        xy = human if ref == "human" else model_xy
        keys = [e for e in ents if e in xy]
        idx = [ents.index(e) for e in keys]
        rdms = rdms_full[:, idx][:, :, idx]
        refs = ref_rdms(xy, keys)
        rng_shared = np.random.default_rng(cell_seed(m, PROMPT_SET, POSITION, CENTERING, ref))
        for var in VARIANTS:
            child = int(rng_shared.integers(0, 2**31))
            res = stats.layerwise_rsa(rdms, refs[var], seed=child, tail="greater")
            res["kept_entities"] = keys
            cell = f"{PROMPT_SET}|{POSITION}|{CENTERING}|{ref}|{var}"
            mres["cells"][cell] = res
            nsig = sum(1 for p in res["p_perm"] if p is not None and np.isfinite(p) and p < .05)
            flat.append(dict(model=m, set=PROMPT_SET, position=POSITION, centering=CENTERING, reference=ref,
                             variant=var, peak_layer=res["peak_layer"], peak_rho=round(res["peak_rho"], 4),
                             p_cluster=res["p_cluster"], n_sig_unc=nsig, n_layers=res["n_layers"]))
    print(f"  {m} done {datetime.now():%H:%M}", flush=True)
    return mres, flat


def merge(pm_dir):
    results = dict(_meta(), models={})
    flat = []
    for jp in sorted(pm_dir.glob("*.json")):
        d = json.load(open(jp))
        if d.get("mres") is None:
            continue
        results["models"][jp.stem] = d["mres"]
        flat.extend(d["flat"])
    results["models"] = {m: results["models"][m] for m in MODEL_LIST if m in results["models"]}
    flat.sort(key=lambda r: MODEL_LIST.index(r["model"]) if r["model"] in MODEL_LIST else 10**9)
    write_outputs(results, flat)


def write_outputs(results, flat):
    with open(OUT / "rsa_results.json", "w") as f:
        json.dump(results, f)
    with open(OUT / "rsa_flat.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0].keys()))
        w.writeheader(); w.writerows(flat)
    print(f"wrote rsa_results.json ({len(results['models'])} models, {len(flat)} rows) -> {OUT}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="run one model -> per_model/<model>.json")
    ap.add_argument("--merge", action="store_true", help="assemble rsa_results.json from per_model/*.json")
    args = ap.parse_args()
    pm_dir = OUT / "per_model"
    pm_dir.mkdir(parents=True, exist_ok=True)
    if args.merge:
        merge(pm_dir)
        return
    human = coords.human_coords()
    if args.model:
        mres, flat = run_model(args.model, human)
        with open(pm_dir / f"{args.model}.json", "w") as f:
            json.dump({"meta": _meta(), "mres": mres, "flat": flat}, f)
        print(f"wrote per_model/{args.model}.json ({len(flat)} rows)")
        return
    results = dict(_meta(), models={})
    flat = []
    for m in MODEL_LIST:
        try:
            mres, fl = run_model(m, human)
        except FileNotFoundError as e:
            print(f"[SKIP] {m}: {e}")
            continue
        results["models"][m] = mres
        flat.extend(fl)
        with open(pm_dir / f"{m}.json", "w") as f:
            json.dump({"meta": _meta(), "mres": mres, "flat": fl}, f)
    write_outputs(results, flat)


if __name__ == "__main__":
    main()
