#!/usr/bin/env python3
"""Experiment 4: fit the two-dimensional mind subspace of each model under the three RSA models.

  --source original   Gray faithful: the 13 Gray characters, "Think about {X}." period-token activations
                      (Experiment 2), ratings = the model's own Experiment 1 logit (E, A) map. The layer
                      is the peak of the Experiment 2 RSA against the model's own map (cell
                      verbatim|period|raw|model|combined of results/exp_2/rsa_results.json), after
                      excluding the first 10 % of layers.
  --source noself     No self: the same minus "yourself" (12 characters); the layer-wise RSA is
                      recomputed on the 12-entity RDMs (10,000 permutations, md5 seed) to pick the layer.
  --source set120     Expanded: the 120-entity set, "Consider {X}." last-token activations and the
                      model's own 0–100 ratings (1_extract_set120.py), layer by the same RSA rule.
At the chosen layer, kernel ridge regression with refit-LOO penalty selection maps the (centred)
activations to (E, A) and the two weight vectors are orthonormalised (utils.subspace).

Usage:   python 2_fit_directions.py --source original|noself|set120 [--models m1 m2 ...] [--overwrite]
         (CPU: seconds per model for original, ~1 min for noself, ~10 min for set120)
Output:  results/exp_4/directions/<model>_<source>_dir.npz
         keys: layers [L], Q_L{L} (hidden, 2) float32, X_mean_L{L}, Y (k, 2), entity_keys, lambdas, r2_loo,
               r2_train, n_layers; for noself / set120 also rhos, p_perm, peak_layer (RSA peak), peak_used,
               n_sig, p_cluster, and the Experience-only / Agency-only RSA (rhos_experience, ...), E, A.
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist, squareform

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import paths, stats, coords, data, pack_data  # noqa: E402
from utils.models import MODEL_LIST  # noqa: E402
from utils.subspace import fit_subspace, eligible_layers, peak_layer, md5seed  # noqa: E402

SOURCES = ["original", "noself", "set120"]


def fit_original(m):
    import json
    rsa = json.load(open(paths.results_dir(2) / "rsa_results.json"))["models"]
    if m not in rsa:
        raise FileNotFoundError(f"{m} not in results/exp_2/rsa_results.json (run exp2 2_rsa.py first)")
    cell = rsa[m]["cells"]["verbatim|period|raw|model|combined"]
    nL = int(cell["n_layers"])
    pk = peak_layer(cell["rhos"], cell["peak_layer"], nL)
    g = data.gray13_acts(m, pk)
    ents = g["entity_keys"]
    xy = coords.model_logit_coords(m)
    keys = [e for e in ents if e in xy]
    idx = [ents.index(e) for e in keys]
    Y = np.array([[xy[e].E, xy[e].A] for e in keys])
    X = np.asarray(g["acts"], np.float32)[idx].astype(np.float64)
    Q, W, lam, r2_loo, r2_train = fit_subspace(X, Y)
    payload = dict(layers=np.array([pk]), entity_keys=np.array(keys), ref_name=np.array("M"), Y=Y,
                   position=np.array("verbatim|period"), loo_method=np.array("refit"),
                   created=np.array(datetime.now().isoformat()), n_layers=np.array(nL),
                   rhos=np.asarray(cell["rhos"], float), p_perm=np.asarray(cell["p_perm"], float),
                   peak_layer=np.array(int(cell["peak_layer"])), peak_used=np.array(pk),
                   p_cluster=np.array(float(cell["p_cluster"])))
    payload[f"Q_L{pk}"] = Q
    payload[f"X_mean_L{pk}"] = X.mean(0).astype(np.float32)
    payload.update(lambdas=np.array([lam]), r2_loo=np.array([r2_loo]), r2_train=np.array([r2_train]))
    return payload, pk, len(keys), r2_loo


def load_source(m, source):
    """(entity keys, per-layer RDMs (nL, k, k), E, A on [0, 1], activation getter(layer) -> (k, hidden))."""
    if source == "set120":
        s = data.set120_rdms(m)
        E = np.asarray(s["E"], float) / 100.0
        A = np.asarray(s["A"], float) / 100.0
        ok = np.isfinite(E) & np.isfinite(A)
        keys = [k for k, o in zip(s["entities"], ok) if o]
        idx = np.where(ok)[0]
        rdms = s["rdms"][:, idx][:, :, idx]

        def acts_at(L):
            a = data.set120_acts(m, L)
            assert [str(x) for x in a["entities"]] == list(s["entities"])
            return np.nan_to_num(np.asarray(a["acts"], np.float64))[idx]
        return keys, rdms, E[ok], A[ok], acts_at
    if source == "noself":
        rd = data.gray13_rdms(m, "fit")
        ents = rd["entity_keys"]
        xy = coords.model_logit_coords(m)
        keys = [e for e in ents if e in xy and e != "you_self"]
        idx = [ents.index(e) for e in keys]
        rdms = rd["rdms"][:, idx][:, :, idx]
        E = np.array([xy[e].E for e in keys]); A = np.array([xy[e].A for e in keys])

        def acts_at(L):
            a = data.gray13_acts(m, L)
            assert a["entity_keys"] == ents
            return np.asarray(a["acts"], np.float32).astype(np.float64)[idx]
        return keys, rdms, E, A, acts_at
    raise ValueError(source)


def fit_rsa_source(m, source):
    keys, rdms, E, A, acts_at = load_source(m, source)
    if len(keys) < 6:
        raise RuntimeError(f"{m}: only {len(keys)} entities")
    nL = rdms.shape[0]
    Y = np.column_stack([E, A])
    ref_comb = squareform(pdist(Y))
    ref_exp = squareform(pdist(E[:, None]))
    ref_agy = squareform(pdist(A[:, None]))
    seed = md5seed(f"{source}|{m}")
    rc = stats.layerwise_rsa(rdms, ref_comb, seed=seed, tail="greater")
    re = stats.layerwise_rsa(rdms, ref_exp, seed=seed + 2, tail="greater")
    ra = stats.layerwise_rsa(rdms, ref_agy, seed=seed + 3, tail="greater")
    rhos = np.asarray(rc["rhos"]); pperm = np.asarray(rc["p_perm"])
    eligible = eligible_layers(nL)
    pk = int(rc["peak_layer"])
    if pk not in eligible:
        pk = max(eligible, key=lambda L: rhos[L])
    X = acts_at(pk)
    Q, W, lam, r2_loo, r2_train = fit_subspace(X, Y)
    payload = dict(layers=np.array([pk]), entity_keys=np.array(keys),
                   ref_name=np.array("set120" if source == "set120" else "noselfM"),
                   position=np.array("set120|last" if source == "set120" else "verbatim|period"),
                   Y=Y.astype(np.float32), lambdas=np.array([lam]), r2_loo=np.array([r2_loo]), r2_train=np.array([r2_train]),
                   rhos=rhos, p_perm=pperm, peak_layer=np.array(int(rc["peak_layer"])), peak_used=np.array(pk),
                   n_sig=np.array(int((pperm < 0.05).sum())), p_cluster=np.array(float(rc["p_cluster"])),
                   rhos_experience=np.asarray(re["rhos"]), p_perm_experience=np.asarray(re["p_perm"]),
                   peak_experience=np.array(int(re["peak_layer"])),
                   rhos_agency=np.asarray(ra["rhos"]), p_perm_agency=np.asarray(ra["p_perm"]),
                   peak_agency=np.array(int(ra["peak_layer"])),
                   n_layers=np.array(nL), E=E, A=A, created=np.array(datetime.now().isoformat()))
    payload[f"Q_L{pk}"] = Q
    payload[f"X_mean_L{pk}"] = X.mean(0).astype(np.float32)
    return payload, pk, len(keys), r2_loo


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, choices=SOURCES)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    out_dir = paths.directions_dir()
    for m in (args.models or MODEL_LIST):
        out = out_dir / f"{m}_{args.source}_dir.npz"
        if out.exists() and not args.overwrite:
            print(f"[skip] {out.name} exists")
            continue
        try:
            payload, pk, k, r2 = fit_original(m) if args.source == "original" else fit_rsa_source(m, args.source)
        except FileNotFoundError as e:
            print(f"[skip] {m}: {e}")
            continue
        np.savez_compressed(out, **payload)
        print(f"{m} [{args.source}]: k={k} layer L{pk} r2_loo={r2:.2f} -> {out.name}", flush=True)
        # keep the compact activation files in step with the fitted layers when the raw files are present
        if args.source == "set120" and data.raw_set120(m) is not None:
            pack_data.pack_set120_acts(m, pk)
        elif args.source in ("original", "noself") and data.raw_gray13_acts(m) is not None:
            pack_data.pack_gray13_acts(m, [pk], merge=True)
    print(f"DONE {datetime.now():%H:%M}")


if __name__ == "__main__":
    main()
