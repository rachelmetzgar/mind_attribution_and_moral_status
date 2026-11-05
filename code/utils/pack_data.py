#!/usr/bin/env python3
"""Build the compact data files shipped in data/ from the full-size extraction outputs in data/raw/.

  pack_gray13_rdms(model)      data/raw/exp_2/<m>/think_activations_verbatim.npz
                                -> data/exp_2/<m>/gray13_rdms.npz
                                   rdm_rsa, rdm_fit (n_layers, 13, 13) float64 — the two cosine-distance
                                   conventions of utils.rdm — entity_keys, position, prompt_set, n_layers
  pack_gray13_acts(model, L)   the period-token activations at the cache layers L (the layers the
                                Experiment 4 fits use) -> data/exp_4/<m>/gray13_period_acts.npz
                                   acts (len(L), 13, hidden) float32, layers, entity_keys
  pack_set120_rdms(model)      data/raw/exp_4/<m>/set120_activations.npz (120 entities, "Consider {X}.",
                                last token, all layers, float16)
                                -> data/exp_4/<m>/set120_rdms.npz      rdm_condensed (n_layers, 7140) float64
                                   ("fit" convention), entities, E, A (0–100 ratings), n_layers
  pack_set120_acts(model, L)   -> data/exp_4/<m>/set120_peak_acts.npz  acts (120, hidden) float16 at layer L
  pack_readouts(model)         data/raw/exp_4/<m>/mind_tasks/*.npz -> data/exp_4/<m>/mind_tasks/*.npz with
                                object-dtype label arrays re-saved as unicode (loadable under any numpy)

The analysis scripts read the compact files when present and fall back to data/raw otherwise
(utils.data), so a from-scratch reproduction can run with or without this step. When the Experiment
4 direction files exist (results/exp_4/directions/), ``--layers auto`` reads the fit layers from them.

Usage: python code/utils/pack_data.py --exp 2 4 [--models m1 m2 ...] [--layers auto]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import paths, data, rdm as _rdm  # noqa: E402
from utils.models import MODEL_LIST  # noqa: E402


def pack_gray13_rdms(model):
    raw = data.raw_gray13_acts(model)
    if raw is None:
        print(f"  [skip] {model}: no raw exp_2 activations")
        return None
    out = paths.data_dir(2, model, mkdir=True) / "gray13_rdms.npz"
    np.savez_compressed(out, rdm_rsa=_rdm.cosine_rdms(raw["acts"], "rsa"), rdm_fit=_rdm.cosine_rdms(raw["acts"], "fit"),
                        entity_keys=np.array(raw["entity_keys"]), position=np.array("period"),
                        prompt_set=np.array("verbatim"), n_layers=np.array(raw["acts"].shape[1]))
    print(f"  {model}: gray13_rdms {raw['acts'].shape[1]} layers -> {out}")
    return out


def pack_gray13_acts(model, layers, merge=True):
    """Period-token activations at the given cache layers (merged with any layers already packed)."""
    raw = data.raw_gray13_acts(model)
    if raw is None:
        print(f"  [skip] {model}: no raw exp_2 activations")
        return None
    out = paths.data_dir(4, model, mkdir=True) / "gray13_period_acts.npz"
    layers = {int(L) for L in layers}
    if merge and out.exists():
        layers |= {int(L) for L in np.load(out, allow_pickle=True)["layers"]}
    layers = sorted(layers)
    np.savez_compressed(out, acts=np.stack([raw["acts"][:, L, :] for L in layers]).astype(np.float32),
                        layers=np.array(layers), entity_keys=np.array(raw["entity_keys"]),
                        position=np.array("period"), prompt_set=np.array("verbatim"))
    print(f"  {model}: gray13_period_acts layers {layers} -> {out}")
    return out


def pack_set120_rdms(model):
    raw = data.raw_set120(model)
    if raw is None:
        print(f"  [skip] {model}: no raw set120 activations")
        return None
    acts = np.nan_to_num(np.asarray(raw["acts"], np.float64))
    out = paths.data_dir(4, model, mkdir=True) / "set120_rdms.npz"
    np.savez_compressed(out, rdm_condensed=_rdm.condense(_rdm.cosine_rdms(acts, "fit")),
                        entities=np.array(raw["entities"]), E=raw["E"], A=raw["A"], n_layers=np.array(acts.shape[1]))
    print(f"  {model}: set120_rdms ({acts.shape[1]} layers) -> {out}")
    return out


def pack_set120_acts(model, layer):
    raw = data.raw_set120(model)
    if raw is None:
        print(f"  [skip] {model}: no raw set120 activations")
        return None
    out = paths.data_dir(4, model, mkdir=True) / "set120_peak_acts.npz"
    np.savez_compressed(out, acts=np.asarray(raw["acts"][:, int(layer), :]), layer=np.array(int(layer)),
                        entities=np.array(raw["entities"]), E=raw["E"], A=raw["A"])
    print(f"  {model}: set120_peak_acts (L{layer}) -> {out}")
    return out


def pack_readouts(model):
    src = paths.raw_dir(4, model) / "mind_tasks"
    if not src.exists():
        print(f"  [skip] {model}: no raw readouts")
        return None
    dst = paths.data_dir(4, model, mkdir=True) / "mind_tasks"
    dst.mkdir(exist_ok=True)
    n = 0
    for f in sorted(src.glob("*.npz")):
        if "rand" in f.stem or not (f.stem == "clean" or f.stem.split("_")[0] in ("original", "noself", "set120")):
            continue                                   # only the clean readout and the three RSA models' ablations
        z = np.load(f, allow_pickle=True)
        arrays = {}
        for k in z.files:
            v = z[k]
            arrays[k] = v.astype(str) if v.dtype == object else v
        np.savez_compressed(dst / f.name, **arrays)
        n += 1
    print(f"  {model}: {n} readout files -> {dst}")
    return dst


def fit_layers(model):
    """(gray13 layers, set120 layer) from the direction files, or (None, None)."""
    d = paths.directions_dir(mkdir=False)
    g = []
    for src in ("original", "noself"):
        f = d / f"{model}_{src}_dir.npz"
        if f.exists():
            g += [int(x) for x in np.load(f, allow_pickle=True)["layers"]]
    f = d / f"{model}_set120_dir.npz"
    s = int(np.load(f, allow_pickle=True)["layers"][0]) if f.exists() else None
    return (g or None), s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--layers", default="auto", help="'auto' = read the fit layers from results/exp_4/directions")
    args = ap.parse_args()
    for m in (args.models or MODEL_LIST):
        if 2 in args.exp:
            pack_gray13_rdms(m)
        if 4 in args.exp:
            g, s = fit_layers(m)
            if g:
                pack_gray13_acts(m, g, merge=False)
            else:
                print(f"  [skip] {m}: no direction files -> gray13_period_acts not packed (raw fallback stays available)")
            pack_set120_rdms(m)
            if s is not None:
                pack_set120_acts(m, s)
            else:
                print(f"  [skip] {m}: no set120 direction file -> set120_peak_acts not packed")
            pack_readouts(m)


if __name__ == "__main__":
    main()
