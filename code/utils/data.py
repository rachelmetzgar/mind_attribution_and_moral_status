"""Loaders for the shipped model outputs (data/exp_N/<model>/, see data/README.md).

The zips in data/ are unpacked on first use. Experiments 1 and 3 ship the elicitation outputs
themselves. For Experiments 2 and 4 the shipped files are compact derivatives of the hidden-state
activations (per-layer RDMs and the activations of the layers the fits use); when the full
activation files produced by the extraction scripts are present under data/raw/, the loaders
compute the same quantities from them instead, so a from-scratch reproduction and a reproduction
from the shipped data follow one code path.
"""
import zipfile

import numpy as np

from . import paths, rdm as _rdm


def ensure_unzipped(exp):
    """Unpack data/exp_N*.zip into data/ when data/exp_N/ does not exist yet."""
    d = paths.data_dir(exp)
    if d.exists():
        return d
    zips = sorted(paths.DATA.glob(f"{paths.EXP_NAME[exp]}*.zip"))
    if not zips:
        raise FileNotFoundError(f"neither {d} nor a zip for it exists; see data/README.md")
    for z in zips:
        with zipfile.ZipFile(z) as zf:
            zf.extractall(paths.DATA)
    return d


def _load(path):
    return np.load(path, allow_pickle=True)


def _first(exp, model, *names, raw=False):
    """First existing file among names under data/exp_N/<model>/ (or data/raw/...)."""
    base = paths.raw_dir(exp, model) if raw else ensure_unzipped(exp) / model
    for n in names:
        if (base / n).exists():
            return base / n
    return None


# ── Experiment 1: mind attribution ratings ──────────────────────────────────
def exp1_logit(model):
    return _load(ensure_unzipped(1) / model / "logit_v2_individual_original.npz")


def exp1_generation(model):
    return _load(ensure_unzipped(1) / model / "repeated_individual_original.npz")


# ── Experiment 3: moral judgments ───────────────────────────────────────────
def exp3_logit(model):
    return _load(ensure_unzipped(3) / model / "logit_v2_judgment_matrix.npz")


def exp3_generation(model):
    return _load(ensure_unzipped(3) / model / "repeated_judgment_matrix.npz")


# ── Experiment 2: "Think about X." activations ──────────────────────────────
def raw_gray13_acts(model):
    """Full period-token activations (13, n_layers, hidden) float32 from data/raw/exp_2, or None."""
    f = paths.raw_dir(2, model) / "think_activations_verbatim.npz"
    if not f.exists():
        return None
    z = _load(f)
    acts = z["activations"]
    if acts.ndim == 4:                      # (positions, 13, nL, d): take the period position
        pos = [str(p) for p in z["positions"]]
        acts = acts[pos.index("period")]
    return {"acts": np.asarray(acts, np.float32), "entity_keys": [str(e) for e in z["entity_keys"]]}


def gray13_rdms(model, mode="rsa"):
    """Per-layer 13 x 13 cosine RDMs (float64) and the entity order; mode = "rsa" | "fit"."""
    f = _first(2, model, "gray13_rdms.npz")
    if f is not None:
        z = _load(f)
        return {"rdms": np.asarray(z[f"rdm_{mode}"], np.float64), "entity_keys": [str(e) for e in z["entity_keys"]]}
    raw = raw_gray13_acts(model)
    if raw is None:
        raise FileNotFoundError(f"{model}: no gray13_rdms.npz in data/exp_2 and no raw activations")
    return {"rdms": _rdm.cosine_rdms(raw["acts"], mode), "entity_keys": raw["entity_keys"]}


def gray13_acts(model, layer):
    """Period-token activations (13, hidden) float32 at one cache layer."""
    f = _first(4, model, "gray13_period_acts.npz")
    if f is not None:
        z = _load(f)
        layers = [int(x) for x in z["layers"]]
        if int(layer) in layers:
            return {"acts": np.asarray(z["acts"][layers.index(int(layer))], np.float32),
                    "entity_keys": [str(e) for e in z["entity_keys"]]}
    raw = raw_gray13_acts(model)
    if raw is None:
        raise FileNotFoundError(f"{model}: layer {layer} activations are not in gray13_period_acts.npz "
                                f"and no raw activations exist (run exp2 1_extract.py)")
    return {"acts": raw["acts"][:, int(layer), :], "entity_keys": raw["entity_keys"]}


# ── Experiment 4: expanded 120-entity set ───────────────────────────────────
def raw_set120(model):
    f = paths.raw_dir(4, model) / "set120_activations.npz"
    if not f.exists():
        return None
    z = _load(f)
    return {"acts": np.asarray(z["acts"]), "entities": [str(e) for e in z["entities"]],
            "E": np.asarray(z["E"], float), "A": np.asarray(z["A"], float)}


def set120_rdms(model):
    """Per-layer 120 x 120 cosine RDMs ("fit" convention, float64), entities and 0–100 E/A ratings."""
    f = _first(4, model, "set120_rdms.npz")
    if f is not None:
        z = _load(f)
        return {"rdms": _rdm.expand(np.asarray(z["rdm_condensed"], np.float64)),
                "entities": [str(e) for e in z["entities"]],
                "E": np.asarray(z["E"], float), "A": np.asarray(z["A"], float)}
    raw = raw_set120(model)
    if raw is None:
        raise FileNotFoundError(f"{model}: no set120_rdms.npz in data/exp_4 and no raw activations")
    acts = np.nan_to_num(np.asarray(raw["acts"], np.float64))
    return {"rdms": _rdm.cosine_rdms(acts, "fit"), "entities": raw["entities"], "E": raw["E"], "A": raw["A"]}


def set120_acts(model, layer):
    """Last-token activations (120, hidden) at one cache layer (float16 as recorded)."""
    f = _first(4, model, "set120_peak_acts.npz")
    if f is not None:
        z = _load(f)
        if int(z["layer"]) == int(layer):
            return {"acts": np.asarray(z["acts"]), "entities": [str(e) for e in z["entities"]]}
    raw = raw_set120(model)
    if raw is None:
        raise FileNotFoundError(f"{model}: layer {layer} activations are not in set120_peak_acts.npz "
                                f"and no raw activations exist (run exp4 1_extract_set120.py)")
    return {"acts": raw["acts"][:, int(layer), :], "entities": raw["entities"]}


# ── Experiment 4: mind / control readouts under ablation ────────────────────
def readout_dir(model):
    return ensure_unzipped(4) / model / "mind_tasks"


def readout(model, name):
    """clean | {source}_a{alpha}: the npz written by 3_elicit_ablated.py."""
    return _load(readout_dir(model) / f"{name}.npz")


def list_readouts(model):
    d = readout_dir(model)
    return sorted(p.stem for p in d.glob("*.npz")) if d.exists() else []
