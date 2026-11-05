"""Representational dissimilarity matrices.

Two cosine-distance conventions are used in the paper and both are preserved, because they
differ in how the row norm is guarded and that changes the distance ranks in a few layers:
  mode "rsa" : Vn = V / max(||V||, 1e-10)      Experiment 2 (RSA against the human and model maps)
  mode "fit" : Vn = V / (||V|| + 1e-12)        Experiment 4 (RSA used to pick the fit layer of the
                                                no-self and expanded-set subspaces)
All distances are computed in float64 from the stored activations.
"""
import numpy as np
from scipy.spatial.distance import squareform


def cosine_rdms(acts, mode="rsa"):
    """acts: (n_entities, n_layers, hidden) -> (n_layers, n_entities, n_entities) cosine distances."""
    acts = np.asarray(acts)
    n_ent, n_layers, _ = acts.shape
    rdm = np.zeros((n_layers, n_ent, n_ent))
    for L in range(n_layers):
        V = acts[:, L, :].astype(np.float64)
        norm = np.linalg.norm(V, axis=1, keepdims=True)
        if mode == "rsa":
            Vn = V / np.maximum(norm, 1e-10)
        elif mode == "fit":
            Vn = V / (norm + 1e-12)
        else:
            raise ValueError(mode)
        rdm[L] = 1.0 - Vn @ Vn.T
    return rdm


def ref_rdms(xy_dict, keys):
    """Reference RDMs from (E, A) coordinates: Euclidean distance in the plane (combined) and the
    absolute difference along one axis (experience, agency)."""
    E = np.array([xy_dict[k].E for k in keys])
    A = np.array([xy_dict[k].A for k in keys])
    pts = np.stack([E, A], 1)
    return {"combined": np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1)),
            "experience": np.abs(E[:, None] - E[None]),
            "agency": np.abs(A[:, None] - A[None])}


def condense(rdms):
    """(n_layers, n, n) -> (n_layers, n(n−1)/2) upper triangles (scipy squareform order)."""
    return np.stack([squareform(r, checks=False) for r in rdms])


def expand(condensed):
    """Inverse of condense."""
    return np.stack([squareform(c) for c in condensed])
