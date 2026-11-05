"""Statistics shared by the four experiments.

Conventions
  - N_PERM = N_BOOT = 10,000 everywhere, with explicit seeds; p-values are permutation style,
    (count + 1) / (n + 1).
  - One-tailed wherever a direction is predicted (alignment r > 0, RSA rho > 0, mind -> moral r > 0,
    typology gaps: patient side r_E > r_A, agent side r_A > r_E); every function takes an explicit
    `tail` argument. No correction for multiple comparisons: raw p < .05 is reported throughout.
  - layerwise_rsa keeps one entity permutation per iteration shared across layers, so the
    per-layer and cluster-mass statistics of a cell are reproducible from its seed alone.
"""
from typing import Callable, List, Sequence

import numpy as np
from scipy.stats import rankdata

N_PERM = 10_000
CLUSTER_THRESHOLD = 0.05


# ── basic helpers ───────────────────────────────────────────────────────────
def _finite_mask(*arrays):
    m = np.ones(len(arrays[0]), bool)
    for a in arrays:
        m &= np.isfinite(a)
    return m


def pearson(x, y):
    m = _finite_mask(x, y)
    if m.sum() < 4 or np.std(x[m]) < 1e-12 or np.std(y[m]) < 1e-12:
        return np.nan
    return float(np.corrcoef(x[m], y[m])[0, 1])


def spearman(x, y):
    m = _finite_mask(x, y)
    if m.sum() < 4:
        return np.nan
    return pearson(rankdata(x[m]).astype(float), rankdata(y[m]).astype(float))


def _tail_p(null, obs, tail):
    null = null[np.isfinite(null)]
    if not len(null) or not np.isfinite(obs):
        return np.nan
    if tail == "greater":
        c = np.sum(null >= obs)
    elif tail == "less":
        c = np.sum(null <= obs)
    elif tail == "two-sided":
        c = np.sum(np.abs(null) >= abs(obs))
    else:
        raise ValueError(tail)
    return float((c + 1) / (len(null) + 1))


# ── correlation permutation test ────────────────────────────────────────────
def perm_corr(x, y, tail="greater", method="pearson", n_perm=N_PERM, seed=0):
    """Correlation of x, y with an entity-label permutation test on y.
    tail='greater' -> H1 r > 0. Returns dict(r, p, n)."""
    f = pearson if method == "pearson" else spearman
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    obs = f(x, y)
    rng = np.random.default_rng(seed)
    null = np.array([f(x, y[rng.permutation(len(y))]) for _ in range(n_perm)])
    return {"r": obs, "p": _tail_p(null, obs, tail), "n": int(_finite_mask(x, y).sum())}


# ── layerwise RSA + cluster mass ────────────────────────────────────────────
def layerwise_rsa(model_rdms, ref_rdm, seed, tail="greater", n_perm=N_PERM,
                  cluster_threshold=CLUSTER_THRESHOLD):
    """Spearman rho per layer (rankdata + Pearson on the k=1 upper triangle) against n_perm
    entity-label permutations of the reference RDM, plus a cluster-mass test.

    One rng, one entity permutation per iteration shared across layers. tail='greater': per-layer
    p = P(null_rho >= rho); clusters = runs of significant layers with positive rho, mass = sum(rho);
    the cluster null is built with the same one-tailed per-layer rule."""
    n_ent = ref_rdm.shape[0]
    n_layers = model_rdms.shape[0]
    iu = np.triu_indices(n_ent, k=1)
    rng = np.random.default_rng(seed)

    h_up = ref_rdm[iu]
    h_r = rankdata(h_up)
    h_c = h_r - h_r.mean()
    h_n = np.linalg.norm(h_c)
    rhos = np.full(n_layers, np.nan)
    m_cache = []
    for L in range(n_layers):
        m_up = model_rdms[L][iu]
        if not np.all(np.isfinite(m_up)) or np.std(m_up) < 1e-12:
            m_cache.append(None)
            continue
        m_r = rankdata(m_up)
        m_c = m_r - m_r.mean()
        m_n = np.linalg.norm(m_c)
        rhos[L] = np.dot(m_c, h_c) / (m_n * h_n)
        m_cache.append((m_c, m_n))

    null = np.full((n_perm, n_layers), np.nan)
    for k in range(n_perm):
        idx = rng.permutation(n_ent)
        hp = ref_rdm[np.ix_(idx, idx)][iu]
        hp_r = rankdata(hp)
        hp_c = hp_r - hp_r.mean()
        hp_n = np.linalg.norm(hp_c)
        for L in range(n_layers):
            if m_cache[L] is None:
                continue
            m_c, m_n = m_cache[L]
            null[k, L] = np.dot(m_c, hp_c) / (m_n * hp_n)

    p_perm = np.full(n_layers, np.nan)
    for L in range(n_layers):
        if np.isfinite(rhos[L]):
            p_perm[L] = _tail_p(null[:, L], rhos[L], tail)

    signed = tail == "greater"

    def find_clusters(p, r):
        out, i = [], 0
        while i < n_layers:
            ok = (np.isfinite(p[i]) and p[i] < cluster_threshold and (r[i] > 0 if signed else True))
            if ok:
                j = i
                while (j < n_layers and np.isfinite(p[j]) and p[j] < cluster_threshold
                       and (r[j] > 0 if signed else True)):
                    j += 1
                mass = float(np.sum(r[i:j] if signed else np.abs(r[i:j])))
                out.append((i, j, mass))
                i = j
            else:
                i += 1
        return out

    obs_clusters = find_clusters(p_perm, rhos)
    obs_max = max((c[2] for c in obs_clusters), default=0.0)

    stat_null = null if signed else np.abs(null)      # per-layer null p for each permutation
    p_null = np.full_like(stat_null, np.nan)
    for L in range(n_layers):
        col = stat_null[:, L]
        valid = np.isfinite(col)
        if not valid.any():
            continue
        v = col[valid]
        asc = rankdata(v, method="max")
        p_null[valid, L] = (len(v) - asc + 1) / len(v)

    null_max = np.zeros(n_perm)
    for k in range(n_perm):
        clus = find_clusters(p_null[k], null[k])
        null_max[k] = max((c[2] for c in clus), default=0.0)
    p_cluster = (float((np.sum(null_max >= obs_max) + 1) / (n_perm + 1)) if obs_max > 0 else 1.0)

    peak = int(np.nanargmax(rhos if signed else np.abs(rhos)))
    return {"rhos": rhos.tolist(), "p_perm": p_perm.tolist(),
            "obs_clusters": [{"start": a, "end": b, "mass": m} for a, b, m in obs_clusters],
            "obs_max_mass": obs_max, "p_cluster": p_cluster,
            "peak_layer": peak, "peak_rho": float(rhos[peak]),
            "n_layers": n_layers, "tail": tail}


# ── dependent-correlation gap ───────────────────────────────────────────────
def gap_test(x1, x2, y, tail="greater", n_boot=N_PERM, seed=0, method="pearson"):
    """r(x1,y) vs r(x2,y): entity bootstrap of the gap (p = proportion of resampled gaps on the
    null side of 0). tail='greater' -> H1 r(x1,y) > r(x2,y)."""
    f = pearson if method == "pearson" else spearman
    x1 = np.asarray(x1, float)
    x2 = np.asarray(x2, float)
    y = np.asarray(y, float)
    r1, r2 = f(x1, y), f(x2, y)
    r12 = f(x1, x2)
    obs = r1 - r2
    rng = np.random.default_rng(seed)
    n = len(y)
    boots = np.empty(n_boot)
    for k in range(n_boot):
        idx = rng.integers(0, n, n)
        boots[k] = f(x1[idx], y[idx]) - f(x2[idx], y[idx])
    if tail == "greater":
        p_boot = float((np.sum(boots <= 0) + 1) / (n_boot + 1))
    elif tail == "less":
        p_boot = float((np.sum(boots >= 0) + 1) / (n_boot + 1))
    else:
        p_boot = float(2 * min((np.sum(boots <= 0) + 1), (np.sum(boots >= 0) + 1)) / (n_boot + 1))
    return {"r1": r1, "r2": r2, "r12": r12, "gap": obs, "p_boot": p_boot}


# ── leave-one-entity-out influence ──────────────────────────────────────────
def loo_influence(stat_fn: Callable[[List[str]], float], entities: Sequence[str], z_flag=1.96):
    """influence_i = stat(all) − stat(all minus i); z within the set; |z| > z_flag is flagged.
    stat_fn takes an entity-key list and returns a scalar."""
    full = stat_fn(list(entities))
    rows = []
    for e in entities:
        rest = [x for x in entities if x != e]
        rows.append({"entity": e, "stat_without": stat_fn(rest)})
    infl = np.array([full - r["stat_without"] for r in rows])
    mu, sd = np.nanmean(infl), np.nanstd(infl)
    for r, v in zip(rows, infl):
        r["influence"] = float(v)
        r["z"] = float((v - mu) / sd) if sd > 0 else np.nan
        r["flagged"] = bool(sd > 0 and abs(r["z"]) > z_flag)
    return {"stat_full": full, "rows": rows}
