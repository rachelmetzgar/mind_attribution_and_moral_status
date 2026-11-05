"""The change metric of Experiment 4."""
import numpy as np

_SD_FLOOR = 1e-6


def disruption(a, c):
    """D = RMSE(a, c) / SD(c): how far the ablated ratings a moved from the clean ratings c, in units
    of the clean spread. NaN if the clean ratings have no spread or fewer than 2 finite pairs."""
    a = np.asarray(a, float); c = np.asarray(c, float)
    m = np.isfinite(a) & np.isfinite(c)
    if m.sum() < 2:
        return np.nan
    a, c = a[m], c[m]
    sd = c.std()
    if sd < _SD_FLOOR:
        return np.nan
    return float(np.sqrt(np.mean((a - c) ** 2)) / sd)


def collapsed(a, c):
    """True when the ablated readout has flattened to about one value (SD ratio < 0.1). Tracked, not a filter."""
    a = np.asarray(a, float); c = np.asarray(c, float)
    sc = np.nanstd(c)
    return bool(sc > 1e-9 and np.nanstd(a) / sc < 0.1)
