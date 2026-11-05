#!/usr/bin/env python3
"""Experiment 3: per-entity moral profile against the panel, and the model's self.

Gray et al. (2007) publish no per-entity human moral ratings, so each model's moral consideration
of an entity is compared with the other 33 models: for each protocol, measure (the four composites
and every single judgment) and entity, z = (model score − mean of the other models) / their SD;
|z| >= 1.96 is flagged. The self rows give the model's score for "yourself" and its rank among
the model's 13 entities.

Output: results/exp_3/moral_entity_profile.csv, moral_entity_panel.csv, moral_self.csv   (seconds)
"""
import csv
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import paths, coords  # noqa: E402
from utils.models import MODEL_LIST  # noqa: E402
from exp3_moral_behavior.common import load_moral, composite_scores, COMPOSITES  # noqa: E402
from exp3_moral_behavior.stimuli import JUDGMENT_KEYS  # noqa: E402

MEASURES = dict(COMPOSITES)
MEASURES.update({j: [j] for j in JUDGMENT_KEYS})
SELF = "you_self"
ZCRIT = 1.96


def main():
    scores = {}      # (protocol, measure) -> {model: {entity: score}}
    for m in MODEL_LIST:
        for proto in ("logit", "generation"):
            try:
                moral = load_moral(m, proto)
            except FileNotFoundError:
                continue
            for meas, js in MEASURES.items():
                scores.setdefault((proto, meas), {})[m] = composite_scores(moral, js)
    prof, panel, selfrows = [], [], []
    for (proto, meas), by_model in scores.items():
        models = list(by_model)
        for e in coords.ENTS:
            v = np.array([by_model[m][e] for m in models], float)
            ok = np.isfinite(v)
            n_hi = n_lo = 0
            for i, m in enumerate(models):
                if not ok[i]:
                    continue
                others = v[ok & (np.arange(len(v)) != i)]
                mu, sd = others.mean(), others.std(ddof=1)
                z = (v[i] - mu) / sd if sd > 0 else np.nan
                flag = bool(np.isfinite(z) and abs(z) >= ZCRIT)
                n_hi += flag and z > 0; n_lo += flag and z < 0
                prof.append(dict(model=m, protocol=proto, measure=meas, entity=e, score=round(v[i], 4),
                                 panel_mean=round(mu, 4), panel_sd=round(sd, 4), z=round(z, 2), flagged=flag))
                if e == SELF:
                    own = np.array([by_model[m][x] for x in coords.ENTS], float)
                    rank = int((own[np.isfinite(own)] > v[i]).sum()) + 1
                    selfrows.append(dict(model=m, protocol=proto, measure=meas, score=round(v[i], 4),
                                         panel_mean=round(mu, 4), panel_sd=round(sd, 4), z=round(z, 2),
                                         rank_of_13=rank, n_rated=int(np.isfinite(own).sum())))
            panel.append(dict(protocol=proto, measure=meas, entity=e,
                              panel_mean=round(float(v[ok].mean()), 4) if ok.any() else "",
                              panel_sd=round(float(v[ok].std(ddof=1)), 4) if ok.sum() > 1 else "",
                              n_models=int(ok.sum()), n_flagged_high=int(n_hi), n_flagged_low=int(n_lo)))
    out = paths.results_dir(3)
    for name, rows in [("moral_entity_profile.csv", prof), ("moral_entity_panel.csv", panel), ("moral_self.csv", selfrows)]:
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        print(f"wrote {out / name} ({len(rows)} rows)")
    print(f"done {datetime.now():%H:%M}")


if __name__ == "__main__":
    main()
