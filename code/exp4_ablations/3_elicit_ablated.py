#!/usr/bin/env python3
"""Experiment 4: mind, moral and control readouts, clean and under ablation of the mind subspace.

For one model: the three mind/moral judgments (mind_tasks_stimuli.py) and the four control
judgments (control_tasks_stimuli.py) are read out by the exclusive-logit expectation over 0–100
(utils.scoring) once with the model intact ("clean") and once for every (RSA model, α) with the
subspace removed from the residual stream at the fit layer, at every token position:
h' = h − α Q Qᵀ h (utils.ablation.SubspaceAblation).

Alphas: 1, 4, 10, 20, plus "pick" = the model's legacy strength from legacy_alpha_picks.json
(a per-model α chosen in an earlier pass of the ablation analysis; kept so that the extra
strengths reported in the paper are reproducible; present for 18 models).

Usage:   python 3_elicit_ablated.py --model M [--sources original,noself,set120] [--alphas 1,4,10,20,pick] [--dry]
         (GPU; one model load; ~1 h for a 7B model)
Output:  data/exp_4/<model>/mind_tasks/clean.npz and <source>_a<alpha>.npz  (resumable: existing files are kept)
         keys: mind_tasks, mind_labels, mind_expected (3, 10), mind_expected_ref, mind_off, mind_entropy,
               mind_logprobs (3, 10, 101); ctl_* (4, 10, ...); scoring, condition, created, alpha, source
               [, alpha_ablate, layer]
SLURM:   slurm/3_elicit_ablated.sh
"""
import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from utils import paths, scoring  # noqa: E402
from utils.models import config, set_model, add_model_argument, get_device  # noqa: E402
from exp4_ablations import mind_tasks_stimuli as mt, control_tasks_stimuli as ct  # noqa: E402

SOURCES = ["original", "noself", "set120"]
PICKS = HERE / "legacy_alpha_picks.json"


def source_file(m, src):
    return paths.directions_dir(mkdir=False) / f"{m}_{src}_dir.npz"


def resolve_alphas(m, tokens):
    out = []
    for t in tokens:
        if t == "pick":
            if PICKS.exists():
                pk = json.load(open(PICKS)).get(m)
                if pk:
                    out.append(float(pk["alpha"]))
        else:
            out.append(float(t))
    seen = []
    for a in out:
        if a > 0 and not any(abs(a - b) < 1e-9 for b in seen):
            seen.append(a)
    return sorted(seen)


def elicit_tasks(mod, model, tok, device, fam):
    """Every task of a stimuli module -> expected rating, off-scale mass, entropy and log-probs per item."""
    tasks = mod.TASK_KEYS; n = max(len(mod.TASKS[t]["items"]) for t in tasks)
    v = np.arange(101, dtype=float)
    E = np.full((len(tasks), n), np.nan); O = E.copy(); H = E.copy(); R = E.copy()
    LP = np.full((len(tasks), n, 101), np.nan)
    labels = [["" for _ in range(n)] for _ in tasks]
    for ti, tk in enumerate(tasks):
        for ii, (key, label, ref) in enumerate(mod.TASKS[tk]["items"]):
            prompt = scoring.adjust_logit_prompt(scoring.build_prompt(mod.user_msg(tk, label), fam), fam)
            lpx, _lpr, _mm = scoring.score_cell(model, tok, prompt, device)
            p = np.exp(lpx - lpx.max()); p /= p.sum()
            E[ti, ii] = float((p * v).sum()); R[ti, ii] = ref; labels[ti][ii] = label
            O[ti, ii] = max(0.0, 1.0 - min(float(np.exp(lpx).sum()), 1.0))
            H[ti, ii] = float(-(p[p > 0] * np.log(p[p > 0])).sum()); LP[ti, ii] = lpx
    return dict(tasks=np.array(tasks), labels=np.array(labels), expected=E, expected_ref=R,
                off_scale=O, entropy=H, logprobs=LP)


def valid_npz(path):
    try:
        with np.load(path, allow_pickle=True) as z:
            return "mind_expected" in z.files and "ctl_expected" in z.files
    except Exception:
        return False


def save(path, mind, ctl, **meta):
    """Atomic write (temp name, then rename) so an interrupted job never leaves a truncated file."""
    path = Path(path); tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(
        tmp,
        mind_tasks=mind["tasks"], mind_labels=mind["labels"], mind_expected=mind["expected"],
        mind_expected_ref=mind["expected_ref"], mind_off=mind["off_scale"],
        mind_entropy=mind["entropy"], mind_logprobs=mind["logprobs"],
        ctl_tasks=ctl["tasks"], ctl_labels=ctl["labels"], ctl_expected=ctl["expected"],
        ctl_expected_ref=ctl["expected_ref"], ctl_off=ctl["off_scale"],
        ctl_entropy=ctl["entropy"], ctl_logprobs=ctl["logprobs"],
        scoring=np.array("exclusive_v2"), condition=np.array("verbatim|period|M|raw|zero"),
        created=np.array(datetime.now().isoformat(timespec="seconds")),
        **{k: np.array(v) for k, v in meta.items()})
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_argument(ap)
    ap.add_argument("--sources", default=",".join(SOURCES))
    ap.add_argument("--alphas", default="1,4,10,20,pick")
    ap.add_argument("--dry", action="store_true", help="print one mind and one control prompt and exit")
    args = ap.parse_args(); set_model(args.model); m = args.model
    fam = config.MODEL_FAMILY
    if args.dry:
        print(scoring.adjust_logit_prompt(scoring.build_prompt(mt.user_msg("feelings", "a guppy"), fam), fam))
        print("--- control ---")
        print(scoring.adjust_logit_prompt(scoring.build_prompt(ct.user_msg("large", "a coffee mug"), fam), fam))
        return
    out_dir = paths.data_dir(4, m, mkdir=True) / "mind_tasks"
    srcs = [s for s in args.sources.split(",") if source_file(m, s).exists()]
    missing = [s for s in args.sources.split(",") if s not in srcs]
    if missing:
        print(f"[warn] {m}: no direction file for {missing} (run 2_fit_directions.py)")
    plan = {s: resolve_alphas(m, args.alphas.split(",")) for s in srcs}
    dirs = {}
    for s in srcs:
        d = np.load(source_file(m, s), allow_pickle=True)
        L = [int(x) for x in d["layers"] if int(x) > 0][0]
        dirs[s] = (L, d[f"Q_L{L}"].astype(np.float32))
        print(f"   {s:9s} L={L:3d}  alphas={plan[s]}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch._dynamo
    torch._dynamo.config.suppress_errors = True
    torch._dynamo.config.cache_size_limit = 512
    from utils.loading import load_lm, assert_template_matches
    from utils.ablation import SubspaceAblation
    print(f"Loading {config.MODEL_LABEL}...", flush=True)
    tok, model = load_lm(config); assert_template_matches(tok, fam)
    device = get_device(); t0 = datetime.now()

    def elicit_both():
        return elicit_tasks(mt, model, tok, device, fam), elicit_tasks(ct, model, tok, device, fam)

    fclean = out_dir / "clean.npz"
    if fclean.exists() and not valid_npz(fclean):
        fclean.unlink()
    if not fclean.exists():
        mind, ctl = elicit_both()
        save(fclean, mind, ctl, alpha=0.0, source="none")
        print(f"  clean done [{datetime.now() - t0}]", flush=True)

    for s in srcs:
        L, Q = dirs[s]
        for a in plan[s]:
            path = out_dir / f"{s}_a{a:g}.npz"
            if path.exists() and valid_npz(path):
                continue
            hk = SubspaceAblation(model, {L: Q}, float(a))
            try:
                mind, ctl = elicit_both()
            finally:
                hk.remove()
            save(path, mind, ctl, alpha=a, source=s, alpha_ablate=float(a), layer=L)
        print(f"  {s}: ablations done [{datetime.now() - t0}]", flush=True)
    print(f"DONE {datetime.now():%H:%M} {m} [{datetime.now() - t0}]")


if __name__ == "__main__":
    main()
