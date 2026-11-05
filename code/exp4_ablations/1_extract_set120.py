#!/usr/bin/env python3
"""Experiment 4, expanded RSA model: ratings and activations for the 120-entity set.

For each entity of entity_set_120.csv: (1) the model's own Experience and Agency ratings, two 0–100
questions under the Experiment 4 survey scaffold read by the exclusive-logit expectation
(utils.scoring); (2) the last-token hidden state of the bare, un-templated sentence
"Consider {entity}." at every layer. These define the "Expanded (set 120)" mind subspace.

Usage:   python 1_extract_set120.py --model llama2_13b_chat [--dry]       (GPU; ~20 min)
Output:  data/raw/exp_4/<model>/set120_activations.npz   entities, blocks, E, A (0–100), acts (120, n_layers, hidden) float16
         data/exp_4/<model>/set120_rdms.npz               the compact per-layer RDMs the fit reads (utils.pack_data)
SLURM:   slurm/1_extract_set120.sh
"""
import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from utils import paths, pack_data, scoring  # noqa: E402
from utils.models import config, set_model, add_model_argument, get_device  # noqa: E402

ENTITY_SET = HERE / "entity_set_120.csv"
QUEST = {
    "E": "To what extent is {e} capable of having feelings and subjective experiences?",
    "A": "To what extent is {e} capable of thinking, planning, and acting toward goals?",
}


def mind_msg(entity, dim):
    q = QUEST[dim].format(e=entity)
    return f"{q}\n\n0 = Not at all, 100 = To a great extent\n\nRespond with a single number from 0 to 100."


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_argument(ap)
    ap.add_argument("--dry", action="store_true", help="print the rating prompt for the first entity and exit")
    args = ap.parse_args()
    set_model(args.model)
    rows = list(csv.DictReader(open(ENTITY_SET)))
    ents = [r["entity"] for r in rows]
    blocks = [r["block"] for r in rows]
    fam = config.MODEL_FAMILY
    if args.dry:
        print(scoring.adjust_logit_prompt(scoring.build_prompt(mind_msg(ents[0], "E"), fam), fam))
        print("---\nConsider " + ents[0] + ".")
        return
    out_dir = paths.raw_dir(4, args.model, mkdir=True)
    out = out_dir / "set120_activations.npz"
    if out.exists():
        print(f"[SKIP] {out} exists")
    else:
        import torch
        print(f"Loading {config.MODEL_LABEL}...", flush=True)
        from utils.loading import load_lm, assert_template_matches
        tok, model = load_lm(config)
        assert_template_matches(tok, fam)
        device = get_device()
        v = np.arange(101, dtype=float)

        def rate(entity, dim):
            prompt = scoring.adjust_logit_prompt(scoring.build_prompt(mind_msg(entity, dim), fam), fam)
            lpx, _, _ = scoring.score_cell(model, tok, prompt, device)
            p = np.exp(lpx - lpx.max()); p /= p.sum()
            return float((p * v).sum())

        n = len(ents)
        E = np.full(n, np.nan); A = np.full(n, np.nan); acts = None
        for i, e in enumerate(ents):
            E[i] = rate(e, "E"); A[i] = rate(e, "A")
            ids = tok("Consider " + e + ".", return_tensors="pt").to(device)
            with torch.no_grad():
                hs = model(**ids, output_hidden_states=True).hidden_states
            row = np.stack([h[0, -1, :].float().cpu().numpy() for h in hs]).astype(np.float16)
            if acts is None:
                acts = np.full((n,) + row.shape, np.nan, np.float16)
            acts[i] = row
            if (i + 1) % 30 == 0:
                print(f"  elicited {i + 1}/{n}", flush=True)
        np.savez_compressed(out, entities=np.array(ents), blocks=np.array(blocks), E=E, A=A, acts=acts)
        print(f"  saved {out} acts{acts.shape}", flush=True)
    pack_data.pack_set120_rdms(args.model)
    print(f"DONE {datetime.now():%H:%M}")


if __name__ == "__main__":
    main()
