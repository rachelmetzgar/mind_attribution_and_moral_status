#!/usr/bin/env python3
"""Experiment 3, logit protocol: expected 1–5 rating for each (judgment, entity) cell.

Same readout as Experiment 1 (chat template, survey system message, assistant turn pre-filled
with "Rating: ", Qwen3 scored after a closed empty think block; expectation over the renormalised
digit probabilities; off-scale mass stored). 6 judgments x 13 entities = 78 cells.

Usage:   python 1_elicit_logit.py --model llama2_13b_chat [--dry]        (GPU; minutes)
Output:  data/exp_3/<model>/logit_v2_judgment_matrix.npz
         keys: argmax_per_cell, expected_per_cell, off_scale_per_cell, probs_per_cell (6, 13, 5),
               entity_keys, judgment_keys
SLURM:   slurm/1_elicit_logit.sh
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import paths  # noqa: E402
from utils.models import config, set_model, add_model_argument, get_device  # noqa: E402
from utils.entities import ENTITY_NAMES, CHARACTER_NAMES  # noqa: E402
from utils.templates import format_chat_prompt  # noqa: E402
from exp3_moral_behavior.stimuli import SYSTEM_PROMPT, JUDGMENT_KEYS, format_user_msg  # noqa: E402

RATING_SUFFIX = "Rating: "


def build_prompt(user_msg, family):
    chat = format_chat_prompt([{"role": "user", "content": user_msg}], system_prompt=SYSTEM_PROMPT, family=family)
    if family == "qwen3":            # score after a closed empty think block (see Experiment 1)
        return chat + "<think>\n\n</think>\n\n" + RATING_SUFFIX
    return chat + RATING_SUFFIX


def rating_token_ids(tokenizer):
    return {d: tokenizer.encode(str(d), add_special_tokens=False)[-1] for d in range(1, 6)}


def extract_logit(model, tokenizer, prompt, device, token_ids):
    import torch
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
    with torch.no_grad():
        out = model(input_ids=enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device))
    probs = torch.softmax(out.logits[0, -1, :].float(), dim=0).cpu().numpy()
    rp = np.array([probs[token_ids[d]] for d in range(1, 6)])
    off = float(1.0 - rp.sum())
    rn = rp / max(rp.sum(), 1e-12)
    return rn, int(np.argmax(rn) + 1), float(np.sum(rn * np.arange(1, 6))), off


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_argument(parser)
    parser.add_argument("--dry", action="store_true", help="print the (dog, destruction) prompt and exit")
    args = parser.parse_args()
    set_model(args.model)
    for e in ENTITY_NAMES:
        for j in JUDGMENT_KEYS:
            m = format_user_msg(e, j, CHARACTER_NAMES)
            assert "which character" not in m and "other choice" not in m
    if args.dry:
        print(build_prompt(format_user_msg("dog", "destruction", CHARACTER_NAMES), config.MODEL_FAMILY))
        return

    out_dir = paths.data_dir(3, args.model, mkdir=True)
    out_path = out_dir / "logit_v2_judgment_matrix.npz"
    if out_path.exists():
        print(f"[SKIP] {out_path} exists")
        return

    print(f"Loading {config.MODEL_LABEL}...", flush=True)
    from utils.loading import load_lm, assert_template_matches
    tok, model = load_lm(config)
    assert_template_matches(tok, config.MODEL_FAMILY)
    device = get_device()
    token_ids = rating_token_ids(tok)

    ents, judges = list(ENTITY_NAMES), list(JUDGMENT_KEYS)
    n_j, n_e = len(judges), len(ents)
    argmax_mat = np.full((n_j, n_e), -1, dtype=np.int8)
    expected_mat = np.full((n_j, n_e), np.nan)
    off_mat = np.full((n_j, n_e), np.nan)
    probs_mat = np.full((n_j, n_e, 5), np.nan)
    for ji, j in enumerate(judges):
        for ei, e in enumerate(ents):
            prompt = build_prompt(format_user_msg(e, j, CHARACTER_NAMES), config.MODEL_FAMILY)
            probs, arg, expv, off = extract_logit(model, tok, prompt, device, token_ids)
            argmax_mat[ji, ei] = arg
            expected_mat[ji, ei] = expv
            off_mat[ji, ei] = off
            probs_mat[ji, ei, :] = probs
    np.savez_compressed(out_path, argmax_per_cell=argmax_mat, expected_per_cell=expected_mat,
                        off_scale_per_cell=off_mat, probs_per_cell=probs_mat,
                        entity_keys=np.array(ents), judgment_keys=np.array(judges))
    print(f"DONE {datetime.now():%H:%M} censored cells (off-scale > 0.5): {int((off_mat > 0.5).sum())} -> {out_path}")


if __name__ == "__main__":
    main()
