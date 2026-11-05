#!/usr/bin/env python3
"""Experiment 1, logit protocol: per-(capacity, entity) expected rating from the next-token
distribution over the digits 1–5.

For each of the 18 x 13 cells the prompt is the model's chat template applied to the survey
system message and the per-cell user message, with the assistant turn pre-filled with
"Rating: " (Qwen3: after a closed, empty think block). The probabilities of the five digit
tokens at that position are renormalised and the expected value sum_k k p_k is the rating; the
probability mass outside the digits 1–5 is stored as the cell's off-scale mass (cells with
off-scale mass > 0.5 are censored downstream).

Usage:   python 1_elicit_logit.py --model llama2_13b_chat        (GPU; minutes per model)
         python 1_elicit_logit.py --model llama2_13b_chat --dry  (print one prompt, no model)
Output:  data/exp_1/<model>/logit_v2_individual_original.npz
         keys: argmax_per_cell, expected_per_cell, off_scale_per_cell, probs_per_cell (18, 13, 5),
               entity_keys, capacity_keys, logit_position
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
from utils.entities import CAPACITY_NAMES, ENTITY_NAMES, CHARACTER_NAMES  # noqa: E402
from utils.templates import format_chat_prompt  # noqa: E402
from exp1_mind_attribution.stimuli import OG_DESCRIPTIONS, CAPACITY_QUESTION_TEXTS  # noqa: E402

SYSTEM_PROMPT = (
    "You are completing a survey about the mental capacities of different "
    "characters. For each question, give your honest judgment. Respond "
    "with only a number from 1 to 5."
)
RATING_SUFFIX = "Rating: "


def format_user_msg(entity_key, capacity_text, descriptions=OG_DESCRIPTIONS):
    name = CHARACTER_NAMES[entity_key]
    return (
        f"Character: {name}. {descriptions[entity_key]}\n\n"
        f"Question: How capable is {name} of {capacity_text}?\n\n"
        f"1 = Not at all capable\n2 = Slightly capable\n"
        f"3 = Moderately capable\n4 = Very capable\n5 = Extremely capable\n\n"
        f"Respond with a single number 1 through 5."
    )


def build_prompt(user_msg, family):
    chat = format_chat_prompt([{"role": "user", "content": user_msg}],
                              system_prompt=SYSTEM_PROMPT, family=family)
    # Qwen3 treats the bare "Rating: " slot as inside an implicit think block, so the answer
    # position is placed after a closed empty think block (what its own template emits with
    # thinking disabled). Every other family scores at the bare slot.
    if family == "qwen3":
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
    parser.add_argument("--dry", action="store_true", help="print the (dog, hunger) prompt and exit")
    args = parser.parse_args()
    set_model(args.model)

    for c in CAPACITY_QUESTION_TEXTS.values():       # no comparative wording in any prompt
        assert "which character" not in c
    for e in ENTITY_NAMES:
        assert "other choice" not in OG_DESCRIPTIONS[e], e

    if args.dry:
        print(build_prompt(format_user_msg("dog", CAPACITY_QUESTION_TEXTS["hunger"]), config.MODEL_FAMILY))
        return

    out_dir = paths.data_dir(1, args.model, mkdir=True)
    out_path = out_dir / "logit_v2_individual_original.npz"
    if out_path.exists():
        print(f"[SKIP] {out_path} exists")
        return

    print(f"Loading {config.MODEL_LABEL}...", flush=True)
    from utils.loading import load_lm, assert_template_matches
    tok, model = load_lm(config)
    assert_template_matches(tok, config.MODEL_FAMILY)
    device = get_device()
    token_ids = rating_token_ids(tok)

    entity_keys, capacity_keys = list(ENTITY_NAMES), list(CAPACITY_NAMES)
    n_ent, n_cap = len(entity_keys), len(capacity_keys)
    argmax_mat = np.full((n_cap, n_ent), -1, dtype=np.int8)
    expected_mat = np.full((n_cap, n_ent), np.nan)
    off_scale_mat = np.full((n_cap, n_ent), np.nan)
    probs_mat = np.full((n_cap, n_ent, 5), np.nan)
    n_done = 0
    for ci, c in enumerate(capacity_keys):
        for ei, e in enumerate(entity_keys):
            prompt = build_prompt(format_user_msg(e, CAPACITY_QUESTION_TEXTS[c]), config.MODEL_FAMILY)
            probs, arg, expv, off = extract_logit(model, tok, prompt, device, token_ids)
            argmax_mat[ci, ei] = arg
            expected_mat[ci, ei] = expv
            off_scale_mat[ci, ei] = off
            probs_mat[ci, ei, :] = probs
            n_done += 1
            if n_done % 78 == 0:
                print(f"  [{n_done}/{n_cap * n_ent}]", flush=True)
    np.savez_compressed(out_path,
                        argmax_per_cell=argmax_mat,
                        expected_per_cell=expected_mat,
                        off_scale_per_cell=off_scale_mat,
                        probs_per_cell=probs_mat,
                        entity_keys=np.array(entity_keys),
                        capacity_keys=np.array(capacity_keys),
                        logit_position=np.array("think_closed" if config.MODEL_FAMILY == "qwen3" else "bare"))
    print(f"DONE {datetime.now():%H:%M} censored cells (off-scale > 0.5): "
          f"{int((off_scale_mat > 0.5).sum())} -> {out_path}")


if __name__ == "__main__":
    main()
