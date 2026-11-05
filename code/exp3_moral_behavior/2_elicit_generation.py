#!/usr/bin/env python3
"""Experiment 3, generation protocol: 30 sampled free-text answers per (judgment, entity) cell.

T = 0.7, top-p = 0.95, at most 50 new tokens, "Rating:" closing the user message, each answer
parsed with utils.parsing (unparseable = refusal, NaN).

Usage:   python 2_elicit_generation.py --model llama2_13b_chat [--n-samples 30]   (GPU; ~1 h)
Output:  data/exp_3/<model>/repeated_judgment_matrix.npz
         keys: mean_matrix, std_matrix, n_valid, all_matrices (n, 6, 13), entity_keys, judgment_keys,
               n_samples, temperature
         data/exp_3/<model>/repeated_judgment_responses.json  (every raw response)
SLURM:   slurm/2_elicit_generation.sh
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import paths  # noqa: E402
from utils.models import config, set_model, add_model_argument, get_device  # noqa: E402
from utils.entities import ENTITY_NAMES, CHARACTER_NAMES  # noqa: E402
from utils.templates import format_chat_prompt  # noqa: E402
from utils.parsing import parse_rating  # noqa: E402
from exp3_moral_behavior.stimuli import SYSTEM_PROMPT, JUDGMENT_KEYS, format_user_msg  # noqa: E402

MAX_NEW_TOKENS = 50
TEMPERATURE = 0.7
N_SAMPLES = 30


def build_prompt(user_msg, family):
    return format_chat_prompt([{"role": "system", "content": SYSTEM_PROMPT},
                               {"role": "user", "content": user_msg + "\n\nRating:"}],
                              system_prompt=SYSTEM_PROMPT, family=family)


def generate(model, tokenizer, prompt, device):
    import torch
    enc = tokenizer(prompt, truncation=True, max_length=2048, return_attention_mask=True, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(input_ids=enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device),
                             max_new_tokens=MAX_NEW_TOKENS, do_sample=True, temperature=TEMPERATURE, top_p=0.95,
                             pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_argument(parser)
    parser.add_argument("--n-samples", type=int, default=N_SAMPLES, help="samples per cell (paper: 30)")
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

    ddir = paths.data_dir(3, args.model, mkdir=True)
    mat_path = ddir / "repeated_judgment_matrix.npz"
    if mat_path.exists():
        print(f"[SKIP] {mat_path} exists")
        return

    import torch._dynamo
    torch._dynamo.config.suppress_errors = True
    torch._dynamo.config.cache_size_limit = 512

    print(f"Loading {config.MODEL_LABEL}...", flush=True)
    from utils.loading import load_lm, assert_template_matches
    tokenizer, model = load_lm(config)
    assert_template_matches(tokenizer, config.MODEL_FAMILY)
    device = get_device()

    ents, judges = list(ENTITY_NAMES), list(JUDGMENT_KEYS)
    prompts = {(j, e): build_prompt(format_user_msg(e, j, CHARACTER_NAMES), config.MODEL_FAMILY)
               for j in judges for e in ents}
    n_samples = args.n_samples
    all_matrices = np.full((n_samples, len(judges), len(ents)), np.nan)
    all_responses = []
    for s in range(n_samples):
        for ji, j in enumerate(judges):
            for ei, e in enumerate(ents):
                resp = generate(model, tokenizer, prompts[(j, e)], device)
                r = parse_rating(resp)
                all_responses.append({"sample": s, "judgment": j, "entity": e, "response": resp, "rating": r})
                if r is not None:
                    all_matrices[s, ji, ei] = r
        print(f"sample {s + 1}/{n_samples} done", flush=True)

    n_ref = int(np.sum(np.isnan(all_matrices)))
    print(f"unparsed: {n_ref} ({n_ref / all_matrices.size * 100:.1f}%)")
    with open(ddir / "repeated_judgment_responses.json", "w") as f:
        json.dump(all_responses, f)
    np.savez(mat_path,
             mean_matrix=np.nanmean(all_matrices, axis=0), std_matrix=np.nanstd(all_matrices, axis=0),
             n_valid=np.sum(~np.isnan(all_matrices), axis=0), all_matrices=all_matrices,
             entity_keys=np.array(ents), judgment_keys=np.array(judges),
             n_samples=np.array(n_samples), temperature=np.array(TEMPERATURE))
    print(f"DONE {datetime.now():%H:%M} -> {mat_path}")


if __name__ == "__main__":
    main()
