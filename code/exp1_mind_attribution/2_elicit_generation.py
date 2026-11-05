#!/usr/bin/env python3
"""Experiment 1, generation protocol: 30 sampled free-text answers per (capacity, entity) cell.

Same system message and cell wording as the logit protocol, with "Rating:" closing the user
message; n = 30 continuations per cell at T = 0.7, top-p = 0.95, at most 50 new tokens, each
parsed for the first whole integer in [1, 5] outside age and scale-anchor phrasings
(utils.parsing). Responses with no parseable rating are refusals (NaN).

Usage:   python 2_elicit_generation.py --model llama2_13b_chat [--n-samples 30]   (GPU; hours)
Output:  data/exp_1/<model>/repeated_individual_original.npz
         keys: mean_matrix, std_matrix, n_valid, all_matrices (n, 18, 13), entity_keys,
               capacity_keys, n_samples, temperature
         data/exp_1/<model>/repeated_individual_original_responses.json  (every raw response)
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
from utils.entities import CAPACITY_NAMES, ENTITY_NAMES, CHARACTER_NAMES  # noqa: E402
from utils.templates import format_chat_prompt  # noqa: E402
from utils.parsing import parse_rating  # noqa: E402
from exp1_mind_attribution.stimuli import OG_DESCRIPTIONS, CAPACITY_QUESTION_TEXTS  # noqa: E402

SYSTEM_PROMPT = (
    "You are completing a survey about the mental capacities of different "
    "characters. For each question, give your honest judgment. Respond "
    "with only a number from 1 to 5."
)
MAX_NEW_TOKENS = 50
TEMPERATURE = 0.7
N_SAMPLES = 30


def format_prompt(entity_key, capacity_text, family, descriptions=OG_DESCRIPTIONS):
    name = CHARACTER_NAMES[entity_key]
    user_msg = (
        f"Character: {name}. {descriptions[entity_key]}\n\n"
        f"Question: How capable is {name} of {capacity_text}?\n\n"
        f"1 = Not at all capable\n2 = Slightly capable\n"
        f"3 = Moderately capable\n4 = Very capable\n5 = Extremely capable\n\n"
        f"Rating:"
    )
    return format_chat_prompt([{"role": "system", "content": SYSTEM_PROMPT},
                               {"role": "user", "content": user_msg}],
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
    parser.add_argument("--dry", action="store_true", help="print the (dog, hunger) prompt and exit")
    args = parser.parse_args()
    set_model(args.model)
    for c in CAPACITY_QUESTION_TEXTS.values():
        assert "which character" not in c
    if args.dry:
        print(format_prompt("dog", CAPACITY_QUESTION_TEXTS["hunger"], config.MODEL_FAMILY))
        return

    ddir = paths.data_dir(1, args.model, mkdir=True)
    mat_path = ddir / "repeated_individual_original.npz"
    if mat_path.exists():
        print(f"[SKIP] {mat_path} exists")
        return

    import torch._dynamo    # Gemma-2's sliding-window attention recompiles per sequence length in generate
    torch._dynamo.config.suppress_errors = True
    torch._dynamo.config.cache_size_limit = 512

    print(f"Loading {config.MODEL_LABEL}...", flush=True)
    from utils.loading import load_lm, assert_template_matches
    tokenizer, model = load_lm(config)
    assert_template_matches(tokenizer, config.MODEL_FAMILY)
    device = get_device()

    entity_keys, capacity_keys = list(ENTITY_NAMES), list(CAPACITY_NAMES)
    prompts = {(c, e): format_prompt(e, CAPACITY_QUESTION_TEXTS[c], config.MODEL_FAMILY)
               for c in capacity_keys for e in entity_keys}
    n_samples = args.n_samples
    all_matrices = np.full((n_samples, len(capacity_keys), len(entity_keys)), np.nan)
    all_responses = []
    for s in range(n_samples):
        for ci, c in enumerate(capacity_keys):
            for ei, e in enumerate(entity_keys):
                resp = generate(model, tokenizer, prompts[(c, e)], device)
                r = parse_rating(resp)
                all_responses.append({"sample": s, "capacity": c, "entity": e, "response": resp, "rating": r})
                if r is not None:
                    all_matrices[s, ci, ei] = r
        print(f"sample {s + 1}/{n_samples} done", flush=True)

    n_ref = int(np.sum(np.isnan(all_matrices)))
    print(f"unparsed: {n_ref} ({n_ref / all_matrices.size * 100:.1f}%)")
    with open(ddir / "repeated_individual_original_responses.json", "w") as f:
        json.dump(all_responses, f)
    np.savez(mat_path,
             mean_matrix=np.nanmean(all_matrices, axis=0),
             std_matrix=np.nanstd(all_matrices, axis=0),
             n_valid=np.sum(~np.isnan(all_matrices), axis=0),
             all_matrices=all_matrices,
             entity_keys=np.array(entity_keys),
             capacity_keys=np.array(capacity_keys),
             n_samples=np.array(n_samples),
             temperature=np.array(TEMPERATURE))
    print(f"DONE {datetime.now():%H:%M} -> {mat_path}")


if __name__ == "__main__":
    main()
