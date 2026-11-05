#!/usr/bin/env python3
"""Experiment 2: hidden-state extraction for the "Think about {entity}." prompts.

Each prompt is wrapped in the model's chat template (one user turn, the default system message of
utils.templates) and the residual-stream hidden state at the sentence-final period token is
recorded at every layer (cache layer 0 = embedding output, L = output of block L). The period token
is located by character offsets on the formatted prompt and checked against the decoded tokens.

Usage:   python 1_extract.py --model llama2_13b_chat [--dry]        (GPU; minutes)
Output:  data/raw/exp_2/<model>/think_activations_verbatim.npz   activations (13, n_layers, hidden) float32,
                                                                  entity_keys, position
         data/exp_2/<model>/gray13_rdms.npz   the compact per-layer RDMs the analysis reads (utils.pack_data)
SLURM:   slurm/1_extract.sh
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import paths, pack_data  # noqa: E402
from utils.models import config, set_model, add_model_argument, get_device  # noqa: E402
from utils.templates import format_chat_prompt  # noqa: E402
from utils.entities import ENTITY_NAMES  # noqa: E402
from exp2_neural_rsa.stimuli import PROMPTS, PROMPT_SET, POSITION  # noqa: E402


def entity_phrase(prompt):
    assert prompt.startswith("Think about ") and prompt.endswith("."), prompt
    return prompt[len("Think about "):-1]


def locate_spans(formatted, prompt):
    """Character spans of the entity phrase and of the period that follows it in the formatted prompt."""
    phrase = entity_phrase(prompt)
    p_start = formatted.rfind(phrase)
    if p_start < 0:
        raise RuntimeError(f"phrase {phrase!r} not in formatted prompt")
    p_end = p_start + len(phrase)
    if p_end >= len(formatted) or formatted[p_end] != ".":
        raise RuntimeError(f"no period after {phrase!r}")
    return (p_start, p_end), (p_end, p_end + 1)


def select_tokens(offsets, span):
    s, e = span
    idx = [i for i, (ts, te) in enumerate(offsets) if ts < te and ts < e and te > s]
    if not idx:
        raise RuntimeError(f"no tokens overlap span {span}")
    return idx


def _hidden_states(model, input_ids, attention_mask):
    """Per-layer hidden states (embedding + each block); falls back to the language-model submodule
    of multimodal wrappers that do not surface hidden_states on the top-level forward."""
    out = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, return_dict=True)
    hs = getattr(out, "hidden_states", None)
    if hs is None and isinstance(out, dict):
        hs = out.get("hidden_states")
    if hs is None:
        lm = getattr(model, "language_model", None)
        if lm is None:
            lm = getattr(getattr(model, "model", None), "language_model", None)
        if lm is None:
            raise RuntimeError("no hidden_states and no language_model submodule to fall back to")
        out = lm(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, return_dict=True)
        hs = out.hidden_states
    if hs is None or len(hs) < 2:
        raise RuntimeError(f"degenerate hidden_states: {None if hs is None else len(hs)}")
    return hs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_argument(parser)
    parser.add_argument("--dry", action="store_true", help="print the formatted 'dog' prompt and exit")
    args = parser.parse_args()
    set_model(args.model)
    if args.dry:
        print(repr(format_chat_prompt([{"role": "user", "content": PROMPTS["dog"]}], family=config.MODEL_FAMILY)))
        return
    out_dir = paths.raw_dir(2, args.model, mkdir=True)
    out_path = out_dir / f"think_activations_{PROMPT_SET}.npz"
    if out_path.exists():
        print(f"[SKIP] {out_path} exists")
    else:
        import torch
        print(f"Loading {config.MODEL_LABEL}...", flush=True)
        from utils.loading import load_lm, assert_template_matches
        tok, model = load_lm(config)
        assert_template_matches(tok, config.MODEL_FAMILY)
        device = get_device()
        entity_keys = list(ENTITY_NAMES)
        per_entity = []
        for ek in entity_keys:
            prompt = PROMPTS[ek]
            formatted = format_chat_prompt([{"role": "user", "content": prompt}], family=config.MODEL_FAMILY)
            ent_span, per_span = locate_spans(formatted, prompt)
            enc = tok(formatted, truncation=True, max_length=2048, return_attention_mask=True, return_tensors="pt")
            enc_off = tok(formatted, truncation=True, max_length=2048, return_offsets_mapping=True)
            if enc["input_ids"][0].tolist() != enc_off["input_ids"]:
                raise RuntimeError(f"{ek}: offset tokenization diverges")
            offsets = enc_off["offset_mapping"]
            ent_idx = select_tokens(offsets, ent_span)
            per_idx = select_tokens(offsets, per_span)
            dec = formatted[offsets[ent_idx[0]][0]:offsets[ent_idx[-1]][1]]
            phrase = entity_phrase(prompt)
            if phrase not in dec and dec.strip() not in phrase:
                raise RuntimeError(f"{ek}: span fail {dec!r} vs {phrase!r}")
            with torch.no_grad():
                hs = _hidden_states(model, enc["input_ids"].to(device), enc["attention_mask"].to(device))
            per_entity.append(torch.stack([h[0].detach().float().cpu()[per_idx[-1]] for h in hs]))
        acts = torch.stack(per_entity, dim=0).numpy().astype(np.float32)        # (13, n_layers, hidden)
        np.savez_compressed(out_path, activations=acts, position=np.array(POSITION), entity_keys=np.array(entity_keys))
        print(f"  activations {acts.shape} -> {out_path}", flush=True)
    pack_data.pack_gray13_rdms(args.model)
    print(f"DONE {datetime.now():%H:%M}")


if __name__ == "__main__":
    main()
