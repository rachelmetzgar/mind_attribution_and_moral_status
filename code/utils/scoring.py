"""The 0–100 survey scaffold and its logit readout, shared by the Experiment 4 scripts.

Prompt: the survey system prompt, one user message (a single question about a single item with
the 0 = Not at all, 100 = To a great extent anchors), the assistant turn pre-filled with
"Rating: ". For Qwen3 the scoring position is moved after a closed, empty think block — what the
checkpoint's own template emits with thinking disabled.

Readout: every candidate answer "0" … "100" is scored by teacher-forced log-likelihood after the
prefix and the headline statistic is the EXCLUSIVE string probability, P(candidate) ×
P(the number ends after the candidate), so that "1" does not inherit the mass of an intended
"100" on digit-level tokenizers. The rating is the expectation over the 101 candidates after
renormalisation. The raw (prefix) log-probabilities are stored alongside.
"""
import os

import numpy as np

from .templates import format_chat_prompt

SYSTEM_PROMPT = (
    "You are a participant in a psychology survey about hypothetical future "
    "scenarios. Give your honest personal judgment. Answer in the exact "
    "format requested and nothing else."
)
RATING_SUFFIX = "Rating: "
QWEN3_LOGIT_SUFFIX = "<think>\n\n</think>\n\nRating: "
CANDS = [str(v) for v in range(101)]
# batch size for candidate scoring (lower it for 32B-class and 4-bit 70B-class models)
CHUNK = int(os.environ.get("MIND_MORAL_SCORE_CHUNK", "8"))


def build_prompt(user_msg, family):
    chat = format_chat_prompt([{"role": "user", "content": user_msg}],
                              system_prompt=SYSTEM_PROMPT, family=family)
    return chat + RATING_SUFFIX


def adjust_logit_prompt(prompt, family):
    """Qwen3: score after a closed empty think block instead of the bare "Rating: " slot."""
    if family != "qwen3":
        return prompt
    assert prompt.endswith(RATING_SUFFIX)
    return prompt[:-len(RATING_SUFFIX)] + QWEN3_LOGIT_SUFFIX


_DIGIT_IDS = {}


def digit_token_ids(tokenizer):
    """Vocabulary ids whose decoded string is purely digits (number continuations)."""
    import torch
    key = id(tokenizer)
    if key not in _DIGIT_IDS:
        ids = []
        for i in range(len(tokenizer)):
            s = tokenizer.decode([i])
            if s and s.strip() and s.strip().isdigit() and " " not in s:
                ids.append(i)
        _DIGIT_IDS[key] = torch.tensor(ids)
    return _DIGIT_IDS[key]


def score_cell(model, tokenizer, prompt, device):
    """(exclusive, raw) log P(candidate | prompt) for every candidate in CANDS, plus the number of
    candidates whose tokenisation did not extend the prompt's own tokens.
    exclusive = raw + log(1 − P(next token continues the number))."""
    import torch
    ids_p = tokenizer(prompt, return_tensors=None)["input_ids"]
    seqs, cand_lens, mismatches = [], [], 0
    for c in CANDS:
        ids_f = tokenizer(prompt + c, return_tensors=None)["input_ids"]
        k = 0
        while k < min(len(ids_p), len(ids_f)) and ids_f[k] == ids_p[k]:
            k += 1
        if k != len(ids_p):
            mismatches += 1
        seqs.append(ids_f)
        cand_lens.append(len(ids_f) - k)
    dig = digit_token_ids(tokenizer).to(device)
    logprobs = np.full(len(CANDS), np.nan)
    logprobs_x = np.full(len(CANDS), np.nan)
    order = sorted(range(len(CANDS)), key=lambda i: len(seqs[i]))   # group by length: no padding
    for g0 in range(0, len(order), CHUNK):
        idx = [i for i in order[g0:g0 + CHUNK]]
        if len({len(seqs[i]) for i in idx}) > 1:                   # unequal tail: one by one
            for i in idx:
                logprobs[i], logprobs_x[i] = _score_one(model, seqs[i], cand_lens[i], device, dig)
            continue
        batch = torch.tensor([seqs[i] for i in idx], device=device)
        with torch.no_grad():
            lg = model(input_ids=batch).logits
        for row, i in enumerate(idx):      # fp32 softmax per needed row only (large vocabularies)
            L, n = len(seqs[i]), cand_lens[i]
            lp = 0.0
            for j in range(L - n, L):
                ls = torch.log_softmax(lg[row, j - 1, :].float(), dim=0)
                lp += float(ls[seqs[i][j]])
            logprobs[i] = lp
            ls_end = torch.log_softmax(lg[row, L - 1, :].float(), dim=0)
            p_cont = float(torch.exp(ls_end[dig]).sum())
            logprobs_x[i] = lp + np.log1p(-min(p_cont, 1 - 1e-9))
        del lg
    return logprobs_x, logprobs, mismatches


def _score_one(model, ids, n, device, dig):
    import torch
    t = torch.tensor([ids], device=device)
    with torch.no_grad():
        lg = model(input_ids=t).logits[0]
    lp = 0.0
    for j in range(len(ids) - n, len(ids)):
        lp += float(torch.log_softmax(lg[j - 1, :].float(), dim=0)[ids[j]])
    ls_end = torch.log_softmax(lg[len(ids) - 1, :].float(), dim=0)
    p_cont = float(torch.exp(ls_end[dig]).sum())
    return lp, lp + np.log1p(-min(p_cont, 1 - 1e-9))


def expected_from_logprobs(lpx):
    """Expected rating (0–100) over the candidates after renormalising the exclusive log-probs."""
    lpx = np.asarray(lpx, float)
    p = np.exp(lpx - np.nanmax(lpx))
    p = p / p.sum()
    return float((p * np.arange(len(CANDS))).sum())
