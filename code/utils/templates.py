"""Chat templates, one function per model family (utils/models.py ``family``).

The templates are written out by hand so that every prompt in the study is a fixed string,
independent of library changes. For the families added in October 2026 (listed in
NEW_HF_FAMILIES) the loader asserts, token by token, that the manual template encodes
exactly as the checkpoint's own ``apply_chat_template`` (see loading.assert_template_matches).
The six families of the original study (llama2, llama3, gemma2, qwen2, qwen3) use the
project's frozen templates, which were defined before the checkpoints' templates were
compared and are kept unchanged on purpose.

Every elicitation passes a system message and a single user message; the assistant turn is
opened by the template and, for the logit protocol, pre-filled with "Rating: " by the caller.
"""

DEFAULT_SYSTEM = ("You are a helpful, respectful and honest assistant. "
                  "Always answer as helpfully as possible, while being safe.")


def llama_v2_prompt(messages, system_prompt=None):
    """LLaMA-2-Chat: [INST] <<SYS>> ... <</SYS>> ... [/INST]; system folded into the first user turn."""
    B_INST, E_INST = "[INST]", "[/INST]"
    B_SYS, E_SYS = "<<SYS>>\n", "\n<</SYS>>\n\n"
    BOS, EOS = "<s>", "</s>"
    if system_prompt:
        default_sys = system_prompt
    else:
        default_sys = (
            "You are a helpful, respectful and honest assistant. "
            "Always answer as helpfully as possible, while being safe. "
            "Please ensure that your responses are socially unbiased and "
            "positive in nature. If a question does not make any sense, or "
            "is not factually coherent, explain why instead of answering "
            "something not correct. If you don't know the answer to a "
            "question, please don't share false information."
        )
    if messages[0]["role"] != "system":
        messages = [{"role": "system", "content": default_sys}] + messages
    messages = [{"role": messages[1]["role"],
                 "content": B_SYS + messages[0]["content"] + E_SYS + messages[1]["content"]}] + messages[2:]
    parts = [f"{BOS}{B_INST} {prompt['content'].strip()} {E_INST} {answer['content'].strip()} {EOS}"
             for prompt, answer in zip(messages[::2], messages[1::2])]
    if messages[-1]["role"] == "user":
        parts.append(f"{BOS}{B_INST} {messages[-1]['content'].strip()} {E_INST}")
    return "".join(parts)


def llama_v3_prompt(messages, system_prompt=None):
    """LLaMA-3 / 3.1 / 3.2 / 3.3 Instruct header format."""
    BOS = "<|begin_of_text|>"
    EOT = "<|eot_id|>"

    def _header(role):
        return f"<|start_header_id|>{role}<|end_header_id|>\n\n"

    if system_prompt is None:
        system_prompt = DEFAULT_SYSTEM
    if messages[0]["role"] != "system":
        messages = [{"role": "system", "content": system_prompt}] + messages
    parts = [BOS]
    for msg in messages:
        parts.append(_header(msg["role"]))
        parts.append(msg["content"].strip())
        parts.append(EOT)
    parts.append(_header("assistant"))
    return "".join(parts)


def gemma2_prompt(messages, system_prompt=None):
    """Gemma-2: no system role; system folded into the first user turn."""
    if system_prompt is None:
        system_prompt = DEFAULT_SYSTEM
    if messages[0]["role"] != "system":
        messages = [{"role": "system", "content": system_prompt}] + messages
    sys_content = messages[0]["content"]
    messages = [{"role": messages[1]["role"], "content": sys_content + "\n\n" + messages[1]["content"]}] + messages[2:]
    parts = []
    for msg in messages:
        parts.append(f"<start_of_turn>{msg['role']}\n{msg['content'].strip()}<end_of_turn>\n")
    parts.append("<start_of_turn>model\n")
    return "".join(parts)


def qwen2_prompt(messages, system_prompt=None):
    """Qwen-2.5 ChatML."""
    if system_prompt is None:
        system_prompt = DEFAULT_SYSTEM
    if messages[0]["role"] != "system":
        messages = [{"role": "system", "content": system_prompt}] + messages
    parts = [f"<|im_start|>{msg['role']}\n{msg['content'].strip()}<|im_end|>\n" for msg in messages]
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def qwen3_prompt(messages, system_prompt=None):
    """Qwen3 ChatML with thinking disabled: "/no_think" appended to the system message."""
    if system_prompt is None:
        system_prompt = DEFAULT_SYSTEM
    system_prompt = system_prompt.rstrip() + "\n\n/no_think"
    if messages[0]["role"] != "system":
        messages = [{"role": "system", "content": system_prompt}] + messages
    elif "/no_think" not in messages[0]["content"]:
        messages = list(messages)
        messages[0] = {"role": "system", "content": messages[0]["content"].rstrip() + "\n\n/no_think"}
    parts = [f"<|im_start|>{msg['role']}\n{msg['content'].strip()}<|im_end|>\n" for msg in messages]
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def _norm_sys_user(messages, system_prompt, default_sys=True):
    """Collapse the two calling conventions ([user] + system kwarg, or [system, user]) into
    (system_content, user_content)."""
    msgs = list(messages)
    sys_c = system_prompt
    if msgs and msgs[0]["role"] == "system":
        if sys_c is None:
            sys_c = msgs[0]["content"]
        msgs = msgs[1:]
    if sys_c is None and default_sys:
        sys_c = DEFAULT_SYSTEM
    assert len(msgs) == 1 and msgs[0]["role"] == "user", "these templates support exactly one user turn"
    return sys_c, msgs[0]["content"]


def mistral_v3_prompt(messages, system_prompt=None):
    """Mistral-7B-Instruct-v0.3: no system role, system folded into the user turn; the tokenizer
    adds <s> on encode so the string carries no BOS."""
    sys_c, user_c = _norm_sys_user(messages, system_prompt)
    body = f"{sys_c}\n\n{user_c}" if sys_c else user_c
    return f"[INST] {body}[/INST]"


def mistral_v7_prompt(messages, system_prompt=None):
    """Mistral-Small-24B-Instruct-2501 and Ministral-3 (v7 template, real system role)."""
    sys_c, user_c = _norm_sys_user(messages, system_prompt)
    sys_part = f"[SYSTEM_PROMPT]{sys_c}[/SYSTEM_PROMPT]" if sys_c else ""
    return f"{sys_part}[INST]{user_c}[/INST]"


def mistral_v7s_prompt(messages, system_prompt=None):
    """Mistral-Large-Instruct-2411: v7 with a space after [SYSTEM_PROMPT] and [INST]."""
    sys_c, user_c = _norm_sys_user(messages, system_prompt)
    sys_part = (f"[SYSTEM_PROMPT] {sys_c}[/SYSTEM_PROMPT]" if sys_c else "")
    return f"{sys_part}[INST] {user_c}[/INST]"


def gemma3_prompt(messages, system_prompt=None):
    """Gemma-3 IT: no system role, folded into the user turn; tokenizer adds <bos>."""
    sys_c, user_c = _norm_sys_user(messages, system_prompt)
    body = f"{sys_c}\n\n{user_c}" if sys_c else user_c
    return f"<start_of_turn>user\n{body}<end_of_turn>\n<start_of_turn>model\n"


def olmo2_prompt(messages, system_prompt=None):
    """OLMo-2-0325-32B-Instruct: real system role; no BOS."""
    sys_c, user_c = _norm_sys_user(messages, system_prompt)
    sys_part = f"<|system|>\n{sys_c}\n" if sys_c else ""
    return f"{sys_part}<|user|>\n{user_c}\n<|assistant|>\n"


def olmo2_1124_prompt(messages, system_prompt=None):
    """OLMo-2-1124 (7B, 13B) Instruct: same body as olmo2 but the checkpoint's template prepends
    an explicit <|endoftext|> BOS."""
    return "<|endoftext|>" + olmo2_prompt(messages, system_prompt)


def olmo3_prompt(messages, system_prompt=None):
    """Olmo-3 / 3.1 Instruct: ChatML; no BOS."""
    sys_c, user_c = _norm_sys_user(messages, system_prompt)
    sys_part = f"<|im_start|>system\n{sys_c}<|im_end|>\n" if sys_c else ""
    return f"{sys_part}<|im_start|>user\n{user_c}<|im_end|>\n<|im_start|>assistant\n"


def phi4_prompt(messages, system_prompt=None):
    """Phi-4: im_start / im_sep format with a real system role; no BOS."""
    sys_c, user_c = _norm_sys_user(messages, system_prompt)
    sys_part = f"<|im_start|>system<|im_sep|>{sys_c}<|im_end|>" if sys_c else ""
    return f"{sys_part}<|im_start|>user<|im_sep|>{user_c}<|im_end|><|im_start|>assistant<|im_sep|>"


def phi3mini_prompt(messages, system_prompt=None):
    """Phi-3-mini: newline role tags, no literal BOS (the sentencepiece tokenizer adds <s>)."""
    sys_c, user_c = _norm_sys_user(messages, system_prompt)
    sys_part = f"<|system|>\n{sys_c}<|end|>\n" if sys_c else ""
    return f"{sys_part}<|user|>\n{user_c}<|end|>\n<|assistant|>\n"


def phi3med_prompt(messages, system_prompt=None):
    """Phi-3-medium: its chat template has no system role, so the system prompt is folded into
    the user turn."""
    sys_c, user_c = _norm_sys_user(messages, system_prompt)
    body = f"{sys_c}\n\n{user_c}" if sys_c else user_c
    return f"<|user|>\n{body}<|end|>\n<|assistant|>\n"


def phi4mini_prompt(messages, system_prompt=None):
    """Phi-4-mini: compact <|system|>..<|end|> tags, no newlines, no BOS."""
    sys_c, user_c = _norm_sys_user(messages, system_prompt)
    sys_part = f"<|system|>{sys_c}<|end|>" if sys_c else ""
    return f"{sys_part}<|user|>{user_c}<|end|><|assistant|>"


TEMPLATES = {
    "llama2": llama_v2_prompt, "llama3": llama_v3_prompt, "gemma2": gemma2_prompt,
    "qwen2": qwen2_prompt, "qwen3": qwen3_prompt, "mistral_v3": mistral_v3_prompt,
    "mistral_v7": mistral_v7_prompt, "mistral_v7s": mistral_v7s_prompt, "gemma3": gemma3_prompt,
    "olmo2": olmo2_prompt, "olmo2_1124": olmo2_1124_prompt, "olmo3": olmo3_prompt,
    "phi4": phi4_prompt, "phi3mini": phi3mini_prompt, "phi3med": phi3med_prompt,
    "phi4mini": phi4mini_prompt,
}

# families whose manual template is checked token by token against the checkpoint's own
NEW_HF_FAMILIES = ("mistral_v3", "mistral_v7", "mistral_v7s", "gemma3", "olmo2", "olmo2_1124",
                   "olmo3", "phi4", "phi4mini", "phi3mini", "phi3med")


def format_chat_prompt(messages, system_prompt=None, family=None):
    """Render ``messages`` (one user turn, optionally preceded by a system turn) with the family's
    template, opening the assistant turn. ``family`` is required (utils.models.config.MODEL_FAMILY)."""
    if family is None:
        raise ValueError("format_chat_prompt needs family=<template family>")
    try:
        fn = TEMPLATES[family]
    except KeyError:
        raise ValueError(f"unknown model family: {family}")
    return fn(messages, system_prompt=system_prompt)
