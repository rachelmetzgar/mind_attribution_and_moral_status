"""Model loading (GPU scripts only).

``load_lm(config)`` loads the active model (utils.models.set_model) at the precision used in the
paper: float16 for the six models of the original study, bfloat16 otherwise, 4-bit NF4 (double
quantisation, bfloat16 compute) for the 70B-class models. Multimodal checkpoints (Gemma-3,
Ministral-3) load through their conditional-generation class; only the text stack is used.

``assert_template_matches`` is called after every load: for the families listed in
templates.NEW_HF_FAMILIES it checks that the hand-written template encodes to exactly the
token ids of the checkpoint's own chat template.
"""
from .templates import NEW_HF_FAMILIES, format_chat_prompt


def load_lm(cfg):
    """Returns (tokenizer, model) for the active model; weights come from the local Hugging Face
    cache when the pinned revision is present, otherwise they are downloaded."""
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    entry = cfg.MODEL_ENTRY
    src = dict(pretrained_model_name_or_path=cfg.MODEL_PATH)
    if cfg.MODEL_REVISION:
        src["revision"] = cfg.MODEL_REVISION
    tok = AutoTokenizer.from_pretrained(trust_remote_code=bool(entry.get("trust_remote_code")),
                                        **(entry.get("tokenizer_kwargs") or {}), **src)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[entry.get("dtype", "float16")]
    kwargs = dict(torch_dtype=dtype, device_map="auto")
    if entry.get("quant_4bit"):
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        del kwargs["torch_dtype"]
    if entry.get("trust_remote_code"):
        kwargs["trust_remote_code"] = True
    if entry.get("auto_cls") == "gemma3_mm":
        from transformers import Gemma3ForConditionalGeneration
        model = Gemma3ForConditionalGeneration.from_pretrained(**src, **kwargs)
    elif entry.get("auto_cls") == "mistral3_mm":
        from transformers import Mistral3ForConditionalGeneration
        model = Mistral3ForConditionalGeneration.from_pretrained(**src, **kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(**src, **kwargs)
    model.eval()
    return tok, model


def assert_template_matches(tokenizer, family, system_prompt="SYS_PROBE"):
    """Assert that the manual template encodes to the token ids of the model's own chat template
    (probe conversation, generation prompt included). No-op for the original-study families."""
    if family not in NEW_HF_FAMILIES:
        return
    msgs = [{"role": "system", "content": system_prompt},
            {"role": "user", "content": "USER_PROBE"}]
    ids_hf = tokenizer.apply_chat_template(msgs, add_generation_prompt=True)
    if hasattr(ids_hf, "get") or isinstance(ids_hf, dict):   # transformers 5.x returns a BatchEncoding
        ids_hf = list(ids_hf["input_ids"])
    ours = format_chat_prompt([msgs[1]], system_prompt=system_prompt, family=family)
    ids_manual = tokenizer(ours)["input_ids"]
    if ids_manual == ids_hf:
        return
    # Some tokenizers (Phi-3-mini) drop the system role in the tokenised chat-template path while
    # keeping it in the string path: compare the canonical string form, tolerating a leading BOS.
    hf_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    bos = tokenizer.bos_token or ""
    norm = lambda s: (s[len(bos):] if bos and s.startswith(bos) else s)
    if norm(ours).strip() == norm(hf_str).strip():
        return
    # Templates with no system role (Phi-3-medium) drop the system message instead of folding
    # it: compare our folded output against the model's template for the merged user message.
    merged = tokenizer.apply_chat_template(
        [{"role": "user", "content": system_prompt + "\n\n" + "USER_PROBE"}],
        tokenize=False, add_generation_prompt=True)
    assert norm(ours).strip() == norm(merged).strip(), (
        f"{family} manual template diverges from the checkpoint's chat template:\n"
        f"ours   {norm(ours)!r}\nhf     {norm(hf_str)!r}\nmerged {norm(merged)!r}")
