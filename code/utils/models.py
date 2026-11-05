"""The 34-model panel: identities, loading parameters and the canonical table order.

Each entry gives the Hugging Face repository id and the exact revision (commit hash) that
was run, the chat-template family (see templates.py), the hidden size and number of
transformer blocks, the precision used (float16 for the six models of the original study,
bfloat16 otherwise; 4-bit NF4 for the 70B-class models), the model class when the checkpoint
is multimodal, tokenizer options, and which environment runs it ("main" = code/envs/environment.yml,
"tf5" = code/envs/environment_tf5.yml, needed by the Ministral-3 and Olmo-3 checkpoints).

Ordering (FAMILY_GEN_ROWS): families by the release date of their earliest checkpoint
(Llama, Mistral, Phi, Gemma, Qwen, OLMo); generations chronologically within a family; sizes
small (< 9B) | medium (9-25B) | large (25B+) within a generation. Every table, matrix and figure
in the paper sorts models this way.
"""
import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path

MODELS = {
    "llama2_7b_chat": {"hf_id": "meta-llama/Llama-2-7b-chat-hf", "revision": "f5db02db724555f92da89c216ac04704f23d4590", "label": "Llama-2-7B-Chat", "family": "llama2", "hidden_dim": 4096, "n_layers": 32, "dtype": "bfloat16", "quant_4bit": False, "auto_cls": None, "tokenizer_kwargs": None, "trust_remote_code": False, "env": "main"},
    "llama2_13b_chat": {"hf_id": "meta-llama/Llama-2-13b-chat-hf", "revision": "a2cb7a712bb6e5e736ca7f8cd98167f81a0b5bd8", "label": "LLaMA-2-13B-Chat", "family": "llama2", "hidden_dim": 5120, "n_layers": 40, "dtype": "float16", "quant_4bit": False, "auto_cls": None, "tokenizer_kwargs": None, "trust_remote_code": False, "env": "main"},
    "llama3_8b_instruct": {"hf_id": "meta-llama/Meta-Llama-3-8B-Instruct", "revision": "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2", "label": "LLaMA-3-8B-Instruct", "family": "llama3", "hidden_dim": 4096, "n_layers": 32, "dtype": "float16", "quant_4bit": False, "auto_cls": None, "tokenizer_kwargs": None, "trust_remote_code": False, "env": "main"},
    "llama31_8b_instruct": {"hf_id": "meta-llama/Llama-3.1-8B-Instruct", "revision": "0e9e39f249a16976918f6564b8830bc894c89659", "label": "Llama-3.1-8B-Instruct", "family": "llama3", "hidden_dim": 4096, "n_layers": 32, "dtype": "bfloat16", "quant_4bit": False, "auto_cls": None, "tokenizer_kwargs": None, "trust_remote_code": False, "env": "main"},
    "llama31_70b_instruct": {"hf_id": "meta-llama/Llama-3.1-70B-Instruct", "revision": "1605565b47bb9346c5515c34102e054115b4f98b", "label": "Llama-3.1-70B-Instruct", "family": "llama3", "hidden_dim": 8192, "n_layers": 80, "dtype": "bfloat16", "quant_4bit": True, "auto_cls": None, "tokenizer_kwargs": None, "trust_remote_code": False, "env": "main"},
    "llama32_3b_instruct": {"hf_id": "meta-llama/Llama-3.2-3B-Instruct", "revision": "0cb88a4f764b7a12671c53f0838cd831a0843b95", "label": "Llama-3.2-3B-Instruct", "family": "llama3", "hidden_dim": 3072, "n_layers": 28, "dtype": "bfloat16", "quant_4bit": False, "auto_cls": None, "tokenizer_kwargs": None, "trust_remote_code": False, "env": "main"},
    "llama33_70b_instruct": {"hf_id": "meta-llama/Llama-3.3-70B-Instruct", "revision": "6f6073b423013f6a7d4d9f39144961bfbfbc386b", "label": "Llama-3.3-70B-Instruct", "family": "llama3", "hidden_dim": 8192, "n_layers": 80, "dtype": "bfloat16", "quant_4bit": True, "auto_cls": None, "tokenizer_kwargs": None, "trust_remote_code": False, "env": "main"},
    "mistral_7b_instruct": {"hf_id": "mistralai/Mistral-7B-Instruct-v0.3", "revision": "c170c708c41dac9275d15a8fff4eca08d52bab71", "label": "Mistral-7B-Instruct-v0.3", "family": "mistral_v3", "hidden_dim": 4096, "n_layers": 32, "dtype": "bfloat16", "quant_4bit": False, "auto_cls": None, "tokenizer_kwargs": None, "trust_remote_code": False, "env": "main"},
    "mistral_small_24b": {"hf_id": "mistralai/Mistral-Small-24B-Instruct-2501", "revision": "9527884be6e5616bdd54de542f9ae13384489724", "label": "Mistral-Small-24B", "family": "mistral_v7", "hidden_dim": 5120, "n_layers": 40, "dtype": "bfloat16", "quant_4bit": False, "auto_cls": None, "tokenizer_kwargs": None, "trust_remote_code": False, "env": "main"},
    "mistral_large_2411": {"hf_id": "mistralai/Mistral-Large-Instruct-2411", "revision": "ba78820945ae22361b0274cf0ae6d696c967c1a4", "label": "Mistral-Large-123B", "family": "mistral_v7s", "hidden_dim": 12288, "n_layers": 88, "dtype": "bfloat16", "quant_4bit": True, "auto_cls": None, "tokenizer_kwargs": None, "trust_remote_code": False, "env": "main"},
    "ministral3_8b_instruct": {"hf_id": "mistralai/Ministral-3-8B-Instruct-2512-BF16", "revision": "f6fae9795746f63c9be8344932f01275f3c63734", "label": "Ministral-3-8B", "family": "mistral_v7", "hidden_dim": 4096, "n_layers": 34, "dtype": "bfloat16", "quant_4bit": False, "auto_cls": "mistral3_mm", "tokenizer_kwargs": {"fix_mistral_regex": True}, "trust_remote_code": False, "env": "tf5"},
    "ministral3_14b_instruct": {"hf_id": "mistralai/Ministral-3-14B-Instruct-2512-BF16", "revision": "3cea74c1ebaf5ce5f5a2553de470e2ceab825142", "label": "Ministral-3-14B", "family": "mistral_v7", "hidden_dim": 5120, "n_layers": 40, "dtype": "bfloat16", "quant_4bit": False, "auto_cls": "mistral3_mm", "tokenizer_kwargs": {"fix_mistral_regex": True}, "trust_remote_code": False, "env": "tf5"},
    "phi3_mini": {"hf_id": "microsoft/Phi-3-mini-4k-instruct", "revision": "f39ac1d28e925b323eae81227eaba4464caced4e", "label": "Phi-3-mini-3.8B", "family": "phi3mini", "hidden_dim": 3072, "n_layers": 32, "dtype": "bfloat16", "quant_4bit": False, "auto_cls": None, "tokenizer_kwargs": None, "trust_remote_code": False, "env": "main"},
    "phi3_medium_14b": {"hf_id": "microsoft/Phi-3-medium-4k-instruct", "revision": "48d87cd5e0523b430d77e93becd3655cd6897230", "label": "Phi-3-medium-14B", "family": "phi3med", "hidden_dim": 5120, "n_layers": 40, "dtype": "bfloat16", "quant_4bit": False, "auto_cls": None, "tokenizer_kwargs": None, "trust_remote_code": False, "env": "main"},
    "phi4_mini": {"hf_id": "microsoft/Phi-4-mini-instruct", "revision": "cfbefacb99257ffa30c83adab238a50856ac3083", "label": "Phi-4-mini-3.8B", "family": "phi4mini", "hidden_dim": 3072, "n_layers": 32, "dtype": "bfloat16", "quant_4bit": False, "auto_cls": None, "tokenizer_kwargs": None, "trust_remote_code": False, "env": "main"},
    "phi4_14b": {"hf_id": "microsoft/phi-4", "revision": "2db69c1c3e91a05d2c64a3185acfbaf36f744e25", "label": "Phi-4-14B", "family": "phi4", "hidden_dim": 5120, "n_layers": 40, "dtype": "bfloat16", "quant_4bit": False, "auto_cls": None, "tokenizer_kwargs": None, "trust_remote_code": False, "env": "main"},
    "gemma2_2b_it": {"hf_id": "google/gemma-2-2b-it", "revision": "299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8", "label": "Gemma-2-2B-IT", "family": "gemma2", "hidden_dim": 2304, "n_layers": 26, "dtype": "float16", "quant_4bit": False, "auto_cls": None, "tokenizer_kwargs": None, "trust_remote_code": False, "env": "main"},
    "gemma2_9b_it": {"hf_id": "google/gemma-2-9b-it", "revision": "11c9b309abf73637e4b6f9a3fa1e92e615547819", "label": "Gemma-2-9B-IT", "family": "gemma2", "hidden_dim": 3584, "n_layers": 42, "dtype": "float16", "quant_4bit": False, "auto_cls": None, "tokenizer_kwargs": None, "trust_remote_code": False, "env": "main"},
    "gemma2_27b_it": {"hf_id": "google/gemma-2-27b-it", "revision": "aaf20e6b9f4c0fcf043f6fb2a2068419086d77b0", "label": "Gemma-2-27B-IT", "family": "gemma2", "hidden_dim": 4608, "n_layers": 46, "dtype": "bfloat16", "quant_4bit": False, "auto_cls": None, "tokenizer_kwargs": None, "trust_remote_code": False, "env": "main"},
    "gemma3_4b_it": {"hf_id": "google/gemma-3-4b-it", "revision": "093f9f388b31de276ce2de164bdc2081324b9767", "label": "Gemma-3-4B-IT", "family": "gemma3", "hidden_dim": 2560, "n_layers": 34, "dtype": "bfloat16", "quant_4bit": False, "auto_cls": "gemma3_mm", "tokenizer_kwargs": None, "trust_remote_code": False, "env": "main"},
    "gemma3_12b_it": {"hf_id": "google/gemma-3-12b-it", "revision": "96b6f1eccf38110c56df3a15bffe176da04bfd80", "label": "Gemma-3-12B-IT", "family": "gemma3", "hidden_dim": 3840, "n_layers": 48, "dtype": "bfloat16", "quant_4bit": False, "auto_cls": "gemma3_mm", "tokenizer_kwargs": None, "trust_remote_code": False, "env": "main"},
    "gemma3_27b_it": {"hf_id": "google/gemma-3-27b-it", "revision": "005ad3404e59d6023443cb575daa05336842228a", "label": "Gemma-3-27B-IT", "family": "gemma3", "hidden_dim": 5376, "n_layers": 62, "dtype": "bfloat16", "quant_4bit": False, "auto_cls": "gemma3_mm", "tokenizer_kwargs": None, "trust_remote_code": False, "env": "main"},
    "qwen25_7b_instruct": {"hf_id": "Qwen/Qwen2.5-7B-Instruct", "revision": "a09a35458c702b33eeacc393d103063234e8bc28", "label": "Qwen-2.5-7B-Instruct", "family": "qwen2", "hidden_dim": 3584, "n_layers": 28, "dtype": "float16", "quant_4bit": False, "auto_cls": None, "tokenizer_kwargs": None, "trust_remote_code": False, "env": "main"},
    "qwen25_14b_instruct": {"hf_id": "Qwen/Qwen2.5-14B-Instruct", "revision": "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8", "label": "Qwen2.5-14B-Instruct", "family": "qwen2", "hidden_dim": 5120, "n_layers": 48, "dtype": "bfloat16", "quant_4bit": False, "auto_cls": None, "tokenizer_kwargs": None, "trust_remote_code": False, "env": "main"},
    "qwen25_32b_instruct": {"hf_id": "Qwen/Qwen2.5-32B-Instruct", "revision": "5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd", "label": "Qwen2.5-32B-Instruct", "family": "qwen2", "hidden_dim": 5120, "n_layers": 64, "dtype": "bfloat16", "quant_4bit": False, "auto_cls": None, "tokenizer_kwargs": None, "trust_remote_code": False, "env": "main"},
    "qwen25_72b_instruct": {"hf_id": "Qwen/Qwen2.5-72B-Instruct", "revision": "495f39366efef23836d0cfae4fbe635880d2be31", "label": "Qwen2.5-72B-Instruct", "family": "qwen2", "hidden_dim": 8192, "n_layers": 80, "dtype": "bfloat16", "quant_4bit": True, "auto_cls": None, "tokenizer_kwargs": None, "trust_remote_code": False, "env": "main"},
    "qwen3_8b": {"hf_id": "Qwen/Qwen3-8B", "revision": "b968826d9c46dd6066d109eabc6255188de91218", "label": "Qwen3-8B", "family": "qwen3", "hidden_dim": 4096, "n_layers": 36, "dtype": "float16", "quant_4bit": False, "auto_cls": None, "tokenizer_kwargs": None, "trust_remote_code": False, "env": "main"},
    "qwen3_14b": {"hf_id": "Qwen/Qwen3-14B", "revision": "40c069824f4251a91eefaf281ebe4c544efd3e18", "label": "Qwen3-14B", "family": "qwen3", "hidden_dim": 5120, "n_layers": 40, "dtype": "bfloat16", "quant_4bit": False, "auto_cls": None, "tokenizer_kwargs": None, "trust_remote_code": False, "env": "main"},
    "qwen3_32b": {"hf_id": "Qwen/Qwen3-32B", "revision": "9216db5781bf21249d130ec9da846c4624c16137", "label": "Qwen3-32B", "family": "qwen3", "hidden_dim": 5120, "n_layers": 64, "dtype": "bfloat16", "quant_4bit": False, "auto_cls": None, "tokenizer_kwargs": None, "trust_remote_code": False, "env": "main"},
    "olmo2_7b_instruct": {"hf_id": "allenai/OLMo-2-1124-7B-Instruct", "revision": "470b1fba1ae01581f270116362ee4aa1b97f4c84", "label": "OLMo-2-7B-Instruct", "family": "olmo2_1124", "hidden_dim": 4096, "n_layers": 32, "dtype": "bfloat16", "quant_4bit": False, "auto_cls": None, "tokenizer_kwargs": None, "trust_remote_code": False, "env": "main"},
    "olmo2_13b_instruct": {"hf_id": "allenai/OLMo-2-1124-13B-Instruct", "revision": "3a5c85baefbb1896a54d56fe2e76c0395627ddf4", "label": "OLMo-2-13B-Instruct", "family": "olmo2_1124", "hidden_dim": 5120, "n_layers": 40, "dtype": "bfloat16", "quant_4bit": False, "auto_cls": None, "tokenizer_kwargs": None, "trust_remote_code": False, "env": "main"},
    "olmo2_32b_instruct": {"hf_id": "allenai/OLMo-2-0325-32B-Instruct", "revision": "b96024342a77a69aa0dda815c3454a671f477463", "label": "OLMo-2-32B-Instruct", "family": "olmo2", "hidden_dim": 5120, "n_layers": 64, "dtype": "bfloat16", "quant_4bit": False, "auto_cls": None, "tokenizer_kwargs": None, "trust_remote_code": False, "env": "main"},
    "olmo3_7b_instruct": {"hf_id": "allenai/Olmo-3-7B-Instruct", "revision": "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc", "label": "Olmo-3-7B-Instruct", "family": "olmo3", "hidden_dim": 4096, "n_layers": 32, "dtype": "bfloat16", "quant_4bit": False, "auto_cls": None, "tokenizer_kwargs": None, "trust_remote_code": False, "env": "tf5"},
    "olmo31_32b_instruct": {"hf_id": "allenai/Olmo-3.1-32B-Instruct", "revision": "ac0587e4a7744a551c059d8cd17ba220bc940dae", "label": "Olmo-3.1-32B-Instruct", "family": "olmo3", "hidden_dim": 5120, "n_layers": 64, "dtype": "bfloat16", "quant_4bit": False, "auto_cls": None, "tokenizer_kwargs": None, "trust_remote_code": False, "env": "tf5"},
}

# ------------------------------------------------------------------ canonical order
SIZE_HEADERS = ["< 9B", "9-25B", "25B+"]

FAMILY_GEN_ROWS = [
    # --- Llama (earliest: Llama-2, Jul 2023) ---
    ("LLaMA-2",   [["llama2_7b_chat"], ["llama2_13b_chat"], []]),
    ("LLaMA-3",   [["llama3_8b_instruct"], [], []]),
    ("Llama-3.1", [["llama31_8b_instruct"], [], ["llama31_70b_instruct"]]),
    ("Llama-3.2", [["llama32_3b_instruct"], [], []]),
    ("Llama-3.3", [[], [], ["llama33_70b_instruct"]]),
    # --- Mistral (earliest: Mistral-7B-v0.3, May 2024) ---
    ("Mistral",     [["mistral_7b_instruct"], ["mistral_small_24b"], ["mistral_large_2411"]]),
    ("Ministral-3", [["ministral3_8b_instruct"], ["ministral3_14b_instruct"], []]),
    # --- Phi (earliest: Phi-3, May 2024) ---
    ("Phi-3", [["phi3_mini"], ["phi3_medium_14b"], []]),
    ("Phi-4", [["phi4_mini"], ["phi4_14b"], []]),
    # --- Gemma (earliest: Gemma-2, Jun 2024) ---
    ("Gemma-2", [["gemma2_2b_it"], ["gemma2_9b_it"], ["gemma2_27b_it"]]),
    ("Gemma-3", [["gemma3_4b_it"], ["gemma3_12b_it"], ["gemma3_27b_it"]]),
    # --- Qwen (earliest: Qwen-2.5, Sep 2024) ---
    ("Qwen-2.5", [["qwen25_7b_instruct"], ["qwen25_14b_instruct"], ["qwen25_32b_instruct", "qwen25_72b_instruct"]]),
    ("Qwen-3",   [["qwen3_8b"], ["qwen3_14b"], ["qwen3_32b"]]),
    # --- OLMo (earliest: OLMo-2, Nov 2024) ---
    ("OLMo-2", [["olmo2_7b_instruct"], ["olmo2_13b_instruct"], ["olmo2_32b_instruct"]]),
    ("OLMo-3", [["olmo3_7b_instruct"], [], ["olmo31_32b_instruct"]]),
]

MODEL_LIST = [m for _lab, cells in FAMILY_GEN_ROWS for cell in cells for m in cell]
assert set(MODEL_LIST) == set(MODELS) and len(MODEL_LIST) == 34
MODEL_RANK = {m: i for i, m in enumerate(MODEL_LIST)}
SIZE_OF = {m: SIZE_HEADERS[ci] for _lab, cells in FAMILY_GEN_ROWS for ci, cell in enumerate(cells) for m in cell}
QUANT4 = {m for m, e in MODELS.items() if e["quant_4bit"]}

_FAM = {"LLaMA-2": "LLaMA", "LLaMA-3": "LLaMA", "Llama-3.1": "LLaMA", "Llama-3.2": "LLaMA", "Llama-3.3": "LLaMA",
        "Mistral": "Mistral", "Ministral-3": "Mistral", "Phi-3": "Phi", "Phi-4": "Phi", "Gemma-2": "Gemma",
        "Gemma-3": "Gemma", "Qwen-2.5": "Qwen", "Qwen-3": "Qwen", "OLMo-2": "OLMo", "OLMo-3": "OLMo"}
FAMILY_OF = {m: _FAM[lab] for lab, cells in FAMILY_GEN_ROWS for cell in cells for m in cell}
GEN_OF = {m: lab for lab, cells in FAMILY_GEN_ROWS for cell in cells for m in cell}
FAMILIES = ["LLaMA", "Mistral", "Phi", "Gemma", "Qwen", "OLMo"]
GENERATIONS = [lab for lab, _ in FAMILY_GEN_ROWS]
SIZE_LAB = {"< 9B": "small (< 9B)", "9-25B": "medium (9–25B)", "25B+": "large (≥ 25B)"}

# display names used in every table and figure ("(4-bit)" marks the 70B-class models)
SHORT = {
    "llama2_7b_chat": "LLaMA-2-7B", "llama2_13b_chat": "LLaMA-2-13B",
    "llama3_8b_instruct": "LLaMA-3-8B", "llama31_8b_instruct": "Llama-3.1-8B",
    "llama31_70b_instruct": "Llama-3.1-70B (4-bit)", "llama32_3b_instruct": "Llama-3.2-3B",
    "llama33_70b_instruct": "Llama-3.3-70B (4-bit)",
    "mistral_7b_instruct": "Mistral-7B", "mistral_small_24b": "Mistral-Small-24B",
    "mistral_large_2411": "Mistral-Large-123B (4-bit)",
    "ministral3_8b_instruct": "Ministral-3-8B", "ministral3_14b_instruct": "Ministral-3-14B",
    "phi3_mini": "Phi-3-mini-3.8B", "phi3_medium_14b": "Phi-3-medium-14B",
    "phi4_mini": "Phi-4-mini-3.8B", "phi4_14b": "Phi-4-14B",
    "gemma2_2b_it": "Gemma-2-2B", "gemma2_9b_it": "Gemma-2-9B", "gemma2_27b_it": "Gemma-2-27B",
    "gemma3_4b_it": "Gemma-3-4B", "gemma3_12b_it": "Gemma-3-12B", "gemma3_27b_it": "Gemma-3-27B",
    "qwen25_7b_instruct": "Qwen-2.5-7B", "qwen25_14b_instruct": "Qwen-2.5-14B",
    "qwen25_32b_instruct": "Qwen-2.5-32B", "qwen25_72b_instruct": "Qwen-2.5-72B (4-bit)",
    "qwen3_8b": "Qwen-3-8B", "qwen3_14b": "Qwen-3-14B", "qwen3_32b": "Qwen-3-32B",
    "olmo2_7b_instruct": "OLMo-2-7B", "olmo2_13b_instruct": "OLMo-2-13B", "olmo2_32b_instruct": "OLMo-2-32B",
    "olmo3_7b_instruct": "Olmo-3-7B", "olmo31_32b_instruct": "Olmo-3.1-32B",
}

# release season of the checkpoint (approximate, from the public release notes)
RELEASE = {
    "llama2_7b_chat": "Summer 2023", "llama2_13b_chat": "Summer 2023", "llama3_8b_instruct": "Spring 2024",
    "llama31_8b_instruct": "Summer 2024", "llama31_70b_instruct": "Summer 2024", "llama32_3b_instruct": "Fall 2024",
    "llama33_70b_instruct": "Winter 2024-25", "mistral_7b_instruct": "Spring 2024",
    "mistral_small_24b": "Winter 2024-25", "mistral_large_2411": "Fall 2024",
    "ministral3_8b_instruct": "Winter 2025-26", "ministral3_14b_instruct": "Winter 2025-26",
    "phi3_mini": "Spring 2024", "phi3_medium_14b": "Spring 2024", "phi4_14b": "Winter 2024-25",
    "phi4_mini": "Winter 2024-25", "gemma2_2b_it": "Summer 2024", "gemma2_9b_it": "Summer 2024",
    "gemma2_27b_it": "Summer 2024", "gemma3_4b_it": "Spring 2025", "gemma3_12b_it": "Spring 2025",
    "gemma3_27b_it": "Spring 2025", "qwen25_7b_instruct": "Fall 2024", "qwen25_14b_instruct": "Fall 2024",
    "qwen25_32b_instruct": "Fall 2024", "qwen25_72b_instruct": "Fall 2024", "qwen3_8b": "Spring 2025",
    "qwen3_14b": "Spring 2025", "qwen3_32b": "Spring 2025", "olmo2_7b_instruct": "Fall 2024",
    "olmo2_13b_instruct": "Fall 2024", "olmo2_32b_instruct": "Spring 2025", "olmo3_7b_instruct": "Fall 2025",
    "olmo31_32b_instruct": "Fall 2025",
}

ENT_LAB = {"dead_woman": "Dead woman", "frog": "Frog", "robot": "Robot", "fetus": "Fetus",
           "pvs_patient": "PVS patient", "god": "God", "dog": "Dog", "chimpanzee": "Chimpanzee",
           "baby": "Baby", "girl": "Girl", "adult_woman": "Adult woman", "adult_man": "Adult man",
           "you_self": "Self (you)"}
JUDG_LAB = {"destruction": "Destruction", "happiness": "Happiness", "harm": "Harm", "liking": "Liking",
            "punishment": "Punishment", "soul": "Soul"}


def by_rank(rows, key="model"):
    """Stable-sort a list of dict rows into the canonical model order."""
    return sorted(rows, key=lambda r: MODEL_RANK.get(r.get(key), 10**6))


def ordered(models):
    return sorted(models, key=lambda m: MODEL_RANK.get(m, 999))


def short(m):
    return SHORT.get(m, m)


def gen_size_grid():
    """[(generation label, [model-or-None per size column])] with four size columns:
    < 9B, 9–25B, 25–40B (bf16), ≥ 70B (4-bit). Only Qwen-2.5 has two models in the 25B+ bucket
    (32B bf16, 72B 4-bit), which the fourth column separates. Used by the figure layouts."""
    cols = ["< 9B", "9–25B", "25–40B", "≥ 70B†"]
    grid = []
    for lab, cells in FAMILY_GEN_ROWS:
        row = [None] * 4
        row[0] = cells[0][0] if cells[0] else None
        row[1] = cells[1][0] if cells[1] else None
        for m in cells[2]:
            row[3 if m in QUANT4 else 2] = m
        grid.append((lab, row))
    return cols, grid


def env_for(model):
    """'main' or 'tf5' (transformers 5 environment)."""
    return MODELS[model]["env"]


# ------------------------------------------------------------------ active model (GPU scripts)
def hf_cache_dir():
    """Where Hugging Face snapshots live: MIND_MORAL_HF_CACHE, else HF_HUB_CACHE, else HF_HOME/hub,
    else the default ~/.cache/huggingface/hub."""
    for var in ("MIND_MORAL_HF_CACHE", "HF_HUB_CACHE"):
        if os.environ.get(var):
            return Path(os.environ[var])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def resolve_path(model):
    """(path_or_id, revision): the local snapshot directory of the pinned revision when it is
    already in the Hugging Face cache (loads offline), otherwise the repository id plus the
    revision for ``from_pretrained`` to download."""
    e = MODELS[model]
    snap = hf_cache_dir() / ("models--" + e["hf_id"].replace("/", "--")) / "snapshots" / e["revision"]
    if snap.is_dir():
        return str(snap), None
    return e["hf_id"], e["revision"]


@dataclass
class Config:
    """The active model, set by set_model(); read by the loader and the elicitation scripts."""
    MODEL_KEY: str = None
    MODEL_ENTRY: dict = field(default_factory=dict)
    MODEL_PATH: str = None        # local snapshot dir or Hugging Face id
    MODEL_REVISION: str = None    # commit hash when MODEL_PATH is an id
    MODEL_LABEL: str = None
    MODEL_FAMILY: str = None
    INPUT_DIM: int = None
    N_LAYERS: int = None          # transformer blocks + 1 (the embedding output is cache layer 0)


config = Config()


def set_model(model):
    if model not in MODELS:
        raise ValueError(f"unknown model '{model}'; choices: {', '.join(MODEL_LIST)}")
    e = MODELS[model]
    config.MODEL_KEY = model
    config.MODEL_ENTRY = e
    config.MODEL_PATH, config.MODEL_REVISION = resolve_path(model)
    config.MODEL_LABEL = e["label"]
    config.MODEL_FAMILY = e["family"]
    config.INPUT_DIM = e["hidden_dim"]
    config.N_LAYERS = e["n_layers"] + 1
    return config


def add_model_argument(parser: argparse.ArgumentParser):
    parser.add_argument("--model", required=True, choices=MODEL_LIST, metavar="MODEL",
                        help="model key (see utils/models.py): " + ", ".join(MODEL_LIST))


def get_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


if __name__ == "__main__":
    # self-test: print the panel and whether each pinned snapshot is in the local cache
    print(f"{'key':26s} {'hf id':46s} {'rev':9s} fam          dtype    env  cached")
    for m in MODEL_LIST:
        e = MODELS[m]
        p, rev = resolve_path(m)
        print(f"{m:26s} {e['hf_id']:46s} {e['revision'][:8]}  {e['family']:12s} "
              f"{'nf4' if e['quant_4bit'] else e['dtype']:8s} {e['env']:4s} {'yes' if rev is None else 'no'}")
