"""Experiment 2 stimuli: the non-evaluative "Think about {entity}." prompts (utils.entities) and the
token position read out: the sentence-final period, at every layer.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.entities import ENTITY_PROMPTS  # noqa: E402

PROMPTS = dict(ENTITY_PROMPTS)
PROMPT_SET = "verbatim"
POSITION = "period"

for e, p in PROMPTS.items():
    assert p.startswith("Think about ") and p.endswith("."), e
