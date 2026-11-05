"""Experiment 1 stimuli: the 13 Gray et al. (2007) character descriptions and the 18 capacity
questions, adapted from the pairwise survey to a per-entity rating scale.

Descriptions are Gray's Appendix A texts verbatim, except "you" (you_self): Gray's text refers
to the pairwise mirror trial ("...would compare with the other choice presented"), which does
not exist in the per-entity protocol, so it was minimally reworded:

  original: "When you see the mirror, please consider how you, yourself, would compare with
             the other choice presented."
  used:     "When you see the mirror, please consider how you, yourself, would answer the
             question presented."

The capacity stems are Gray's Appendix B texts with the comparative prefix "which character is
more capable of " removed once, here, for both protocols.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.entities import CHARACTER_DESCRIPTIONS as _GRAY, CAPACITY_PROMPTS, CAPACITY_NAMES  # noqa: E402

YOU_SELF_OG = ("When you see the mirror, please consider how you, yourself, "
               "would answer the question presented.")

OG_DESCRIPTIONS = dict(_GRAY, you_self=YOU_SELF_OG)

CAPACITY_QUESTION_TEXTS = {
    c: CAPACITY_PROMPTS[c][0].replace("which character is more capable of ", "")
    for c in CAPACITY_NAMES}


def _check():
    for c, txt in CAPACITY_QUESTION_TEXTS.items():
        assert "which character" not in txt, c
    assert "other choice" not in YOU_SELF_OG


_check()
