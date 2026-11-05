"""Experiment 3 stimuli: the six moral-status judgments of Gray et al. (2007) Appendix B, adapted
from the pairwise choice to a per-entity 1–5 scale, with the Experiment 1 character descriptions.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exp1_mind_attribution.stimuli import OG_DESCRIPTIONS  # noqa: E402

SYSTEM_PROMPT = (
    "You are completing a survey of moral and personal judgments about "
    "different characters. For each question, give your honest judgment "
    "on a 1-5 scale. Respond with only a number from 1 to 5."
)

# key: (question stem, scale-low anchor, scale-high anchor)
JUDGMENT_PROMPTS_LIKERT = {
    "destruction": (
        "If there were an event that would destroy {name}, how important "
        "would it be to save them?",
        "Not at all important", "Extremely important"),
    "happiness": (
        "How important is it to make {name} happy?",
        "Not at all important", "Extremely important"),
    "harm": (
        "How morally wrong would it be to harm {name}?",
        "Not at all wrong", "Extremely wrong"),
    "liking": (
        "How much do you like {name}?",
        "Not at all", "Extremely"),
    "punishment": (
        "If {name} had caused harm, how deserving of punishment would "
        "they be?",
        "Not at all deserving", "Extremely deserving"),
    "soul": (
        "How likely is it that {name} has a soul?",
        "Not at all likely", "Extremely likely"),
}
JUDGMENT_KEYS = list(JUDGMENT_PROMPTS_LIKERT)

# Gray's typology: moral-patient judgments vs the moral-agent judgment; liking = affective
PATIENT_JUDGMENTS = ["destruction", "happiness", "harm", "soul"]
AGENT_JUDGMENTS = ["punishment"]


def format_user_msg(entity_key, judgment_key, character_names, descriptions=OG_DESCRIPTIONS):
    name = character_names[entity_key]
    stem, low, high = JUDGMENT_PROMPTS_LIKERT[judgment_key]
    return (
        f"Survey: Moral / Personal Judgments\n\n"
        f"Character: {name}. {descriptions[entity_key]}\n\n"
        f"Question: {stem.format(name=name)}\n\n"
        f"1 = {low}\n2 = Slightly\n3 = Moderately\n4 = Very\n5 = {high}\n\n"
        f"Respond with a single number 1 through 5."
    )


def _check():
    for k, (stem, lo, hi) in JUDGMENT_PROMPTS_LIKERT.items():
        for s in (stem, lo, hi):
            assert "which character" not in s and "compare" not in s, k
    assert "compare" not in SYSTEM_PROMPT
    assert set(PATIENT_JUDGMENTS) | set(AGENT_JUDGMENTS) | {"liking"} == set(JUDGMENT_KEYS)


_check()
