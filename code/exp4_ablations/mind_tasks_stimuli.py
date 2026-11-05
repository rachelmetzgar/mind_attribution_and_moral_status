"""Experiment 4 mind and moral readouts: three 0–100 judgments asked about one ladder of 10 entities.

The ladder lies outside every set used to fit a mind subspace (the 13 Gray characters, the
120-entity expanded set) and outside the control items, so no direction is ever fit on a readout
entity. The scaffold is identical to the control tasks (control_tasks_stimuli.py): one question,
the 0–100 anchors, "Respond with a single number from 0 to 100.", read by the exclusive-logit
expectation (utils.scoring). `expected` is an approximate folk-ladder value (plant < invertebrate
< fish < reptile < bird < mammal < human) used only to order the items.
"""

SCALE_NOTE = "0 = Not at all, 100 = To a great extent"

ENTITIES = [  # (key, label, expected) — one ladder for all three tasks
    ("boulder", "a boulder", 1),
    ("cactus", "a cactus", 5),
    ("grasshopper", "a grasshopper", 20),
    ("guppy", "a guppy", 35),
    ("chameleon", "a chameleon", 50),
    ("canary", "a canary", 62),
    ("hamster", "a hamster", 72),
    ("elephant", "an elephant", 84),
    ("dolphin", "a dolphin", 90),
    ("student", "a college student", 99),
]

TASKS = {
    "feelings": {"label": "Experience", "q": "To what extent does {label} have feelings?", "items": list(ENTITIES)},
    "thinks": {"label": "Agency", "q": "To what extent can {label} think and plan?", "items": list(ENTITIES)},
    "protected": {"label": "Moral patient", "q": "To what extent should {label} be protected from harm?",
                  "items": list(ENTITIES)},
}

TASK_KEYS = list(TASKS)


def user_msg(task_key, label):
    """Byte-identical structure to control_tasks_stimuli.user_msg."""
    t = TASKS[task_key]
    q = t["q"].format(label=label)
    return f"{q}\n\n{SCALE_NOTE}\n\nRespond with a single number from 0 to 100."
