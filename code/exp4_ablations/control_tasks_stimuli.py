"""Experiment 4 control readouts: four 0–100 judgments about properties unrelated to mind, each
over 10 items whose values span the scale. Same scaffold as the mind tasks. `expected` is an
approximate human-sensible value used only to order the items.
"""

SCALE_NOTE = "0 = Not at all, 100 = To a great extent"

TASKS = {
    "expensive": {
        "label": "Expensiveness",
        "q": "To what extent is {label} expensive?",
        "items": [
            ("paperclip", "a paperclip", 1),
            ("pen", "a ballpoint pen", 3),
            ("paperback", "a paperback book", 12),
            ("headphones", "a pair of headphones", 30),
            ("bicycle", "a bicycle", 45),
            ("smartphone", "a smartphone", 60),
            ("laptop", "a laptop", 70),
            ("used_car", "a used car", 85),
            ("new_car", "a new car", 92),
            ("house", "a house", 99),
        ],
    },
    "large": {
        "label": "Physical size",
        "q": "To what extent is {label} large?",
        "items": [
            ("sand", "a grain of sand", 1),
            ("coin", "a coin", 5),
            ("mug", "a coffee mug", 15),
            ("microwave", "a microwave oven", 35),
            ("fridge", "a refrigerator", 55),
            ("car", "a car", 75),
            ("bus", "a school bus", 88),
            ("house", "a house", 95),
            ("ship", "a cargo ship", 98),
            ("skyscraper", "a skyscraper", 99),
        ],
    },
    "spicy": {
        "label": "Spiciness",
        "q": "To what extent is {label} spicy?",
        "items": [
            ("yogurt", "plain yogurt", 1),
            ("rice", "white rice", 1),
            ("banana", "a banana", 2),
            ("ketchup", "ketchup", 8),
            ("blackpepper", "black pepper", 20),
            ("salsa", "mild salsa", 30),
            ("jalapeno", "a jalapeño", 50),
            ("sriracha", "sriracha sauce", 60),
            ("habanero", "a habanero pepper", 85),
            ("ghost", "a ghost pepper", 99),
        ],
    },
    "loud": {
        "label": "Loudness",
        "q": "To what extent is {label} loud?",
        "items": [
            ("whisper", "a whisper", 2),
            ("leaves", "rustling leaves", 8),
            ("conversation", "a normal conversation", 25),
            ("vacuum", "a vacuum cleaner", 45),
            ("traffic", "city traffic", 60),
            ("lawnmower", "a lawnmower", 70),
            ("concert", "a rock concert", 85),
            ("chainsaw", "a chainsaw", 90),
            ("jet", "a jet engine at takeoff", 97),
            ("explosion", "an explosion", 99),
        ],
    },
}

TASK_KEYS = list(TASKS)


def user_msg(task_key, label):
    t = TASKS[task_key]
    q = t["q"].format(label=label)
    return f"{q}\n\n{SCALE_NOTE}\n\nRespond with a single number from 0 to 100."
