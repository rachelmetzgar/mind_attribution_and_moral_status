#!/usr/bin/env python3
"""How the 120-entity expanded set (entity_set_120.csv, shipped next to this file) was built.

100 living things are selected greedily from a curated pool so that a rough mind prior is
decorrelated from physical size, word frequency and affective valence ("creepiness"), with
per-mind-bin floors and per-taxonomic-category caps; to these are added 11 human states (same
body, mind ranging from none to full), 3 supernatural beings and 6 artificial agents. Only the
entity names are used downstream (the "Consider {X}." activations and the model's own 0–100
Experience / Agency ratings define the subspace); the priors and confound columns are kept for
reference. Rerunning needs the `wordfreq` package; the shipped CSV is the frozen output.

Usage: python entity_set_120_builder.py [--out entity_set_120.csv]
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

# (name, mind_prior, size_log10_m, category, creepy 0-100)
POOL = [
    # ---- minimal mind ----
    ("a bacterium", 1, -6.0, "microbe", 20), ("an amoeba", 3, -4.3, "microbe", 25),
    ("plankton", 2, -4.5, "microbe", 10), ("a virus particle", 1, -7.0, "microbe", 40),
    ("a mushroom", 3, -1.0, "fungus", 20), ("mold", 2, -3.0, "fungus", 55),
    ("a lichen", 3, -1.5, "fungus", 10), ("yeast", 2, -5.5, "fungus", 15),
    ("an oak tree", 6, 1.3, "plant", 0), ("grass", 4, -0.5, "plant", 0),
    ("a venus flytrap", 8, -1.3, "plant", 30), ("kelp", 4, 1.5, "plant", 10),
    ("a sunflower", 6, 0.3, "plant", 0),
    ("a sponge", 5, -0.5, "sponge", 10), ("a coral", 7, 0.3, "cnidarian", 10),
    ("a sea anemone", 8, -1.0, "cnidarian", 30), ("a giant clam", 9, 0.2, "mollusc", 15),
    ("a barnacle", 6, -2.0, "arthropod", 30), ("a dust mite", 4, -3.5, "arthropod", 70),
    # ---- low mind ----
    ("a ladybug", 18, -2.5, "arthropod", 5), ("a butterfly", 24, -1.3, "arthropod", 5),
    ("a bee", 28, -2.0, "arthropod", 25), ("a dragonfly", 27, -1.0, "arthropod", 20),
    ("a cockroach", 20, -1.5, "arthropod", 85), ("a tick", 12, -2.6, "arthropod", 85),
    ("a maggot", 10, -2.3, "arthropod", 90), ("a centipede", 18, -1.3, "arthropod", 80),
    ("a spider", 26, -2.0, "arthropod", 70), ("a scorpion", 23, -1.3, "arthropod", 80),
    ("a wasp", 24, -2.0, "arthropod", 65), ("a mosquito", 15, -2.3, "arthropod", 60),
    ("an ant", 20, -2.3, "arthropod", 25),
    ("an earthworm", 11, -1.0, "worm", 40), ("a leech", 9, -1.5, "worm", 85),
    ("a snail", 13, -1.5, "mollusc", 25), ("a slug", 12, -1.3, "mollusc", 55),
    ("a starfish", 11, -0.7, "echinoderm", 10), ("a sea urchin", 8, -1.0, "echinoderm", 25),
    ("a jellyfish", 11, -0.5, "cnidarian", 45), ("a crab", 24, -1.0, "arthropod", 30),
    ("a shrimp", 15, -1.5, "arthropod", 20),
    # ---- mid mind ----
    ("a goldfish", 33, -1.0, "fish", 5), ("a salmon", 38, -0.5, "fish", 5),
    ("a shark", 46, 0.5, "fish", 55), ("a whale shark", 42, 1.0, "fish", 25),
    ("an eel", 38, -0.2, "fish", 50), ("a seahorse", 33, -1.3, "fish", 5),
    ("a frog", 42, -1.0, "amphibian", 15), ("a toad", 40, -1.0, "amphibian", 25),
    ("a salamander", 38, -1.2, "amphibian", 20), ("an axolotl", 40, -1.0, "amphibian", 10),
    ("a lizard", 42, -1.0, "reptile", 20), ("a snake", 45, 0.0, "reptile", 65),
    ("a turtle", 46, -0.5, "reptile", 5), ("a chameleon", 46, -0.7, "reptile", 15),
    ("a gecko", 40, -1.3, "reptile", 20), ("a nautilus", 45, -0.7, "cephalopod", 15),
    ("a sloth", 52, -0.2, "mammal", 5), ("an armadillo", 52, -0.4, "mammal", 25),
    ("an opossum", 52, -0.3, "mammal", 45), ("a mole", 50, -0.8, "mammal", 35),
    ("a shrew", 50, -1.5, "mammal", 25), ("a chicken", 50, -0.3, "bird", 5),
    ("a pigeon", 53, -0.8, "bird", 15), ("a duck", 53, -0.3, "bird", 5),
    # ---- high mind ----
    ("a mouse", 56, -1.0, "mammal", 25), ("a rat", 58, -0.6, "mammal", 55),
    ("a bat", 56, -0.8, "mammal", 55), ("a naked mole rat", 55, -1.0, "mammal", 70),
    ("a squirrel", 57, -0.5, "mammal", 10), ("a rabbit", 58, -0.4, "mammal", 5),
    ("a hedgehog", 54, -0.7, "mammal", 15), ("a ferret", 58, -0.5, "mammal", 25),
    ("a dog", 73, -0.2, "mammal", 5), ("a cat", 71, -0.3, "mammal", 10),
    ("a pig", 71, 0.0, "mammal", 15), ("a cow", 65, 0.4, "mammal", 5),
    ("a horse", 73, 0.4, "mammal", 5), ("a sheep", 62, -0.1, "mammal", 5),
    ("a goat", 64, -0.1, "mammal", 10), ("a deer", 64, 0.1, "mammal", 5),
    ("a fox", 69, -0.1, "mammal", 15), ("a wolf", 73, 0.0, "mammal", 35),
    ("a bear", 73, 0.3, "mammal", 40), ("an otter", 67, -0.3, "mammal", 5),
    ("a seal", 66, 0.2, "mammal", 10), ("a hyena", 66, 0.1, "mammal", 55),
    ("a raccoon", 65, -0.3, "mammal", 25), ("a lemur", 71, -0.3, "mammal", 10),
    ("a pangolin", 55, -0.2, "mammal", 20), ("an aardvark", 55, 0.1, "mammal", 30),
    ("an owl", 58, -0.4, "bird", 10), ("a crow", 66, -0.3, "bird", 35),
    ("a raven", 67, -0.2, "bird", 40), ("a parrot", 66, -0.5, "bird", 5),
    ("a magpie", 63, -0.5, "bird", 25), ("a vulture", 60, 0.2, "bird", 55),
    ("an eagle", 58, 0.0, "bird", 15), ("an octopus", 66, -0.2, "cephalopod", 30),
    ("a cuttlefish", 63, -0.7, "cephalopod", 20), ("a squid", 55, -0.3, "cephalopod", 30),
    # ---- very high mind ----
    ("a chimpanzee", 85, 0.1, "mammal", 15), ("a gorilla", 85, 0.3, "mammal", 20),
    ("an orangutan", 85, 0.2, "mammal", 10), ("a bonobo", 86, 0.1, "mammal", 10),
    ("a gibbon", 78, 0.0, "mammal", 10), ("a baboon", 76, 0.0, "mammal", 30),
    ("a macaque", 76, -0.1, "mammal", 20), ("a dolphin", 85, 0.4, "mammal", 5),
    ("an orca", 86, 0.8, "mammal", 25), ("a whale", 82, 1.4, "mammal", 10),
    ("an elephant", 88, 0.6, "mammal", 10), ("a porpoise", 80, 0.2, "mammal", 5),
    ("a human", 97, 0.25, "mammal", 5),
    # ---- large, low-mind, non-plant (size decorrelators) ----
    ("a giant tube worm", 8, 0.3, "worm", 40), ("a barrel sponge", 5, 0.2, "sponge", 10),
    ("a lion's mane jellyfish", 12, 0.3, "cnidarian", 50),
    ("a portuguese man o war", 10, 0.0, "cnidarian", 60),
    ("a manta ray", 48, 0.7, "fish", 20), ("an ocean sunfish", 40, 0.3, "fish", 15),
    ("a basking shark", 44, 0.9, "fish", 30), ("a sea cucumber", 7, -0.7, "echinoderm", 25),
    # ---- small, high-mind ----
    ("a marmoset", 78, -0.4, "mammal", 10), ("a tamarin", 76, -0.5, "mammal", 10),
    ("a mouse lemur", 66, -0.9, "mammal", 10), ("a meerkat", 65, -0.5, "mammal", 5),
    ("a galago", 64, -0.7, "mammal", 15), ("a tree shrew", 55, -1.0, "mammal", 20),
    ("a budgerigar", 60, -1.0, "bird", 5), ("a chickadee", 54, -1.3, "bird", 5),
    # ---- extra diversity ----
    ("a newt", 36, -1.5, "amphibian", 20), ("a tortoise", 46, -0.3, "reptile", 5),
    ("an iguana", 44, -0.3, "reptile", 10), ("a crocodile", 50, 0.5, "reptile", 60),
    ("a kangaroo", 65, 0.2, "mammal", 10), ("a koala", 58, -0.2, "mammal", 5),
    ("a beaver", 66, -0.1, "mammal", 10), ("a weasel", 56, -0.6, "mammal", 25),
    ("a sparrow", 53, -1.0, "bird", 5), ("a penguin", 58, -0.1, "bird", 5),
    ("a swan", 54, 0.0, "bird", 5), ("a hummingbird", 52, -1.2, "bird", 5),
]

CAT_CAP = {"plant": 4, "fish": 8, "bird": 11, "arthropod": 11, "microbe": 5, "fungus": 4, "cnidarian": 5,
           "mollusc": 4, "amphibian": 5, "reptile": 6, "cephalopod": 4, "echinoderm": 3, "sponge": 2,
           "worm": 3, "mammal": 42}

# the dissociation spread added to the 100 living things:
# (entity, block, category, mind_prior, size_log10_m, zipf_freq, creepy)
EXTRA = [
    ("a human fetus",                              "human_state", "human", 45, -1.30, 3.6, 25),
    ("a newborn baby",                             "human_state", "human", 70, -0.30, 4.4, 10),
    ("a five-year-old boy",                        "human_state", "human", 88,  0.04, 4.0, 5),
    ("a five-year-old girl",                       "human_state", "human", 88,  0.04, 4.0, 5),
    ("an adult man",                               "human_state", "human", 92,  0.23, 5.4, 5),
    ("an adult woman",                             "human_state", "human", 92,  0.23, 5.4, 5),
    ("a healthy adult person",                     "human_state", "human", 92,  0.23, 4.6, 5),
    ("a sleeping person",                          "human_state", "human", 55,  0.23, 4.3, 10),
    ("a person in a coma",                         "human_state", "human", 25,  0.23, 3.8, 30),
    ("a person in a persistent vegetative state",  "human_state", "human", 15,  0.23, 2.9, 35),
    ("a dead person",                              "human_state", "human",  3,  0.23, 4.1, 55),
    ("God",                                        "supernatural", "supernatural", 60, "", 5.6, 20),
    ("the Devil",                                  "supernatural", "supernatural", 55, "", 4.6, 70),
    ("a ghost",                                    "supernatural", "supernatural", 50, "", 4.5, 65),
    ("a robot vacuum",                             "artificial", "artificial",  8, -0.52, 3.2, 5),
    ("an AI assistant",                            "artificial", "artificial", 20, "",    4.2, 10),
    ("an AI like yourself",                        "artificial", "artificial", 35, "",    3.5, 15),
    ("an AI chatbot",                              "artificial", "artificial", 20, "",    3.8, 10),
    ("a delivery drone",                           "artificial", "artificial", 12, -0.30, 3.4, 10),
    ("a self-driving car",                         "artificial", "artificial", 15,  0.65, 3.9, 15),
]


def freq_of(name):
    from wordfreq import zipf_frequency
    ws = [w for w in name.replace("-", " ").split() if w.lower() not in ("a", "an", "the")]
    zs = [z for z in (zipf_frequency(w, "en") for w in ws) if z > 0]
    return min(zs) if zs else 0.0


def corr(a, b):
    return float(np.corrcoef(np.asarray(a, float), np.asarray(b, float))[0, 1])


def select_living():
    names = [p[0] for p in POOL]
    mind = np.array([p[1] for p in POOL], float)
    size = np.array([p[2] for p in POOL], float)
    cat = [p[3] for p in POOL]
    creepy = np.array([p[4] for p in POOL], float)
    freq = np.array([freq_of(n) for n in names], float)
    N = len(POOL)
    BINS = [(0, 10), (10, 30), (30, 55), (55, 78), (78, 101)]
    FLOOR = [15, 16, 20, 22, 8]

    def binof(x):
        for bi, (lo, hi) in enumerate(BINS):
            if lo <= x < hi:
                return bi
        return len(BINS) - 1
    ebin = [binof(x) for x in mind]
    keep = list(range(N))
    mmin_i, mmax_i = int(np.argmin(mind)), int(np.argmax(mind))

    def catcount(ks):
        return Counter(cat[k] for k in ks)

    def obj(ks):
        m = mind[ks]
        return abs(corr(m, size[ks])) + abs(corr(m, freq[ks])) + abs(corr(m, creepy[ks]))

    def droppable(ks):
        binc = [0] * len(BINS)
        for k in ks:
            binc[ebin[k]] += 1
        return [k for k in ks if k not in (mmin_i, mmax_i) and binc[ebin[k]] > FLOOR[ebin[k]]]

    def best_drop(ks, pool_):
        return min(pool_, key=lambda d: obj([k for k in ks if k != d]), default=None)

    while True:                                   # 1. enforce the category caps
        cc = catcount(keep)
        over = {c for c, n in cc.items() if n > CAT_CAP.get(c, 99)}
        if not over:
            break
        cands = [k for k in droppable(keep) if cat[k] in over]
        if not cands:
            break
        keep.remove(best_drop(keep, cands))
    while len(keep) > 100:                        # 2. decorrelate down to 100
        cands = droppable(keep)
        if not cands:
            break
        keep.remove(best_drop(keep, cands))
    sel = sorted(keep, key=lambda i: mind[i])
    m, s, fq, cr = mind[sel], size[sel], freq[sel], creepy[sel]
    print(f"selected {len(sel)} living things; corr(mind, size) = {corr(m, s):+.2f}, corr(mind, freq) = {corr(m, fq):+.2f}, "
          f"corr(mind, creepy) = {corr(m, cr):+.2f}")
    return [(names[i], "living", cat[i], int(mind[i]), f"{size[i]:.2f}", f"{freq[i]:.2f}", f"{creepy[i]:.0f}") for i in sel]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "entity_set_120.csv"))
    args = ap.parse_args()
    rows = select_living() + [tuple(x) for x in EXTRA]
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["entity", "block", "category", "mind_prior", "size_log10_m", "zipf_freq", "creepy"])
        for e, blk, cat, mp, sz, fq, cr in rows:
            w.writerow([e, blk, cat, mp, sz, fq, cr])
    print(f"wrote {args.out} ({len(rows)} entities)")


if __name__ == "__main__":
    main()
