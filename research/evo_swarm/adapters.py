"""Discrete cooperative selection from a frozen library of specialist input adapters."""
import itertools
import json
from pathlib import Path

import numpy as np

from grouped import objective, summarize, worlds

BANK = [[0, 0, 0], [0, -1, 0], [0, 0, 1], [0, -1, 1], [1, -1, 1], [-1, -1, 1]]


def weights(pair):
    return BANK[pair[0]] + BANK[pair[1]]


def fit():
    panel = worlds(5100000, [32, 128], 16)
    pairs = list(itertools.product(range(len(BANK)), repeat=2))
    def choose(pool):
        return max(pool, key=lambda pair: objective(weights(pair), panel))
    role0, _ = choose([(i, 0) for i in range(6)])
    coop = choose([(role0, i) for i in range(6)])
    rng = np.random.default_rng(1)
    random = choose([pairs[i] for i in rng.choice(len(pairs), 12, replace=False)])
    oracle = choose(pairs)
    arms = dict(cooperative=coop, random=random, exhaustive=oracle, blind=(0, 0))
    return dict(arms=arms, training={k: objective(weights(v), panel) for k, v in arms.items()},
                search_budget={"cooperative": 12, "random": 12, "exhaustive": 36})


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 1:
        result = fit()
    else:
        frozen = json.loads(Path(sys.argv[1]).read_text())
        result = [dict(arm=arm, **summarize(weights(pair), 1024, shift, 6100000, 256))
                  for arm, pair in frozen["arms"].items() for shift in (False, True)]
    print(json.dumps(result, indent=2))
