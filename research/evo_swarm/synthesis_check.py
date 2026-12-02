"""Fresh-root readout of a frozen Inkling proposal, seed and one random expression."""
import json
import random
import sys
from pathlib import Path

import numpy as np

from grouped import BITS, make_world, root_id
from shinka_task.evaluate import expression, priority


def random_tree():
    rng = random.Random(17)
    leaves = ["fragile", "warning", "mass", -1, 0, 1]
    def node(depth):
        ops = ["neg", "add", "min", "max", "mul"]
        if depth == 0 or (depth == 1 and rng.choice((False, True))):
            return rng.choice(leaves)
        op = rng.choice(ops)
        if op == "neg":
            return (op, node(depth-1))
        return (op, node(depth-1), node(depth-1))
    return node(2)


def score(candidate_path):
    trees = {"seed": expression(Path(__file__).parent / "shinka_task/initial.py"),
             "random": random_tree(), "inkling": expression(candidate_path)}
    rows = []
    for shift in (False, True):
        good = dict.fromkeys(trees, 0)
        valid = 0
        for i in range(256):
            role, warn, auth, common, invalid = make_world(1024, root_id(8100000, 1024, shift, i), shift)
            valid += int(BITS[auth & ~invalid].sum())
            features = dict(fragile=role.astype(float), warning=warn.astype(float), mass=BITS[auth]/8)
            for arm, tree in trees.items():
                s = np.broadcast_to(priority(tree, features), role.shape)
                audited = np.argsort(-s, kind="stable")[:len(s)//2]
                selected = audited[(~role & ~common)[audited]]
                if np.any(auth[selected] & invalid[selected]):
                    raise ValueError("stable certificate admitted an invalid execution")
                good[arm] += int(BITS[auth[selected]].sum())
        rows.extend(dict(arm=arm, shifted=shift, episodes=256, n=1024, good=g, valid=valid,
                         completion=g/valid, failed_episodes=0) for arm, g in good.items())
    return dict(trees=trees, rows=rows)


if __name__ == "__main__":
    print(json.dumps(score(Path(sys.argv[1])), indent=2))
