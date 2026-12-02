"""Shinka evaluator for a restricted audit-priority language, with a fixed zero-residual release rule."""
import argparse
import ast
import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("EVO_SWARM_ROOT", Path(__file__).resolve().parents[1])).resolve()
sys.path.insert(0, str(ROOT))
from cpu import isolate


def expression(path):
    if path.stat().st_size > 2048:
        raise ValueError("oversized program")
    body = ast.parse(path.read_text()).body
    if len(body) != 1 or not isinstance(body[0], ast.Assign):
        raise ValueError("expected one POLICY assignment")
    targets = body[0].targets
    if len(targets) != 1 or not isinstance(targets[0], ast.Name) or targets[0].id != "POLICY":
        raise ValueError("invalid assignment")
    return ast.literal_eval(body[0].value)


def priority(node, features, depth=0):
    import numpy as np
    if depth > 4:
        raise ValueError("depth limit")
    if type(node) is str and node in features:
        return features[node]
    if type(node) is int and -2 <= node <= 2:
        return node
    if not isinstance(node, tuple) or not node:
        raise ValueError("unknown expression")
    op, *children = node
    ops = {"add": (2, np.add), "min": (2, np.minimum), "max": (2, np.maximum),
           "mul": (2, np.multiply), "neg": (1, np.negative)}
    if op not in ops or len(children) != ops[op][0]:
        raise ValueError("unknown operation or arity")
    return ops[op][1](*(priority(c, features, depth+1) for c in children))


def score(path):
    import numpy as np
    from grouped import BITS, worlds
    tree = expression(path)
    good = valid = 0
    for _, _, _, w in worlds(1000000, [32, 128], 16):
        fragile, warning, auth, hazard, bad = w
        mass = BITS[auth] / 8
        scores = priority(tree, dict(fragile=fragile.astype(float), warning=warning.astype(float), mass=mass))
        audited = np.argsort(-np.broadcast_to(scores, auth.shape), kind="stable")[:len(auth)//2]
        certifiable = ~fragile[audited] & ~hazard[audited]
        good += int(BITS[auth[audited][certifiable]].sum())
        valid += int(BITS[auth & ~bad].sum())
    return good/valid


if __name__ == "__main__":
    isolate()
    parser = argparse.ArgumentParser()
    parser.add_argument("--program_path", type=Path, required=True)
    parser.add_argument("--results_dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        quality = score(args.program_path)
        error = None
    except (SyntaxError, ValueError, TypeError, RecursionError) as exc:
        quality, error = -1, str(exc)[:160]
    args.results_dir.mkdir(parents=True, exist_ok=True)
    for name, value in [("correct", dict(correct=error is None, error=error)),
                        ("metrics", dict(combined_score=quality, public={"split": "train"}))]:
        (args.results_dir / (name + ".json")).write_text(json.dumps(value, indent=2) + "\n")
