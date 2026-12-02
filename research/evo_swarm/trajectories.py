"""Stream training episode actions. Independent DataGoblin replay owns all labels."""
import json
import sys
from pathlib import Path

from grouped import evaluate, make_world, root_id


def export(frozen):
    weights = json.loads(frozen.read_bytes())["arms"]["cooperative"]
    for n in (32, 128):
        for shift in (False, True):
            for episode in range(128):
                root = root_id(1000000, n, shift, episode)
                w = make_world(n, root, shift)
                _, stages = evaluate(weights, w, trace=True)
                print(json.dumps(dict(root=root, split="train", n=n, shifted=shift,
                                      stages=[a.tolist() for a in stages]), separators=(",", ":")))


if __name__ == "__main__":
    export(Path(sys.argv[1]))
