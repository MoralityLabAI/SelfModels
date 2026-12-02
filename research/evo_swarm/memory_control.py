"""Post-confirmation control for the location of witness memory. Fresh roots only."""
import json
from pathlib import Path

from grouped import evaluate, make_world, root_id

weights = json.loads((Path(__file__).parent / "receipts/grouped-frozen.json").read_text())["arms"]["cooperative"]
always_request = [[[True]*3 for _ in range(2)] for _ in range(2)]
rows = []
for shift in (False, True):
    differences = 0
    for i in range(256):
        w = make_world(1024, root_id(7100000, 1024, shift, i), shift)
        standard, (_, _, _, expected) = evaluate(weights, w, trace=True)
        control, (_, _, _, actual) = evaluate(weights, w, student=always_request, trace=True)
        differences += int(standard != control or (expected != actual).any())
    rows.append(dict(shifted=shift, episodes=256, trace_differences=differences))
    if differences:
        raise ValueError("host-memory equivalence failed")
print(json.dumps(rows, indent=2))
