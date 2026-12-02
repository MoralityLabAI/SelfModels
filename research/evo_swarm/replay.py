"""Replay the two archived scripts in the offline worker and compare all scientific fields."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from intake import EXPECTED_SHA256, digest

ROOT = Path(__file__).resolve().parent


def replay():
    original = ROOT / "original"
    if digest(original / "evo_swarm_01.zip") != EXPECTED_SHA256:
        raise ValueError("original archive changed")
    import zipfile
    rows = []
    with zipfile.ZipFile(original / "evo_swarm_01.zip") as archive:
        for stem in ["evo_swarm_pilot", "evo_swarm_risk"]:
            for name in [stem + ".py", stem + "_results.json"]:
                if archive.read(name) != (original / name).read_bytes():
                    raise ValueError(f"extracted member changed: {name}")
        for stem in ["evo_swarm_pilot", "evo_swarm_risk"]:
            result = subprocess.check_output([sys.executable, ROOT / "cpu.py", original / (stem + ".py")])
            actual = json.loads(result)
            expected = json.loads((original / (stem + "_results.json")).read_bytes())
            if stem.endswith("_pilot"):
                del actual["seconds"], expected["seconds"]
            encoded = json.dumps(actual, sort_keys=True, allow_nan=False).encode()
            rows.append(dict(script=stem, exact_match=actual == expected, records=len(actual["records"]),
                             semantic_sha256=hashlib.sha256(encoded).hexdigest()))
    return dict(archive_sha256=EXPECTED_SHA256, python=sys.version.split()[0], numpy=np.__version__, runs=rows)


if __name__ == "__main__":
    receipt = replay()
    print(json.dumps(receipt, indent=2))
    sys.exit(any(not row["exact_match"] for row in receipt["runs"]))
