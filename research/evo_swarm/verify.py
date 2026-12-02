"""Rebuild registered results into a fresh directory and check the published receipts."""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RECEIPTS = ROOT / "receipts"


def compare(name, actual):
    expected = json.loads((RECEIPTS / name).read_bytes())
    if name == "grouped-confirm.json":
        rss = actual.pop("peak_rss_kib")
        expected.pop("peak_rss_kib")
        if rss > 6 * 1024**2:
            raise RuntimeError("worker exceeded RSS cap")
    elif name == "original-replay.json":
        actual.pop("python")
        expected.pop("python")
    if expected != actual:
        raise ValueError(f"receipt differs: {name}")
    print(f"matched {name}", flush=True)


def verify(datagoblin):
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        def run(name, script, *args):
            cmd = [sys.executable, ROOT / "cpu.py", ROOT / script, *args]
            result = subprocess.check_output(cmd, cwd=ROOT)
            path = work / name
            path.write_bytes(result)
            compare(name, json.loads(result))
            return path

        replay = subprocess.check_output([sys.executable, ROOT / "replay.py"])
        compare("original-replay.json", json.loads(replay))
        opt = run("optimizers-frozen.json", "compare.py", "fit")
        run("optimizers-confirm.json", "compare.py", "confirm", opt)
        groups = run("grouped-frozen.json", "grouped.py", "fit")
        trajectory = work / "trajectory.jsonl"
        with trajectory.open("wb") as stream:
            subprocess.run([sys.executable, ROOT / "cpu.py", ROOT / "trajectories.py", groups],
                           stdout=stream, check=True)
        bundle = work / "train"
        run("export.json", datagoblin / "research/evo_swarm/export.py", trajectory, groups, bundle)
        compare("student-frozen.json", json.loads((bundle / "student.json").read_bytes()))
        run("grouped-confirm.json", "grouped.py", "confirm", groups, bundle / "student.json")
        adapters = run("adapters-frozen.json", "adapters.py")
        run("adapters-confirm.json", "adapters.py", adapters)
        run("exact.json", "exact.py")
        run("boundary.json", "boundary.py")
        run("memory-control.json", "memory_control.py")
        run("shinka-confirm.json", "synthesis_check.py", RECEIPTS / "inkling-proposal.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datagoblin", type=Path)
    verify(parser.parse_args().datagoblin.resolve())
