"""Rebuild registered results into a fresh directory and check the published receipts."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RECEIPTS = ROOT / "receipts"


def compare(name, actual, portable=False):
    reference = RECEIPTS / name
    variant = RECEIPTS / "portable" / name
    if portable and variant.exists():
        reference = variant
    expected = json.loads(reference.read_bytes())
    if name == "grouped-confirm.json":
        rss = actual.pop("peak_rss_kib")
        expected.pop("peak_rss_kib")
        if rss > 6 * 1024**2:
            raise RuntimeError("worker exceeded RSS cap")
    elif name == "original-replay.json":
        actual.pop("python")
        expected.pop("python")
    if expected != actual:
        raise ValueError(f"receipt differs: {reference.name}; expected {str(expected)[:450]}, got {str(actual)[:450]}")
    print(f"matched {name}", flush=True)


def verify(datagoblin, portable=False):
    if portable:
        os.environ["OPENBLAS_CORETYPE"] = "Nehalem"
        os.environ["NPY_DISABLE_CPU_FEATURES"] = (
            "AVX512F,AVX2,AVX,FMA3,F16C,SSE42,SSE41,SSSE3,POPCNT,"
            "AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL"
        )
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        def run(name, script, *args):
            cmd = [sys.executable, ROOT / "cpu.py", ROOT / script, *args]
            result = subprocess.check_output(cmd, cwd=ROOT)
            path = work / name
            path.write_bytes(result)
            compare(name, json.loads(result), portable)
            return path

        replay = subprocess.run([sys.executable, ROOT / "replay.py"], stdout=subprocess.PIPE)
        # The original entry point reports a scientific mismatch with status 1.
        # Verify the exact registered output, including both mismatch flags.
        if replay.returncode != (1 if portable else 0):
            raise ValueError(f"unexpected archive replay result: {replay.stdout!r}")
        compare("original-replay.json", json.loads(replay.stdout), portable)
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
    parser.add_argument("--portable", action="store_true", help="use the pinned x86 numerical profile")
    args = parser.parse_args()
    verify(args.datagoblin.resolve(), args.portable)
