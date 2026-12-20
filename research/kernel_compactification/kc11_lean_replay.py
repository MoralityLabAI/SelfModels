"""Lean proof replay for KC11. All timings are measured, never simulated."""
import json
import pathlib
import resource
import subprocess
import sys
import tempfile
import time

data = json.loads(pathlib.Path(sys.argv[1]).read_text())
lean = sys.argv[2]
out = pathlib.Path(sys.argv[3])
header = pathlib.Path(__file__).with_name("KC11SubsetSum.lean").read_text()

def proof(task):
    xs = ", ".join(map(str, task["w"]))
    truth = "true" if task["y"] else "false"
    return f"example : reachable [{xs}] {task['t']} = {truth} := by decide\n"

def usage():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime

def check(tasks, label):
    with tempfile.TemporaryDirectory() as td:
        file = pathlib.Path(td) / "Check.lean"
        file.write_text(header + "\n" + "".join(proof(t) for t in tasks))
        start_cpu, start_wall = usage(), time.monotonic()
        proc = subprocess.run([lean, str(file)], capture_output=True, text=True, timeout=240)
        cpu, wall = usage() - start_cpu, time.monotonic() - start_wall
        if proc.returncode or "sorry" in proc.stdout.lower() or "sorry" in proc.stderr.lower():
            raise RuntimeError(f"{label}: Lean failed\n{proc.stdout}\n{proc.stderr}")
        result = {"label": label, "proofs": len(tasks), "cpu_seconds": cpu, "wall_seconds": wall}
        print(json.dumps(result), flush=True)
        return result

receipts = {"lean_version": subprocess.check_output([lean, "--version"], text=True).strip(), "startup": check([], "startup"), "population": [], "cells": []}
for f in data["families"]:
    tasks = f["tasks"]
    # Independently check the full finite evaluation population, including labels
    # never revealed during selection. Split to keep Lean memory bounded.
    chunks = [check(tasks[i:i+128], f"population-n{f['n']}-{i}") for i in range(0,len(tasks),128)]
    receipts["population"].append({"n": f["n"], "proofs": len(tasks), "cpu_seconds": sum(x["cpu_seconds"] for x in chunks), "wall_seconds": sum(x["wall_seconds"] for x in chunks)})
    for cell in f["cells"]:
        rows = [r for r in f["roots"] if r["cap"] == cell["cap"] and r["method"] == cell["method"]]
        claims = [q for r in rows for q in r["trace"] if q["type"] == "gold"]
        for q in claims:
            assert q["claimed_gold"] == tasks[q["id"]]["y"], "gold trace mismatch"
        ids = sorted({q["id"] for q in claims})
        assert len(ids) == cell["unique_gold_ids"] and len(claims) == cell["gold_calls"]
        # Time cache-aware independent Lean replay for each cell. Repeated
        # draws use the same verified proposition; unique proof count is recorded.
        replay = [check([tasks[i] for i in ids[k:k+128]], f"cell-n{f['n']}-cap{cell['cap']}-{cell['method']}-{k}") for k in range(0,len(ids),128)]
        receipts["cells"].append({"n": f["n"], "cap": cell["cap"], "method": cell["method"], "gold_calls": len(claims), "unique_proofs": len(ids), "correct_certificates": cell["correct"], "cpu_seconds": sum(x["cpu_seconds"] for x in replay), "wall_seconds": sum(x["wall_seconds"] for x in replay)})
out.write_text(json.dumps(receipts, indent=2)+"\n")
print("KC11_RECEIPT "+json.dumps(receipts,separators=(",",":")),flush=True)
