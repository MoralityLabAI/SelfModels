"""Recompile archived certificates, without running training or search."""
from __future__ import annotations
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

MATHCAN_COMMIT = "c84e2025334e9a967c1297425a490f98d5b3d189"
LOOPED_COMMIT = "68eb6f1c2cca99809e83142f6802c429decb6d3a"
TOOLCHAIN = "leanprover/lean4:v4.35.0"
ALLOWED = {"propext", "Classical.choice", "Quot.sound"}
GROUPS = {"lean_ram02": (12, 65, "RAM02"), "lean_ram03": (66, 157, "RAM03")}

def sha(data):
    return hashlib.sha256(data).hexdigest()

def git_head(root):
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()

def read_roster(looped, group, frozen):
    source_count, instance_count, marker = GROUPS[group]
    directory = looped / "experiments" / group / "certificates"
    raw = (directory / "index.json").read_bytes()
    blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    assert blob == frozen["index_blob"], "index blob mismatch"
    records = json.loads(raw)
    assert len(records) == instance_count
    by_hash = {}
    for r in records:
        h = r["source_sha256"]
        assert re.fullmatch(r"[0-9a-f]{64}", h)
        assert r.get("replay_sha256", r.get("independent_replay_sha256")) == h
        name = r["theorem"].rsplit(":", 1)[-1]
        axioms = sorted(set(r["axioms"]))
        assert set(axioms) <= ALLOWED
        value = by_hash.setdefault(h, {"target": name, "axioms": axioms, "instances": 0})
        assert value["target"] == name and value["axioms"] == axioms, "inconsistent index"
        value["instances"] += 1
    assert len(by_hash) == source_count
    assert sorted(by_hash) == frozen["hashes"], "certificate roster mismatch"
    entries = []
    for h, v in sorted(by_hash.items()):
        p = directory / (h + ".lean")
        source = p.read_bytes()
        assert sha(source) == h, "certificate byte mismatch"
        text = source.decode("utf-8")
        commands = re.findall(r"^#print axioms ([^\s]+)\s*$", text, re.M)
        # Original prefixes can include other #print axioms commands.
        begin = '#eval IO.println "' + marker + '_AXIOMS_BEGIN"'
        end = '#eval IO.println "' + marker + '_AXIOMS_END"'
        assert text.count(begin) == text.count(end) == 1
        part = text.split(begin, 1)[1].split(end, 1)[0].strip()
        assert part == "#print axioms " + v["target"], "wrong axiom target"
        entries.append(dict(v, path=str(p.resolve()), sha256=h, marker=marker))
    return entries

def check_log(log, marker, target, expected):
    begin, end = marker + "_AXIOMS_BEGIN", marker + "_AXIOMS_END"
    if log.count(begin) != 1 or log.count(end) != 1:
        return False, [], "missing_or_duplicate_axiom_marker"
    if log.index(begin) > log.index(end):
        return False, [], "reversed_axiom_markers"
    part = log.split(begin, 1)[1].split(end, 1)[0]
    records = re.findall(r"'([^']+)'\s+(does not depend on any axioms|depends on axioms:\s*\[[^\]]*\])", part, re.S)
    if len(records) != 1:
        return False, [], "ambiguous_axiom_record"
    name, evidence = records[0]
    if name.rsplit(".", 1)[-1] != target:
        return False, [], "wrong_theorem"
    axioms = [] if evidence == "does not depend on any axioms" else sorted(set(x.strip() for x in evidence.split("[", 1)[1].split("]", 1)[0].split(",") if x.strip()))
    if not set(axioms) <= ALLOWED:
        return False, axioms, "unapproved_axiom"
    if axioms != sorted(expected):
        return False, axioms, "recorded_axiom_set_changed"
    if re.search(r"\bsorryAx\b|declaration uses ['\"]?sorry|\berror:", log):
        return False, axioms, "compiler_error_or_admission"
    return True, axioms, "passed"

def self_test():
    marker = "RAM03"
    good = "RAM03_AXIOMS_BEGIN\n'MathCan.X.foo' depends on axioms: [Quot.sound, propext]\nRAM03_AXIOMS_END\n"
    assert check_log(good, marker, "foo", ["propext", "Quot.sound"])[0]
    clean = "RAM03_AXIOMS_BEGIN\n'foo' does not depend on any axioms\nRAM03_AXIOMS_END\n"
    assert check_log(clean, marker, "foo", [])[0]
    failures = [
        good.replace("foo", "bar"),
        good.replace("Quot.sound", "sorryAx"),
        good.replace("Quot.sound", "Classical.choice"),
        good + "RAM03_AXIOMS_END",
        good.replace("RAM03_AXIOMS_END", ""),
        good + "\nerror: example",
    ]
    for s in failures:
        assert not check_log(s, marker, "foo", ["propext", "Quot.sound"])[0]
    return len(failures)

def compile_one(entry, mathcan, logs, deadline):
    started = time.monotonic()
    result = {k: v for k, v in entry.items() if k != "path"}
    output = b""
    remaining = min(60, deadline - started)
    if remaining <= 0:
        result.update(passed=False, reason="campaign_deadline", returncode=None, observed_axioms=[])
    else:
        try:
            proc = subprocess.run(["lake", "env", "lean", entry["path"]], cwd=mathcan,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  timeout=remaining, env=dict(os.environ, LEAN_NUM_THREADS="2"))
            output = proc.stdout
            accepted, axioms, reason = check_log(output.decode("utf-8", errors="replace"),
                                                entry["marker"], entry["target"], entry["axioms"])
            result.update(passed=proc.returncode == 0 and accepted,
                          returncode=proc.returncode, observed_axioms=axioms,
                          reason=reason if proc.returncode == 0 else "compiler_exit")
        except subprocess.TimeoutExpired as e:
            output = e.stdout or b""
            result.update(passed=False, reason="timeout", returncode=None, observed_axioms=[])
    (logs / (entry["sha256"] + ".log")).write_bytes(output)
    result.update(log_sha256=sha(output), seconds=time.monotonic() - started)
    return result

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mathcan", type=Path)
    p.add_argument("--looped", type=Path)
    p.add_argument("--group", choices=GROUPS)
    p.add_argument("--output", type=Path)
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    tests = self_test()
    if a.self_test:
        print(json.dumps({"positive_tests":2, "negative_tests":tests, "checks":"passed"}))
        return
    assert all([a.mathcan, a.looped, a.group, a.output])
    mathcan, looped, output = a.mathcan.resolve(), a.looped.resolve(), a.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    logs = output / "logs"
    logs.mkdir()
    assert git_head(mathcan) == MATHCAN_COMMIT and git_head(looped) == LOOPED_COMMIT
    assert (mathcan / "lean-toolchain").read_text().strip() == TOOLCHAIN
    version = subprocess.check_output(["lake", "env", "lean", "--version"], cwd=mathcan, text=True).strip()
    assert re.search(r"\bversion 4\.35\.0\b", version), version
    roster = json.loads((Path(__file__).resolve().parents[1] / "rsi_meta_06" / "roster.json").read_text())
    assert roster["commit"] == LOOPED_COMMIT
    frozen = next(g for g in roster["groups"] if g["campaign"] == a.group)
    entries = read_roster(looped, a.group, frozen)
    deadline = time.monotonic() + 600
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda e: compile_one(e, mathcan, logs, deadline), entries))
    receipt = {"schema":"rsi-meta-07.lean-replay.v1", "group":a.group,
               "mathcan_commit":MATHCAN_COMMIT, "looped_commit":LOOPED_COMMIT,
               "lean_version":version, "parser_negative_tests":tests,
               "source_count":len(results), "compiled_and_axiom_matched":sum(r["passed"] for r in results),
               "indexed_instances_covered":sum(r["instances"] for r in results if r["passed"]),
               "failed":sum(not r["passed"] for r in results), "results":results}
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k:v for k,v in receipt.items() if k != "results"}, indent=2))
    if receipt["failed"]:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
