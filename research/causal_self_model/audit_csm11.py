"""Independent arithmetic audit for CSM-11 registered native run receipts."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

SEEDS = (479, 487, 491, 499)
ARMS = ("off", "constant", "clean", "native_now", "native_later", "rotated_now",
        "rotated_later", "shuffled_later", "both_native", "both_rotated")
SPLITS = ("test", "ood")


def audit(receipts):
    by_seed = {}
    for r in receipts:
        if r["campaign"] != "CSM-11" or r["seed"] not in SEEDS or r["seed"] in by_seed:
            raise ValueError("invalid seed roster")
        if r["graph_overlap"] != 0:
            raise ValueError("graph overlap")
        by_seed[r["seed"]] = r
    pairs, qualified = [], []
    for seed in SEEDS:
        r = by_seed.get(seed)
        if r is None or r["status"] != "development_completed":
            continue
        if not all(r["checks"].values()):
            raise ValueError("checkpoint guard failure")
        diagnostics = list(r["diagnostics"].values())
        if len({d["rotation_seed"] for d in diagnostics}) != 1:
            raise ValueError("random directions changed across splits")
        if len({d["shuffle_seed"] for d in diagnostics}) != 4:
            raise ValueError("shuffle seed not split-specific")
        for d in diagnostics:
            if d["clean_parity"] > 1e-5 or d["sham_error"] > 1e-5 or len(d["site_doses"]) != 4:
                raise ValueError("bad diagnostic qualification")
            for site in d["site_doses"]:
                if site["max_realized_dose_error"] > 2e-4 or site["max_relative_error"] > .02:
                    raise ValueError("dose mismatch")
        for split in SPLITS:
            a = r["arms"][split]
            if set(a) != set(ARMS):
                raise ValueError("missing arm")
            if a["native_later"]["feature_count"] != a["rotated_later"]["feature_count"]:
                raise ValueError("matched-feature budget failed")
            for v in a.values():
                n = r["root_counts"][split]
                if sum(v["action_counts"]) != n:
                    raise ValueError("wrong action count")
                if abs(v["accuracy"] - v["base_accuracy"] - (v["rescue"]-v["damage"])/n) > 1e-6:
                    raise ValueError("rescue/damage identity failed")
                if not 0 <= v["accuracy"] <= v["oracle_accuracy"]+1e-6:
                    raise ValueError("oracle bound failed")
        qualified.append(r)
        row = {"seed": seed}
        for arm in ("clean", "rotated_later", "shuffled_later"):
            row[arm] = statistics.mean(r["arms"][s]["native_later"]["accuracy"] - r["arms"][s][arm]["accuracy"] for s in SPLITS)
        row["test_vs_clean"] = r["arms"]["test"]["native_later"]["accuracy"]-r["arms"]["test"]["clean"]["accuracy"]
        pairs.append(row)
    means = {}
    for split in SPLITS:
        means[split] = {}
        for arm in ARMS:
            a = [r["arms"][split][arm] for r in qualified]
            if a:
                means[split][arm] = {key: statistics.mean(v[key] for v in a)
                                     for key in ("accuracy","base_accuracy","rescue","damage","nll","active_fraction","oracle_accuracy")}
    all_four = len(qualified) == len(SEEDS)
    primary = {arm: {"n":len(pairs),
                    "mean":statistics.mean(p[arm] for p in pairs) if pairs else None,
                    "positive":sum(p[arm]>0 for p in pairs)}
               for arm in ("clean","rotated_later","shuffled_later")}
    passed = all_four and all(v["mean"]>=.01 and v["positive"]>=3 for v in primary.values()) and statistics.mean(p["test_vs_clean"] for p in pairs)>=0
    return {"campaign":"CSM-11-audit","seeds":{str(s):by_seed[s]["status"] if s in by_seed else "missing" for s in SEEDS},
            "completed":len(qualified),"split_means":means,"pairs":pairs,
            "primary":primary,"engineering_screen":passed,
            "scope":"arithmetic audit of fixed public synthetic development receipts; no promotion or wall-cost claim"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipts",nargs="+",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    result=audit([json.loads(path.read_text()) for path in a.receipts])
    result["source_sha256"]={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in a.receipts}
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
