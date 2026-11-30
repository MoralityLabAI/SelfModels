"""Arithmetic audit of CSM-13 native CPU receipts."""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

SEEDS = (503, 509, 521, 523)
CORES = ("clamped_hop", "anytime", "mixed")
POLICIES = ("fixed_1", "fixed_2", "dense", "query_depth", "confidence", "prefix", "sequential")
SPLITS = ("test", "ood")


def audit(rows):
    by_seed = {}
    for r in rows:
        seed = r["seed"]
        if r["campaign"] != "CSM-13" or seed not in SEEDS or seed in by_seed or not r["graph_disjoint"]:
            raise ValueError("wrong seed roster or graph custody")
        if tuple(a["arm"] for a in r["arms"]) != CORES:
            raise ValueError("missing core training comparison")
        by_seed[seed] = r
        budgets = [{k: a["train"][k] for k in ("updates", "presentations", "executed_training_visits", "parameters")} for a in r["arms"]]
        if any(b != budgets[0] for b in budgets):
            raise ValueError("core budgets differ")
        for a in r["arms"]:
            if a["status"] == "HOLD_competence":
                if a["competence"] >= .65:
                    raise ValueError("unjustified competence hold")
                continue
            if a["status"] != "completed" or not a["core_frozen"] or a["competence"] < .65:
                raise ValueError("invalid completed core")
            for split in SPLITS:
                b = a["splits"][split]
                if b["bank_parity"] > 1e-5 or set(b["results"]) != set(POLICIES):
                    raise ValueError("missing policy or parity error")
                n = r["root_counts"][split]
                for v in b["results"].values():
                    visits = sum((i + 1) * c for i, c in enumerate(v["action_counts"]))
                    if (not v["parity"] or len(v["action_counts"]) != 3 or sum(v["action_counts"]) != n
                            or visits != v["executed_visits"] or abs(v["mean_visits"] - visits/n) > 1e-6
                            or abs(v["utility"] - v["accuracy"] + r["cost"]*(v["mean_visits"]-1)) > 1e-7
                            or v["utility"] > v["oracle_utility"]+1e-6):
                        raise ValueError("invalid selected execution receipt")
                    if abs(statistics.mean(z["accuracy"] for z in v["by_query_depth"].values())-v["accuracy"])>1e-6:
                        raise ValueError("query depth accuracy identity")
                for size, timing in b["timing"].items():
                    for v in timing.values():
                        if len(v["samples"]) != 7 or min(v["samples"]) <= 0 or abs(statistics.median(v["samples"])-v["median_cpu_seconds"])>1e-10:
                            raise ValueError("invalid timing receipt")

    def get(seed, core):
        r = by_seed.get(seed)
        if r:
            return next(a for a in r["arms"] if a["arm"] == core)
        return None

    def metric(a, policy, key):
        return statistics.mean(a["splits"][s]["results"][policy][key] for s in SPLITS)

    summary = {}
    for core in CORES:
        completed = [get(s, core) for s in SEEDS if get(s, core) and get(s, core)["status"] == "completed"]
        if not completed:
            summary[core] = {"qualified":0}
            continue
        policies = {p:{k:statistics.mean(metric(a,p,k) for a in completed)
                       for k in ("accuracy","mean_visits","utility","oracle_utility")} for p in POLICIES}
        seq = policies["sequential"]
        dense = policies["dense"]
        timing = {size:{p:statistics.mean(a["splits"][s]["timing"][size][p]["median_cpu_seconds"]
                                          for a in completed for s in SPLITS)
                        for p in ("dense","query_depth","confidence","sequential")} for size in ("1","32","384")}
        pairs = [{"seed":s,"sequential_minus_query":metric(get(s,core),"sequential","utility")-metric(get(s,core),"query_depth","utility"),
                  "sequential_minus_confidence":metric(get(s,core),"sequential","utility")-metric(get(s,core),"confidence","utility")}
                 for s in SEEDS if get(s,core) and get(s,core)["status"]=="completed"]
        summary[core] = {"qualified":len(completed),"policies":policies,"timing":timing,"paired":pairs,
                         "sequential_screen":len(completed)==4 and seq["accuracy"]>=dense["accuracy"]-.02
                         and seq["mean_visits"]<=dense["mean_visits"]-.25
                         and seq["utility"]>=policies["query_depth"]["utility"]+.005
                         and seq["utility"]>=policies["confidence"]["utility"]+.005}
    pairs = []
    for seed in SEEDS:
        a,b=get(seed,"anytime"),get(seed,"clamped_hop")
        if a and b and a["status"]==b["status"]=="completed":
            pairs.append({"seed":seed,"first_visit_gain":metric(a,"fixed_1","accuracy")-metric(b,"fixed_1","accuracy"),
                          "dense_gain":metric(a,"dense","accuracy")-metric(b,"dense","accuracy")})
    passed = len(pairs)==4 and statistics.mean(p["first_visit_gain"] for p in pairs)>=.05 and statistics.mean(p["dense_gain"] for p in pairs)>=-.02
    return {"campaign":"CSM-13-audit","seeds":{str(s):{c:get(s,c)["status"] if get(s,c) else "missing" for c in CORES} for s in SEEDS},
            "summary":summary,"anytime_pairs":pairs,"anytime_screen":passed,
            "scope":"Arithmetic audit of public synthetic development receipts; qualified-seed summaries, timing workload-specific, no promotion."}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipts",nargs="+",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.write_text(json.dumps(audit([json.loads(v.read_text()) for v in a.receipts]),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
