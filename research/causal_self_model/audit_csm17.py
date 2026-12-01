"""Audit CSM-17 compact or full receipts; does not execute a model."""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

SEEDS=(503,509,521,523)
SPLITS=("seen_short","seen_long","unseen_short","unseen_long")
SCHEDULES=("balanced","hard","depth_two","depth_three")
PROBES=("two","clean_pair","native","rotated","sham")
ARMS=("pooled","greedy","first_depth_two","first_hard_query","optimal",
      *("fixed_"+a for a in PROBES),*("active_"+a for a in PROBES),"active_all")
TIMED=("pooled","greedy","first_depth_two","optimal","fixed_native","active_all")
CONTROLS=("active_clean_pair","active_rotated","active_sham","optimal")


def audit(receipts):
    roster={}
    count=0;max_error=0.
    for obj in receipts:
        r=obj.get("receipt",obj)
        s=r["seed"]
        if r["campaign"]!="CSM-17" or s not in SEEDS or s in roster:raise ValueError("seed roster")
        roster[s]=r
        if r["status"]=="HOLD_competence":
            if r["competence"]>=.9:raise ValueError("wrong hold")
            continue
        if r["competence"]<.9:raise ValueError("competence")
        f=r["factor_fit"]
        if r["status"]=="HOLD_fidelity":
            if f["relative_residual"]<=.1 and f["final_kl"]<=.5:raise ValueError("wrong hold")
            continue
        if r["status"]!="development_completed" or not all(r["checks"].values()) or f["relative_residual"]>.1 or f["final_kl"]>.5:
            raise ValueError("qualification")
        n=r["n"];L=r["horizon"];p=r["price"];fallback=r["fallback"]
        if r["new_graphs"]!=len(SPLITS)*len(SCHEDULES)*n*(L+2):raise ValueError("graph roster")
        for name in SCHEDULES:
            v=r["planning"][name]
            if not v["pooled"]-1e-10<=v["optimal"]<=v["known"]+1e-10:raise ValueError("model value bounds")
        for split in SPLITS:
            for name in SCHEDULES:
                rows=r["splits"][split][name]
                if set(rows)!=set(ARMS)|({"reference"} if split.startswith("seen") else set()):raise ValueError("arm roster")
                for arm,v in rows.items():
                    a=v["action_counts"]
                    visits=a[0]+2*a[1]+3*a[2]+a[3]
                    probes=n*r["probe_costs"].get(v["probe"],0)
                    if sum(a)!=n*L or sum(v["first_action_counts"])!=n:raise ValueError("denominator")
                    if visits!=v["executed_task_visits"] or probes!=v["executed_probe_visits"]:raise ValueError("actual visits")
                    if v["acquisition_count"]!=(n if v["probe"]!="none" else 0):raise ValueError("acquisition count")
                    if abs(v["gross"]-v["correct_fraction"]-fallback*v["fallback_fraction"])>1e-10:raise ValueError("reward identity")
                    error=abs(v["utility"]-v["gross"]+p*(visits/(n*L)-1+probes/(n*L)))
                    max_error=max(max_error,error)
                    if error>1e-10:raise ValueError("utility identity")
                    if abs(st.mean(v["by_task_utility"])-p*probes/(n*L)-v["utility"])>1e-10:raise ValueError("task payoff")
                    if v["dose"].get("error",0)>2e-4 or v["dose"].get("relative",0)>.02:raise ValueError("dose")
                    if arm in TIMED and (len(v["timings"])!=3 or min(v["timings"])<=0 or abs(st.median(v["timings"])-v["median_cpu_seconds"])>1e-12):raise ValueError("timing")
                    count+=1
    done=[r for r in roster.values() if r["status"]=="development_completed"]
    def metric(r,a,field="utility",splits=SPLITS,schedules=SCHEDULES):
        return st.mean(r["splits"][s][k][a][field] for s in splits for k in schedules)
    pairs=[{"seed":r["seed"],
            "depth_two_seen":metric(r,"optimal",splits=SPLITS[:2],schedules=("depth_two",))-metric(r,"greedy",splits=SPLITS[:2],schedules=("depth_two",)),
            "seen_minus_pooled":metric(r,"optimal",splits=SPLITS[:2])-metric(r,"pooled",splits=SPLITS[:2]),
            **{"native_minus_"+a:metric(r,"active_native")-metric(r,a) for a in CONTROLS}} for r in done]
    def passes(key,threshold):
        return len(done)==4 and st.mean(p[key] for p in pairs)>=threshold and sum(p[key]>0 for p in pairs)>=3
    summary={a:{k:st.mean(metric(r,a,k) for r in done) for k in ("utility","gross","correct_fraction","fallback_fraction","mean_task_visits","mean_probe_visits")} for a in ARMS} if done else {}
    if done:
        for a in TIMED:summary[a]["cpu_seconds"]=st.mean(metric(r,a,"median_cpu_seconds") for r in done)
    cells={s:{k:{a:st.mean(r["splits"][s][k][a]["utility"] for r in done) for a in (tuple(ARMS)+(("reference",) if s.startswith("seen") else ()))} for k in SCHEDULES} for s in SPLITS} if done else {}
    return {"campaign":"CSM-17-audit","seeds":{str(s):roster[s]["status"] if s in roster else "missing" for s in SEEDS},
            "completed":len(done),"rows_audited":count,"max_utility_error":max_error,
            "summary":summary,"cells":cells,"pairs":pairs,
            "screens":{"feedback":passes("depth_two_seen",.02) and st.mean(p["seen_minus_pooled"] for p in pairs)>=-.005,
                       "native":all(passes("native_minus_"+a,.005) for a in CONTROLS)},
            "scope":"Arithmetic audit of synthetic native selected execution and fixed-model expectations, no independent model rerun."}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipts",nargs="+",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    a.out.write_text(json.dumps(audit([json.loads(f.read_text()) for f in a.receipts]),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":main()
