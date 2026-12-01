"""Audit CSM-18 native receipts; no model rerun or statistical claim."""
from __future__ import annotations
import argparse
import json
import statistics as st
from pathlib import Path

SEEDS=(503,509,521,523)
SPLITS=("seen_short","seen_long","novel_short","novel_long")
SCHEDULES=("balanced","hard","depth_two","depth_three")
ARMS=("pooled","greedy","closed","restricted_closed","first_failure",
      "budget_fixed","budget_calibrated","open_fixed","open_calibrated",
      "open_budget_fixed","open_budget_calibrated","surprise_calibrated","selected")
TIMED=("pooled","closed","budget_fixed","open_budget_fixed","selected")


def audit(receipts):
    roster={}
    max_error=0.
    rows_audited=0
    guarded_rows=0
    for obj in receipts:
        r=obj.get("receipt",obj);seed=r["seed"]
        if r["campaign"]!="CSM-18" or seed not in SEEDS or seed in roster:raise ValueError("seed roster")
        roster[seed]=r
        if r["status"]=="HOLD_competence":
            if r["competence"]>=.90:raise ValueError("invalid competence hold")
            continue
        if r["competence"]<.90:raise ValueError("competence")
        if r["status"]=="HOLD_baseline":
            if r["pooled_actions"]==[0,3,3]:raise ValueError("invalid baseline hold")
            continue
        if r["status"]!="development_completed" or not all(r["checks"].values()):raise ValueError("qualification")
        if r["pooled_actions"]!=[0,3,3]:raise ValueError("pooled restriction")
        n,L,p,b=r["n"],r["horizon"],r["price"],r["fallback"]
        expected=(len(SPLITS)*len(SCHEDULES)*n+2*len(SCHEDULES)*r["dev_n"]+2*r["proxy_n_per_mode"])*L
        if r["new_graphs"]!=expected:raise ValueError("graph roster")
        for name in SCHEDULES:
            for split in SPLITS:
                rows=r["splits"][split][name]
                if set(rows)!=set(ARMS):raise ValueError("arm roster")
                for arm,v in rows.items():
                    a=v["actions"];vis=a[0]+2*a[1]+3*a[2]+a[3]
                    if sum(a)!=n*L or sum(v["first_actions"])!=n or vis!=v["executed_visits"]:
                        raise ValueError("selected execution")
                    if abs(v["mean_visits"]-vis/(n*L))>1e-12 or abs(v["fallback_fraction"]-a[3]/(n*L))>1e-12:
                        raise ValueError("mean visits/fallback")
                    u=v["correct_fraction"]+b*v["fallback_fraction"]-p*(vis/(n*L)-1)
                    error=abs(v["utility"]-u);max_error=max(max_error,error)
                    if error>1e-12:raise ValueError("utility identity")
                    if v["max_prefix_hard_regret"]+1e-12<v["mean_hard_regret"]:raise ValueError("debt maximum")
                    if v.get("budget") is not None:
                        guarded_rows+=1
                        if v["max_prefix_hard_regret"]>v["budget"]+1e-12:raise ValueError("pathwise budget")
                        if v["utility"]<rows["pooled"]["utility"]-v["budget"]/L-1e-12:raise ValueError("paired cohort mean bound")
                    if arm in TIMED and (len(v["timings"])!=3 or min(v["timings"])<=0 or abs(st.median(v["timings"])-v["median_cpu_seconds"])>1e-12):
                        raise ValueError("timing")
                    rows_audited+=1
    done=[r for r in roster.values() if r["status"]=="development_completed"]
    def metric(r,a,k="utility",splits=SPLITS,schedules=SCHEDULES):
        return st.mean(r["splits"][s][q][a][k] for s in splits for q in schedules)
    summary={a:{**{k:st.mean(metric(r,a,k) for r in done) for k in ("utility","correct_fraction","fallback_fraction","mean_visits","mean_hard_regret","hard_regret_positive_fraction","utility_p10")},
                 "seen":st.mean(metric(r,a,splits=SPLITS[:2]) for r in done),
                 "novel":st.mean(metric(r,a,splits=SPLITS[2:]) for r in done),
                 "worst_cell":min(st.mean(r["splits"][s][q][a]["utility"] for r in done) for s in SPLITS for q in SCHEDULES),
                 "max_prefix_hard_regret":max(r["splits"][s][q][a]["max_prefix_hard_regret"] for r in done for s in SPLITS for q in SCHEDULES)}
             for a in ARMS} if done else {}
    for a in TIMED:
        if done:summary[a]["cpu_seconds"]=st.mean(metric(r,a,"median_cpu_seconds") for r in done)
    pairs=[{"seed":r["seed"],
            "selected_seen_depth_two_gain":metric(r,"selected",splits=SPLITS[:2],schedules=("depth_two",))-metric(r,"pooled",splits=SPLITS[:2],schedules=("depth_two",)),
            "closed_seen_depth_two_gain":metric(r,"closed",splits=SPLITS[:2],schedules=("depth_two",))-metric(r,"pooled",splits=SPLITS[:2],schedules=("depth_two",)),
            "seen_minus_pooled":metric(r,"selected",splits=SPLITS[:2])-metric(r,"pooled",splits=SPLITS[:2]),
            "novel_minus_closed":metric(r,"selected",splits=SPLITS[2:])-metric(r,"closed",splits=SPLITS[2:]),
            "macro_minus_pooled":metric(r,"selected")-metric(r,"pooled")} for r in done]
    avg=lambda k:st.mean(p[k] for p in pairs) if pairs else None
    conditions={"all_four":len(done)==4,
                "seen_depth_two_floor":bool(pairs) and avg("selected_seen_depth_two_gain")>=.05,
                "preserved_half_gain":bool(pairs) and avg("selected_seen_depth_two_gain")>=.5*avg("closed_seen_depth_two_gain"),
                "seen_no_regression":bool(pairs) and avg("seen_minus_pooled")>=-1e-12,
                "novel_improvement":bool(pairs) and avg("novel_minus_closed")>=.03 and sum(p["novel_minus_closed"]>0 for p in pairs)>=3,
                "macro_floor":bool(pairs) and avg("macro_minus_pooled")>=-.005}
    return {"campaign":"CSM-18-audit","roster":{str(s):roster[s]["status"] if s in roster else "missing" for s in SEEDS},
            "completed":len(done),"rows_audited":rows_audited,"guarded_rows":guarded_rows,"max_utility_error":max_error,
            "summary":summary,"pairs":pairs,"conditions":conditions,"screen":all(conditions.values()),
            "scope":"Arithmetic checks of saved native selected-execution receipts; pathwise regret bound is relative to modeled fallback and matched easy actions only."}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipts",nargs="+",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    a.out.write_text(json.dumps(audit([json.loads(f.read_text()) for f in a.receipts]),indent=2,allow_nan=False)+"\n")

if __name__=="__main__":main()
