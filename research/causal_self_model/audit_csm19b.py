"""Audit CSM-19B compact or full native receipts; no model rerun."""
from __future__ import annotations
import argparse
import json
import statistics as st
from pathlib import Path

SEEDS=(601,607,613,617)
SPLITS=("seen_short","seen_long","novel_short","novel_long")
SCHEDULES=("balanced","hard","two6","three6","two12","two8","two10")
HEADS=("mse","occupancy","gap","policy","joint","myopic","shuffled")
ARMS=("pooled","closed","exact","automaton",*HEADS)
TIMED=("pooled","exact","automaton","mse","joint")


def audit(receipts):
    roster={};rows_checked=0;budget_checked=0;max_error=0.
    for obj in receipts:
        r=obj.get("receipt",obj);seed=r["seed"]
        if r["campaign"]!="CSM-19B" or seed not in SEEDS or seed in roster:
            raise ValueError("seed roster")
        roster[seed]=r
        if r["status"]=="HOLD_competence":
            if r["competence"]>=.9:raise ValueError("competence hold")
            continue
        if r["competence"]<.9:raise ValueError("competence")
        if r["status"]=="HOLD_baseline":continue
        if r["status"]!="development_completed" or not all(r["checks"].values()):
            raise ValueError("qualification")
        if r["excluded_graphs"]!=20160 or r["new_graphs"]!=17280:
            raise ValueError("graph roster")
        if set(r["heads"])!=set(HEADS):raise ValueError("head roster")
        for k in ("parameters","updates","presentations","examples"):
            if len({h[k] for h in r["heads"].values()})!=1:
                raise ValueError("matched budgets")
        auto=r["automaton"]
        if not auto["exact_reachable_policy_parity"] or any(x["reachable_states"]!=x["checked_states"] for x in auto["by_schedule"].values()):
            raise ValueError("reachable policy parity")
        if auto["all_legal_states"]!=sum(x["all_legal_states"] for x in auto["by_schedule"].values()) or auto["reachable_states"]!=sum(x["reachable_states"] for x in auto["by_schedule"].values()):
            raise ValueError("automaton state counts")
        n=r["n"];B=r["budget_units"]
        for s in SPLITS:
            for q in SCHEDULES:
                L=len(r["schedules"][q]);rows=r["splits"][s][q]
                if set(rows)!=set(ARMS):raise ValueError("arm roster")
                for a,v in rows.items():
                    c=v["actions"];vis=c[0]+2*c[1]+3*c[2]+c[3]
                    if len(c)!=4 or sum(c)!=n*L or sum(v["first_actions"])!=n or vis!=v["executed_visits"]:
                        raise ValueError("actual execution")
                    if abs(v["mean_visits"]-vis/(n*L))>1e-12 or abs(v["fallback"]-c[3]/(n*L))>1e-12:
                        raise ValueError("count identity")
                    err=abs(v["utility"]-v["correct"]-r["fallback"]*v["fallback"]+r["price"]*(vis/(n*L)-1))
                    max_error=max(max_error,err)
                    if err>1e-12:raise ValueError("utility")
                    if a!="closed":
                        if v["max_debt_units"]>B or v["utility"]<rows["pooled"]["utility"]-B/(25*L)-1e-12:
                            raise ValueError("budget")
                        budget_checked+=1
                    if a in (*HEADS,"automaton"):
                        if not 0<=v["agreement"]<=1 or not 0<=v["critical_n"]<=n*L or not 0<=v["masked"]<=n*L:
                            raise ValueError("decision audit")
                        if v["critical_n"] and not 0<=v["critical_agreement"]<=1:raise ValueError("critical audit")
                        if v["model_regret_per_decision"]<-1e-10:raise ValueError("conditional regret")
                    if a in TIMED and (len(v["timings"])!=3 or min(v["timings"])<=0 or abs(st.median(v["timings"])-v["median_cpu_seconds"])>1e-12):
                        raise ValueError("timing")
                    rows_checked+=1
                exact,auto_row=rows["exact"],rows["automaton"]
                for key in ("utility","actions","executed_visits","max_debt_units"):
                    if exact[key]!=auto_row[key]:raise ValueError("live automaton parity")
                if auto_row["agreement"]!=1:raise ValueError("automaton teacher mismatch")
    done=[r for r in roster.values() if r["status"]=="development_completed"]
    def metric(r,a,key="utility",splits=SPLITS,schedules=SCHEDULES):
        return st.mean(r["splits"][s][q][a][key] for s in splits for q in schedules)
    summary={}
    for a in ARMS:
        if not done:break
        row={k:st.mean(metric(r,a,k) for r in done) for k in ("utility","correct","fallback","mean_visits","tail_p10")}
        row.update({"seen":st.mean(metric(r,a,splits=SPLITS[:2]) for r in done),
                    "novel":st.mean(metric(r,a,splits=SPLITS[2:]) for r in done),
                    "max_debt_units":max(r["splits"][s][q][a]["max_debt_units"] for r in done for s in SPLITS for q in SCHEDULES)})
        if a in TIMED:row["cpu_seconds"]=st.mean(metric(r,a,"median_cpu_seconds") for r in done)
        if a in (*HEADS,"automaton"):
            v=[r["splits"][s][q][a] for r in done for s in SPLITS for q in SCHEDULES]
            n=sum(x["critical_n"] for x in v)
            row.update({"agreement":st.mean(x["agreement"] for x in v),
                        "critical_agreement":sum(x["critical_n"]*(x["critical_agreement"] or 0) for x in v)/n if n else None,
                        "critical_n":n,"model_regret_per_decision":st.mean(x["model_regret_per_decision"] for x in v),
                        "masked":sum(x["masked"] for x in v)})
        summary[a]=row
    pairs=[{"seed":r["seed"],
            "joint_minus_mse":metric(r,"joint")-metric(r,"mse"),
            "joint_minus_exact":metric(r,"joint")-metric(r,"exact"),
            **{q:metric(r,"joint",splits=SPLITS[:2],schedules=(q,))-metric(r,"exact",splits=SPLITS[:2],schedules=(q,)) for q in ("two6","two12")},
            "roots":all(r["heads"]["joint"]["roots"][q]["chosen"]==r["heads"]["joint"]["roots"][q]["teacher"] for q in ("two6","two12"))}
           for r in done]
    all_four=len(done)==4
    conditions={"all_four":all_four,
                "two6":all_four and st.mean(p["two6"] for p in pairs)>=-.01,
                "two12":all_four and st.mean(p["two12"] for p in pairs)>=-.01,
                "macro":all_four and st.mean(p["joint_minus_exact"] for p in pairs)>=-.01,
                "mse_gain":all_four and st.mean(p["joint_minus_mse"] for p in pairs)>=.01 and sum(p["joint_minus_mse"]>0 for p in pairs)>=3,
                "roots":all_four and all(p["roots"] for p in pairs)}
    compressed=all_four and all(r["automaton"]["all_legal_states"]>=10*r["automaton"]["nodes_including_terminal"] for r in done)
    return {"campaign":"CSM-19B-audit","roster":{str(s):roster[s]["status"] if s in roster else "missing" for s in SEEDS},
            "rows_checked":rows_checked,"budget_checked":budget_checked,"max_utility_error":max_error,
            "summary":summary,"pairs":pairs,"neural_conditions":conditions,"neural_screen":all(conditions.values()),
            "automaton_screen":compressed,"scope":"Arithmetic and finite-policy receipt audit; no independent native rerun."}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("receipts",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    a.out.write_text(json.dumps(audit([json.loads(f.read_text()) for f in a.receipts]),indent=2,allow_nan=False)+"\n")

if __name__=="__main__":main()
