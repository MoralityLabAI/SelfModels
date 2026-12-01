"""Arithmetic audit of CSM-16B native CPU receipts; no model rerun."""
from __future__ import annotations
import argparse
import json
import statistics as st
from pathlib import Path

SEEDS=(503,509,521,523)
SPLITS=("seen_short","seen_long","unseen_short","unseen_long")
PROBES=("none","first","two","clean3","clean_pair","native","rotated","sham")
VISITS=(0,1,2,3,6,6,6,6)
NATIVE_CONTROLS=("active_clean_pair","active_rotated","active_sham","posterior_no_probe")
ARMS=("pooled","posterior_no_probe","dense","query","selected_fixed",
      *("fixed_"+a for a in PROBES[1:]),*("active_"+a for a in PROBES[1:]),
      "active_all","active_all_no_feedback")
TIMED=("pooled","posterior_no_probe","active_all","active_native","active_clean_pair")


def check_row(r,n,L,price,fallback):
    a=r["action_counts"];p=r["acquisition_counts"]
    if len(a)!=4 or len(p)!=8 or sum(a)!=n*L or sum(p)!=n or r["tasks"]!=n*L:
        raise ValueError("invalid denominator")
    v=a[0]+2*a[1]+3*a[2]+a[3];d=sum(x*y for x,y in zip(p,VISITS))
    if (r["executed_task_visits"],r["executed_probe_visits"],r["total_executed_visits"])!=(v,d,v+d):
        raise ValueError("physical visit count")
    if abs(r["mean_task_visits"]-v/(n*L))>1e-9 or abs(r["mean_probe_visits"]-d/(n*L))>1e-9:
        raise ValueError("mean visit count")
    if abs(r["gross"]-r["correct_fraction"]-fallback*r["fallback_fraction"])>1e-9:
        raise ValueError("gross utility")
    # Torch scalar multiplication charges task visits in float32 before accumulation.
    if abs(r["utility"]-r["gross"]+price*(v/(n*L)-1)+price*d/(n*L))>1e-8:
        raise ValueError("net utility")
    if r["max_dose_error"]>2e-4 or r["max_dose_relative"]>.02:
        raise ValueError("probe dose")
    if "timings" in r and (len(r["timings"])!=3 or min(r["timings"])<=0 or abs(st.median(r["timings"])-r["median_cpu_seconds"])>1e-12):
        raise ValueError("timing")


def audit(receipts):
    rows={}
    for obj in receipts:
        r=obj.get("receipt",obj);seed=r["seed"]
        if r["campaign"]!="CSM-16B" or seed not in SEEDS or seed in rows:
            raise ValueError("seed roster")
        rows[seed]=r
        if r["status"]=="HOLD_competence":
            if r["competence"]>=.90:raise ValueError("competence")
            continue
        if r["competence"]<.90:raise ValueError("competence")
        if r["status"]=="HOLD_opportunity":
            if r["opportunity"]>=.02:raise ValueError("opportunity")
            continue
        if r["opportunity"]<.02:raise ValueError("opportunity")
        f=r["factor_fit"]
        if r["status"]=="HOLD_fidelity":
            if f["relative_residual"]<=.10 and f["final_kl"]<=.50:raise ValueError("fidelity")
            continue
        if r["status"]!="development_completed" or not all(r["checks"].values()) or f["relative_residual"]>.10 or f["final_kl"]>.50:
            raise ValueError("qualification")
        for s in SPLITS:
            for L in (6,12):
                rs=r["splits"][s]["results"][str(L)]
                expected=set(ARMS)|({"mode_reference"} if s.startswith("seen") else set())
                if set(rs)!=expected:raise ValueError("arm roster")
                for a,v in rs.items():
                    check_row(v,r["specs"][s][0],L,r["price"],r["fallback"])
                    if a in TIMED and "timings" not in v:raise ValueError("missing live timing")
        dims={r["observation_models"][a]["parameters_per_output"] for a in ("clean_pair","native","rotated","sham")}
        if len(dims)!=1:raise ValueError("matched classifier size")
    done=[r for r in rows.values() if r["status"]=="development_completed"]
    summary={};pairs={};screens={}
    for L in (6,12):
        k=str(L)
        metric=lambda r,a,m:st.mean(r["splits"][s]["results"][k][a][m] for s in SPLITS)
        summary[k]={a:{m:st.mean(metric(r,a,m) for r in done) for m in ("utility","gross","correct_fraction","fallback_fraction","mean_task_visits","mean_probe_visits")} for a in ARMS} if done else {}
        for a in TIMED:
            if done:summary[k][a]["median_cpu_seconds_mean"]=st.mean(metric(r,a,"median_cpu_seconds") for r in done)
        pairs[k]=[{"seed":r["seed"],"posterior_minus_pooled":metric(r,"posterior_no_probe","utility")-metric(r,"pooled","utility"),
                   **{a:metric(r,"active_native","utility")-metric(r,a,"utility") for a in NATIVE_CONTROLS}} for r in done]
        q=pairs[k]
        passes=lambda a:len(done)==4 and st.mean(p[a] for p in q)>=.005 and sum(p[a]>0 for p in q)>=3
        screens[k]={"posterior":passes("posterior_minus_pooled"),"native":all(passes(a) for a in NATIVE_CONTROLS)}
    return {"campaign":"CSM-16B-audit","seeds":{str(s):rows[s]["status"] if s in rows else "missing" for s in SEEDS},
            "completed":len(done),"summary":summary,"pairs":pairs,"screens":screens,
            "scope":"Arithmetic audit of actual selected native task/probe visits and CPU process time; modeled fallback; public synthetic development only."}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipts",nargs="+",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    r=audit([json.loads(f.read_text()) for f in a.receipts])
    a.out.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":main()
