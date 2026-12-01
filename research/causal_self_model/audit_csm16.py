"""Arithmetic audit for CSM-16; does not rerun models or infer hardware savings."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics as st
from pathlib import Path

SEEDS=(503,509,521,523)
SPLITS=("test","ood")
PROBE_VISITS=(0,3,6,6,6,6)
PRIMARY=("active_clean2","active_rotated","active_sham")
ARMS=("dense","query","pooled","fixed_none","fixed_clean1","fixed_clean2",
      "fixed_native","fixed_rotated","fixed_sham","calibrated_static",
      "active_clean1","active_clean2","active_native","active_rotated",
      "active_sham","active_all")


def check_row(r,n,tasks,price,fallback):
    if len(r["action_counts"])!=4 or len(r["acquisition_counts"])!=6:
        raise ValueError("invalid action layout")
    if sum(r["action_counts"])!=n*tasks or sum(r["acquisition_counts"])!=n:
        raise ValueError("wrong denominator")
    a=r["action_counts"]
    visits=a[0]+2*a[1]+3*a[2]+a[3]
    probe=sum(k*v for k,v in zip(PROBE_VISITS,r["acquisition_counts"]))
    if not r["task_execution_parity"] or r["executed_task_visits"]!=visits or r["planned_probe_visits"]!=probe or r["total_row_visits"]!=visits+probe:
        raise ValueError("execution count")
    if abs(r["gross"]-r["specialist_correct_fraction"]-fallback*r["fallback_fraction"])>1e-6:
        raise ValueError("reward identity")
    utility=r["gross"]-price*(visits/(n*tasks)-1)-price*probe/(n*tasks)
    if abs(utility-r["utility"])>1e-6 or abs(st.mean(r["cohort_utility"])-r["utility"])>1e-6 or len(r["cohort_utility"])!=n:
        raise ValueError("utility identity")


def audit(rows):
    by={}
    for r in rows:
        seed=r["seed"]
        if r["campaign"]!="CSM-16" or seed not in SEEDS or seed in by:
            raise ValueError("invalid seed roster")
        by[seed]=r
        status=r["status"]
        if status=="HOLD_competence":
            if r["competence"]>=.90:raise ValueError("wrong competence hold")
            continue
        if r["competence"]<.90:raise ValueError("missing competence hold")
        if status=="HOLD_opportunity":
            if r["development_opportunity"]>=.02:raise ValueError("wrong opportunity hold")
            continue
        if r["development_opportunity"]<.02:raise ValueError("missing opportunity hold")
        fit=r["factor_fit"]
        if status=="HOLD_fidelity":
            if fit["relative_residual"]<=.10 and fit["final_kl"]<=.50:raise ValueError("wrong fidelity hold")
            continue
        if status!="development_completed" or not all(r["checks"].values()):
            raise ValueError("failed qualification")
        if fit["relative_residual"]>.10 or fit["final_kl"]>.50:raise ValueError("fidelity")
        for split in SPLITS:
            s=r["splits"][split];d=s["dose"]
            if d["dose_error"]>2e-4 or d["relative_error"]>.02 or d["sham_dose"]>1e-5:
                raise ValueError("dose mismatch")
            expected=set(ARMS)|({"mode_reference"} if split=="test" else set())
            if set(s["results"])!=expected:raise ValueError("wrong arms")
            for v in s["results"].values():
                check_row(v,r["root_counts"][split],r["tasks_per_cohort"],r["visit_price"],r["fallback_utility"])
    done=[r for r in by.values() if r["status"]=="development_completed"]
    metric=lambda r,a,k:st.mean(r["splits"][s]["results"][a][k] for s in SPLITS)
    summary={a:{k:st.mean(metric(r,a,k) for r in done) for k in
                 ("utility","gross","specialist_correct_fraction","fallback_fraction","task_mean_visits","probe_visits_per_task")} for a in ARMS} if done else {}
    pairs=[{"seed":r["seed"],**{a:metric(r,"active_native","utility")-metric(r,a,"utility") for a in (*PRIMARY,"calibrated_static","fixed_none")}} for r in done]
    passed=len(done)==4 and all(st.mean(p[a] for p in pairs)>=.005 and sum(p[a]>0 for p in pairs)>=3 for a in PRIMARY) and all(st.mean(p[a] for p in pairs)>=0 for a in ("calibrated_static","fixed_none"))
    return {"campaign":"CSM-16-audit","seeds":{str(s):by[s]["status"] if s in by else "missing" for s in SEEDS},"completed":len(done),"summary":summary,"pairs":pairs,"engineering_screen":passed,
            "scope":"Arithmetic audit of public native-model experiment; probe selection uses offline replay and planned costs, task dispatch actually executed."}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipts",nargs="+",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    out=audit([json.loads(f.read_text()) for f in a.receipts])
    out["source_sha256"]={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in a.receipts}
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
