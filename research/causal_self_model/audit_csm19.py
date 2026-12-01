"""Audit CSM-19 native ten-node and student receipts without a model rerun."""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

SEEDS=(601,607,613,617)
SPLITS=("seen_short","seen_long","novel_short","novel_long")
SCHEDULES=("balanced","hard","two6","three6","two12")
ARMS=("pooled","closed","open_budget","stress10","stress25","selected",
      "student_full","student_myopic","student_shuffled")
GUARDED=ARMS[2:]
TIMED=("pooled","selected","student_full")


def audit(receipts):
    roster={};count=0;guarded=0;max_error=0.
    for obj in receipts:
        r=obj.get("receipt",obj);seed=r["seed"]
        if r["campaign"]!="CSM-19" or seed not in SEEDS or seed in roster:raise ValueError("seed roster")
        roster[seed]=r
        if r["nodes"]!=10 or r["new_graphs"]!=20160:raise ValueError("graph universe/roster")
        if r["status"]=="HOLD_competence":
            if r["competence"]>=.9:raise ValueError("invalid competence hold")
            continue
        if r["competence"]<.9:raise ValueError("competence")
        if r["status"]=="HOLD_baseline":continue
        if r["status"]!="development_completed" or not all(r["checks"].values()):raise ValueError("qualification")
        heads=r["students"]
        for key in ("parameters","updates","presentations","examples"):
            if len({v[key] for v in heads.values()})!=1:raise ValueError("unmatched head budget")
        if set(heads)!=set(("full","myopic","shuffled")):raise ValueError("head roster")
        n=r["n"];p=r["price"];f=r["fallback"];B=r["budget_units"]
        for s in SPLITS:
            for k in SCHEDULES:
                L=len(r["schedules"][k]);rows=r["splits"][s][k]
                if set(rows)!=set(ARMS):raise ValueError("arm roster")
                for a,v in rows.items():
                    c=v["actions"];vis=c[0]+2*c[1]+3*c[2]+c[3]
                    if len(c)!=4 or sum(c)!=n*L or vis!=v["executed_visits"] or abs(vis/(n*L)-v["mean_visits"])>1e-12:raise ValueError("actual visits")
                    if abs(v["fallback"]-c[3]/(n*L))>1e-12:raise ValueError("fallback")
                    u=v["correct"]+f*v["fallback"]-p*(v["mean_visits"]-1)
                    err=abs(u-v["utility"]);max_error=max(max_error,err)
                    if err>1e-12:raise ValueError("utility identity")
                    if a in GUARDED:
                        if v["max_debt_units"]>B or v["utility"]<rows["pooled"]["utility"]-B/(25*L)-1e-12:raise ValueError("budget bound")
                        guarded+=1
                    if a.startswith("student_") and (not 0<=v["teacher_agreement"]<=1 or not 0<=v["illegal_head_proposals_masked"]<=n*L):raise ValueError("student audit")
                    if a in TIMED and (len(v["timings"])!=3 or min(v["timings"])<=0 or abs(st.median(v["timings"])-v["median_cpu_seconds"])>1e-12):raise ValueError("timing")
                    count+=1
    done=[r for r in roster.values() if r["status"]=="development_completed"]
    def metric(r,a,k="utility",splits=SPLITS,schedules=SCHEDULES):
        return st.mean(r["splits"][s][q][a][k] for s in splits for q in schedules)
    fields=("utility","correct","fallback","mean_visits","mean_debt_units","tail_p10")
    summary={a:{**{k:st.mean(metric(r,a,k) for r in done) for k in fields},
                "seen":st.mean(metric(r,a,splits=SPLITS[:2]) for r in done),
                "novel":st.mean(metric(r,a,splits=SPLITS[2:]) for r in done),
                "worst_cell":min(st.mean(r["splits"][s][q][a]["utility"] for r in done) for s in SPLITS for q in SCHEDULES),
                "max_debt_units":max(r["splits"][s][q][a]["max_debt_units"] for r in done for s in SPLITS for q in SCHEDULES)}
             for a in ARMS} if done else {}
    if done:
        for a in TIMED:summary[a]["cpu_seconds"]=st.mean(metric(r,a,"median_cpu_seconds") for r in done)
        for a in ("student_full","student_myopic","student_shuffled"):
            summary[a]["teacher_agreement"]=st.mean(metric(r,a,"teacher_agreement") for r in done)
    cells={s:{k:{a:st.mean(r["splits"][s][k][a]["utility"] for r in done) for a in ARMS}
              for k in SCHEDULES} for s in SPLITS} if done else {}
    pairs=[{"seed":r["seed"],
            "selected_seen_two6_gain":metric(r,"selected",splits=SPLITS[:2],schedules=("two6",))-metric(r,"pooled",splits=SPLITS[:2],schedules=("two6",)),
            "selected_macro_minus_pooled":metric(r,"selected")-metric(r,"pooled"),
            "selected_novel_minus_closed":metric(r,"selected",splits=SPLITS[2:])-metric(r,"closed",splits=SPLITS[2:]),
            "full_minus_teacher":metric(r,"student_full")-metric(r,"selected"),
            "full_seen_two6_gain":metric(r,"student_full",splits=SPLITS[:2],schedules=("two6",))-metric(r,"pooled",splits=SPLITS[:2],schedules=("two6",)),
            "full_minus_myopic":metric(r,"student_full")-metric(r,"student_myopic"),
            "full_minus_shuffled":metric(r,"student_full")-metric(r,"student_shuffled")} for r in done]
    def avg(k):return st.mean(p[k] for p in pairs) if pairs else None
    def paired(k,floor):return len(done)==4 and avg(k)>=floor and sum(p[k]>0 for p in pairs)>=3
    teacher={"all_four":len(done)==4,
             "development_retention":len(done)==4 and all(not r["calibration"]["selection_fallback_to_fixed"] for r in done),
             "seen_gain":paired("selected_seen_two6_gain",.05),
             "macro_floor":len(done)==4 and avg("selected_macro_minus_pooled")>=-.005,
             "novel_gain":paired("selected_novel_minus_closed",.02)}
    student={"all_four":len(done)==4,"teacher_parity":len(done)==4 and avg("full_minus_teacher")>=-.01,
             "seen_gain":len(done)==4 and avg("full_seen_two6_gain")>=.05,
             "myopic_gain":paired("full_minus_myopic",.005),"shuffled_gain":paired("full_minus_shuffled",.005),
             "budget":len(done)==4 and guarded>0}
    return {"campaign":"CSM-19-audit","roster":{str(s):roster[s]["status"] if s in roster else "missing" for s in SEEDS},
            "completed":len(done),"rows_audited":count,"guarded_rows":guarded,"max_utility_error":max_error,
            "summary":summary,"cells":cells,"pairs":pairs,
            "conditions":{"teacher":teacher,"student":student},
            "screens":{"teacher":all(teacher.values()),"student":all(student.values())},
            "scope":"Arithmetic audit of selected native execution and fitted-model student distillation; no model rerun, no service or statistical confirmation claim."}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipts",nargs="+",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    a.out.write_text(json.dumps(audit([json.loads(f.read_text()) for f in a.receipts]),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":main()
