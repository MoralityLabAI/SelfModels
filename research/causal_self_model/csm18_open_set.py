"""CSM-18: open-set beliefs and pathwise regret-budgeted native exploration.

Public synthetic carry-fault study. Novel fault mechanisms are held out of
proxy fitting and calibration. No core update, external action or deployment.
"""
from __future__ import annotations
import argparse
import itertools
import json
import math
import random
import statistics as st
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import csm13_anytime as c13
import csm16_active_native as c16
import csm16b_posterior as c16b
import csm17_native_exploration as c17
from csm11_native_bpd import BPD_REV, import_native
from csm12_depth_self_head import first_state, one_visit

SEEDS=c17.SEEDS
SCHEDULES=c17.SCHEDULES
L=6
N=16
DEV_N=24
PROXY_N=64
NODES=8
PRICE=.04
FALLBACK=.68
# Integer reward/cost units avoid cumulative floating debt ambiguity:
# correctness=25, fallback=17, additional visit=1.
SCALE=25
BASE=17
BUDGETS=(19,38,57)  # .76,1.52,2.28 absolute per cohort
RHOS=(.10,.25,.50)
SPLITS=("seen_short","seen_long","novel_short","novel_long")
DEVS=("dev_known","dev_proxy")
MODES=(*c16.MODES,"token_shift","carry_negation")
ARMS=("pooled","greedy","closed","restricted_closed","first_failure",
      "budget_fixed","budget_calibrated","open_fixed","open_calibrated",
      "open_budget_fixed","open_budget_calibrated","surprise_calibrated",
      "selected")


def make_data(prior,old,previous):
    seen={c16.graph_key(x) for p in prior.values() for x in p["x"]}
    seen|=c17.seen_graphs(c16.make_cohorts(prior))
    seen|=c17.seen_graphs(old)
    seen|=c17.seen_graphs(previous)
    before=len(seen)
    rng=random.Random(181701)
    short,long=[],[]
    for perm in itertools.permutations(range(NODES)):
        if perm in seen:continue
        starts=[[],[]]
        for s in range(NODES):
            c=1;q=perm[s]
            while q!=s:q=perm[q];c+=1
            starts[int(c>=7)].append(s)
        if starts[1]:long.append((perm,starts[1]))
        if starts[0]:short.append((perm,starts[0]))
    support={"short":len(short),"long":len(long),"total":40320-before}
    rng.shuffle(short);rng.shuffle(long)
    def sample(is_long,k):
        pool=long if is_long else short
        while pool:
            perm,starts=pool.pop()
            if perm not in seen:break
        else:raise RuntimeError("insufficient fresh graph support")
        seen.add(perm)
        s=rng.choice(starts);order=list(range(NODES));rng.shuffle(order)
        x=torch.tensor([v for a in order for v in (a,perm[a])]+[NODES+k,s])
        edges={int(a):int(b) for a,b in x[:-2].reshape(NODES,2)}
        direct=via=s
        for _ in range(k+1):direct=perm[direct];via=edges[via]
        if direct!=via:raise AssertionError("independent graph replay")
        return x,direct
    def cohort(n,ks,modes,is_long):
        xs,ys,ms=[],[],[]
        for i in range(n):
            pairs=[sample(is_long,k) for k in ks]
            xs.append(torch.stack([x for x,y in pairs]))
            ys.append(torch.tensor([y for x,y in pairs]))
            ms.append(modes[i%len(modes)])
        return {"x":torch.stack(xs),"y":torch.stack(ys),"mode":torch.tensor(ms)}
    data={}
    # Reserve limited remaining long-cycle graph identities first.
    for split in ("seen_long","novel_long","seen_short","novel_short"):
        modes=(0,1,2,3) if split.startswith("seen") else (6,7)
        for name,ks in SCHEDULES.items():
            data[split,name]=cohort(N,ks,modes,split.endswith("long"))
    for split in DEVS:
        modes=(0,1,2,3) if split=="dev_known" else (4,5)
        for name,ks in SCHEDULES.items():
            data[split,name]=cohort(DEV_N,ks,modes,False)
    proxy=cohort(2*PROXY_N,SCHEDULES["balanced"],(4,5),False)
    added=(len(SPLITS)*len(SCHEDULES)*N+len(DEVS)*len(SCHEDULES)*DEV_N+2*PROXY_N)*L
    if len(seen)!=before+added:raise AssertionError("graph overlap")
    return data,proxy,before,added,support


def alter(h,mode,t):
    h=c16.alter_carry(h,mode,t)
    if t==0:return h
    h=h.clone()
    # New final-only mechanisms: spatial carry displacement and sign
    # reversal. They are not included in the fitted proxy law bank.
    h[mode==6]=h[mode==6].roll(1,dims=1)
    h[mode==7]=-h[mode==7]
    return h


@torch.no_grad()
def bank(core,p):
    x=p["x"].flatten(0,1);m=p["mode"].repeat_interleave(L)
    e,h=first_state(core,x);zz=[core.readout(h[:,-1])]
    for t in (1,2):
        h=one_visit(core,alter(h,m,t),e)
        zz.append(core.readout(h[:,-1]))
    z=torch.stack(zz,1).reshape(len(p["x"]),L,3,NODES)
    return z.argmax(-1).eq(p["y"][:,:,None]).double(),z


@torch.no_grad()
def execute(core,x,mode,a,y):
    e,h=first_state(core,x);ans=core.readout(h[:,-1]).argmax(1)
    visits=len(x)
    for d in (1,2):
        ix=((a>=d)&(a<3)).nonzero(as_tuple=True)[0]
        if len(ix):
            h[ix]=one_visit(core,alter(h[ix],mode[ix],d),e[ix])
            ans[ix]=core.readout(h[ix,-1]).argmax(1)
            visits+=len(ix)
    r=ans.eq(y).long()
    r=torch.where(a==3,torch.full_like(r,-1),r)
    if visits!=int(torch.where(a==3,torch.ones_like(a),a+1).sum()):
        raise AssertionError("selected recurrence count")
    return r,ans,visits


def fit_proxy(reward,p):
    table=torch.empty(2,3,3,dtype=torch.double)
    k=p["x"][:,:,-2]-NODES
    for m in (4,5):
        for j in range(3):
            r=reward[(p["mode"][:,None]==m)&(k==j)]
            table[m-4,j]=(r.sum(0)+.5)/(len(r)+1)
    return table


def increment(code,k,a,r):return c17.increment(code,k,a,r)


def debt(code):
    # Debt versus fallback on hard queries only, in exact integer units.
    # A success earns 8-a units of credit, a failure costs 17+a.
    v=0
    for k in (1,2):
        for a in range(3):
            fail=(code>>(3*(2*(3*k+a))))&7
            win=(code>>(3*(2*(3*k+a)+1)))&7
            v+=fail*(BASE+a)+win*(BASE+a-SCALE)
    return v


class Plan:
    """Exact expected utility in the declared finite model with a pathwise
    restriction on legal exploration. The packed count state determines
    both likelihood and cumulative hard-task regret.
    """
    def __init__(self,table,ks,rho=0.,budget=None,restricted=True,guard=None):
        self.table=table.tolist()
        self.ks=ks;self.budget=budget;self.restricted=restricted;self.guard=guard
        self.n=len(self.table)
        self.prior=tuple([(1-rho)/4]*4+([rho/(self.n-4)]*(self.n-4) if self.n>4 else []))
        if abs(sum(self.prior)-1)>1e-12:raise AssertionError("prior")
        self.like={(k,a,r):tuple(self.table[m][k][a] if r else 1-self.table[m][k][a]
                                  for m in range(self.n))
                   for k in range(3) for a in range(3) for r in (0,1)}
        self.memo={};self.value=self.solve(0,0,self.prior)
    def legal(self,t,code,w):
        k=self.ks[t]
        if k==0 and self.restricted:return (0,)
        # Restrict only hard tasks. Unknown posterior is not a confidence
        # guarantee; the debt constraint is independent of it.
        if k>0 and self.guard is not None and sum(w[4:])/sum(w)>=self.guard:
            return (3,)
        if k>0 and self.budget is not None:
            d=debt(code)
            return tuple([a for a in range(3) if d+BASE+a<=self.budget]+[3])
        return (0,1,2,3)
    def solve(self,t,code,w):
        if t==L:return 0.
        key=t,code
        if key in self.memo:return self.memo[key][0]
        k=self.ks[t];z=sum(w);q={}
        for a in self.legal(t,code,w):
            if a==3:
                q[a]=FALLBACK*z+self.solve(t+1,code,w)
            else:
                p=self.like[k,a,1]
                w1=tuple(x*y for x,y in zip(w,p))
                w0=tuple(x*y for x,y in zip(w,self.like[k,a,0]))
                q[a]=sum(w1)-PRICE*a*z+self.solve(t+1,increment(code,k,a,0),w0)+self.solve(t+1,increment(code,k,a,1),w1)
        best=max(q,key=lambda a:(q[a],-a))
        self.memo[key]=(q[best],best)
        return q[best]
    def act(self,t,code):return self.memo[t,code][1]


def compile_bank(known,proxy):
    full=torch.cat((known,proxy),0)
    configs={"closed":(0.,None,False,None),"restricted_closed":(0.,None,True,None)}
    for b in BUDGETS:configs[f"budget_{b}"]=(0.,b,True,None)
    for rho in RHOS:
        configs[f"open_{rho}"]=(rho,None,True,None)
        for b in BUDGETS:
            configs[f"combined_{rho}_{b}"]=(rho,b,True,None)
    for th in (.35,.5,.75):
        configs[f"surprise_{th}"]=(.25,None,True,th)
    started=time.process_time()
    plans={}
    for label,(rho,b,res,guard) in configs.items():
        plans[label]={k:Plan(full if rho else known,ks,rho,b,res,guard)
                      for k,ks in SCHEDULES.items()}
    if any(plans["restricted_closed"][k].value>plans["closed"][k].value+1e-10 for k in SCHEDULES):
        raise AssertionError("restricted bound")
    for b in BUDGETS:
        if any(plans[f"budget_{b}"][k].value>plans["restricted_closed"][k].value+1e-10 for k in SCHEDULES):
            raise AssertionError("budget bound")
    return plans,configs,time.process_time()-started


def evaluate(core,p,known,plans,schedule,kind,z=None,precomputed=None):
    """Use cached labels only for development calibration. Live final
    policies call the native simulator with only the selected depth."""
    ks=SCHEDULES[schedule];n=len(p["x"]);code=[0]*n
    w=torch.full((n,4),.25,dtype=torch.double)
    total=torch.zeros(n,dtype=torch.long);correct=0;fallback=0;visits=0
    failed=torch.zeros(n,dtype=torch.bool)
    actions=[];prefix_max=torch.zeros(n,dtype=torch.long);current_debt=torch.zeros(n,dtype=torch.long)
    started=time.process_time()
    for t,k in enumerate(ks):
        query=torch.full((n,),k,dtype=torch.long)
        if kind in plans:
            pl=plans[kind][schedule]
            a=torch.tensor([pl.act(t,c) for c in code])
        elif kind in ("pooled","greedy","first_failure"):
            a=c16b.action_values(known,w,query).argmax(1)
            if kind=="first_failure":
                # One exploratory depth-two task, then greedy; after any
                # hard failure freeze to fallback on later hard tasks.
                if k==1 and 1 not in ks[:t]:a=torch.where(failed,a,torch.full_like(a,1))
                if k>0:a=torch.where(failed,torch.full_like(a,3),a)
        else:raise ValueError(kind)
        if precomputed is None:
            r,ans,v=execute(core,p["x"][:,t],p["mode"],a,p["y"][:,t])
            if z is not None:
                expected=z[torch.arange(n),t,a.clamp_max(2)].argmax(1)
                if not torch.equal(ans[a!=3],expected[a!=3]):raise AssertionError("live parity")
        else:
            r=precomputed[torch.arange(n),t,a.clamp_max(2)].long()
            r=torch.where(a==3,torch.full_like(r,-1),r)
            v=int(torch.where(a==3,torch.ones_like(a),a+1).sum())
        visits+=v;correct+=int((r==1).sum());fallback+=int((a==3).sum())
        u=torch.where(a==3,torch.full_like(a,BASE),SCALE*r-a)
        total+=u;actions.append(a)
        if k>0:
            current_debt+=BASE-u
            prefix_max=torch.maximum(prefix_max,current_debt)
            failed|=(r==0)
        if kind in plans:
            for i,(act,y) in enumerate(zip(a.tolist(),r.tolist())):
                if act!=3:code[i]=increment(code[i],k,act,y)
            pl=plans[kind][schedule]
            if pl.budget is not None:
                if int(prefix_max.max())>pl.budget or any(debt(c)!=int(d) for c,d in zip(code,current_debt)):
                    raise AssertionError("pathwise regret budget")
        elif kind!="pooled":
            idx=(a!=3).nonzero(as_tuple=True)[0]
            if len(idx):
                prob=known[:,query[idx],a[idx]].T
                w[idx]=c16b.normalized(w[idx]*torch.where(r[idx,None]==1,prob,1-prob))
    cpu=time.process_time()-started
    a=torch.stack(actions,1)
    utility=total.double()/(SCALE*L)
    hard_debt=current_debt.double()/SCALE
    return {"utility":float(utility.mean()),"correct_fraction":correct/(n*L),
            "fallback_fraction":fallback/(n*L),"mean_visits":visits/(n*L),
            "executed_visits":visits,"actions":torch.bincount(a.flatten(),minlength=4).tolist(),
            "first_actions":torch.bincount(a[:,0],minlength=4).tolist(),
            "mean_hard_regret":float(hard_debt.mean()),"max_prefix_hard_regret":float(prefix_max.max()/SCALE),
            "hard_regret_positive_fraction":float((current_debt>0).double().mean()),
            "utility_p10":float(torch.quantile(utility,.1)),
            "by_mode":{MODES[int(m)]:float(utility[p["mode"]==m].mean()) for m in p["mode"].unique()},
            "cohort_utility":utility.tolist(),"cpu_seconds":cpu}


def calibrate(core,data,banks,known,plans,configs):
    scores={}
    for label in ["pooled",*configs]:
        values={}
        for split in DEVS:
            values[split]={}
            for k in SCHEDULES:
                row=evaluate(core,data[split,k],known,plans,k,label,precomputed=banks[split,k])
                values[split][k]=row["utility"]
        seen=st.mean(values["dev_known"].values());unknown=st.mean(values["dev_proxy"].values())
        scores[label]={"seen":seen,"proxy":unknown,"macro":(seen+unknown)/2,
                       "seen_depth_two":values["dev_known"]["depth_two"],"cells":values}
    base=scores["pooled"];closed=scores["closed"]
    floor=base["seen_depth_two"]+.5*max(0.,closed["seen_depth_two"]-base["seen_depth_two"])
    # Freeze selection on development. Include no-change only as explicit
    # conservative comparator if no candidate preserves the opportunity.
    def pick(labels):
        eligible=[x for x in labels if scores[x]["seen_depth_two"]>=floor and scores[x]["seen"]>=base["seen"]-.005]
        if not eligible:return "pooled"
        return max(eligible,key=lambda x:(scores[x]["macro"],scores[x]["seen_depth_two"],x))
    selected={"budget":pick([x for x in configs if x.startswith("budget_")]),
              "open":pick([x for x in configs if x.startswith("open_")]),
              "combined":pick([x for x in configs if x.startswith("combined_")]),
              "surprise":pick([x for x in configs if x.startswith("surprise_")])}
    selected["all"]=pick(list(dict.fromkeys(selected.values())))
    return {"scores":scores,"seen_depth_two_floor":floor,"selected":selected}


def run(checkout,seed):
    torch.set_num_threads(2)
    native,digest=import_native(checkout)
    prior=c13.data();core,sft=c13.fit_core(native,prior["warm"],seed,"clamped_hop")
    checkpoint=digest(core)
    competence=float(c13.bank(core,prior["competence"])["reward"][:,-1].mean())
    out={"campaign":"CSM-18","seed":seed,"core":sft,"checkpoint":checkpoint,
         "competence":competence,"bpd_revision":BPD_REV,"n":N,"dev_n":DEV_N,"proxy_n_per_mode":PROXY_N,
         "horizon":L,"price":PRICE,"fallback":FALLBACK,"schedules":SCHEDULES}
    if competence<.9:return {**out,"status":"HOLD_competence"}
    old,_=c16b.make_data(prior)
    previous,_=c17.make_data(prior,old)
    data,proxy,excluded,added,support=make_data(prior,old,previous)
    out.update({"excluded_graphs":excluded,"new_graphs":added,"remaining_support_before_sampling":support})
    tr,_=c16b.task_bank(core,old["train"])
    known=c16b.fit_tables(tr,old["train"])
    # Guarantee applies only if pooled chooses depth one for easy queries
    # and modeled fallback for both hard query types. Verify from train.
    base=c16b.action_values(known,torch.full((3,4),.25,dtype=torch.double),torch.arange(3)).argmax(1).tolist()
    if base!=[0,3,3]:return {**out,"status":"HOLD_baseline","pooled_actions":base}
    pr,_=bank(core,proxy);pt=fit_proxy(pr,proxy)
    out.update({"known_table":known.tolist(),"proxy_table":pt.tolist(),"pooled_actions":base})
    plans,configs,compile_cpu=compile_bank(known,pt)
    out["compile_cpu_seconds"]=compile_cpu
    out["compiled_states"]=sum(len(v.memo) for row in plans.values() for v in row.values())
    out["configs"]={k:{"rho":v[0],"budget":None if v[1] is None else v[1]/SCALE,
                      "restrict_easy":v[2],"unknown_guard":v[3]} for k,v in configs.items()}
    dev_banks={(s,k):bank(core,data[s,k])[0] for s in DEVS for k in SCHEDULES}
    calibration=calibrate(core,data,dev_banks,known,plans,configs);out["calibration"]=calibration
    chosen=calibration["selected"]
    policies={"pooled":"pooled","greedy":"greedy","closed":"closed","restricted_closed":"restricted_closed",
              "first_failure":"first_failure","budget_fixed":"budget_19","budget_calibrated":chosen["budget"],
              "open_fixed":"open_0.25","open_calibrated":chosen["open"],
              "open_budget_fixed":"combined_0.25_19","open_budget_calibrated":chosen["combined"],
              "surprise_calibrated":chosen["surprise"],"selected":chosen["all"]}
    out["policies"]=policies
    out["splits"]={}
    for s in SPLITS:
        out["splits"][s]={}
        for k in SCHEDULES:
            p=data[s,k];_,z=bank(core,p)
            rows={}
            for arm,policy in policies.items():
                row=evaluate(core,p,known,plans,k,policy,z)
                row["policy"]=policy
                if policy in plans:
                    row["model_expected_utility"]=plans[policy][k].value/L
                    row["budget"]=None if plans[policy][k].budget is None else plans[policy][k].budget/SCALE
                if arm in ("pooled","closed","budget_fixed","open_budget_fixed","selected"):
                    samples=[]
                    for _ in range(3):
                        q=evaluate(core,p,known,plans,k,policy)
                        if abs(q["utility"]-row["utility"])>1e-12 or q["executed_visits"]!=row["executed_visits"]:
                            raise AssertionError("timed live parity")
                        samples.append(q["cpu_seconds"])
                    row["timings"]=samples;row["median_cpu_seconds"]=st.median(samples)
                rows[arm]=row
            out["splits"][s][k]=rows
    out["checks"]={"frozen_core":digest(core)==checkpoint,"graph_disjoint":True,"proxy_novel_distinct":True,
                   "actual_selected_visits":True,"counterfactual_parity":True,"budget_checks":True,
                   "pooled_actions_match":True}
    if not all(out["checks"].values()):raise AssertionError("checkpoint guard")
    out["status"]="development_completed"
    out["scope"]="Native tied transformer with deliberately injected synthetic runtime faults; fresh graph-disjoint evaluation; open-mode proxies fitted on earlier fault types but new graphs; exact finite expected-value planning under fitted Bernoulli model; bounded pathwise hard-task regret relative to stipulated fallback; no native BPD acquisition or pretrained-model result."
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bpd-checkout",type=Path,required=True)
    p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    r=run(a.bpd_checkout,a.seed)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    splits=r.pop("splits",{})
    print("CSM18_META="+json.dumps(r,allow_nan=False),flush=True)
    for split,cells in splits.items():
        for name,rows in cells.items():
            for row in rows.values():row.pop("cohort_utility",None)
            print("CSM18_CELL="+json.dumps({"seed":a.seed,"split":split,"schedule":name,"rows":rows},allow_nan=False),flush=True)

if __name__=="__main__":main()
