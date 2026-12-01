"""CSM-17: native task-feedback exploration versus paid inspection.

Public synthetic development on frozen tied LoopedChase cores. The policy
receives only the public query schedule, the selected diagnostic observation,
and the verifier result of its chosen answer. No external actions.
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import csm13_anytime as c13
import csm16_active_native as c16
import csm16b_posterior as c16b
from csm11_native_bpd import BPD_REV, import_native

SEEDS=(503,509,521,523)
NODES=8
PRICE=.04
FALLBACK=.68
L=6
N=48
SCHEDULES={"balanced":(0,1,2,0,1,2),"hard":(1,2,1,2,1,2),
           "depth_two":(1,1,1,1,1,1),"depth_three":(2,2,2,2,2,2)}
SPLITS=("seen_short","seen_long","unseen_short","unseen_long")
PROBES=("two","clean_pair","native","rotated","sham")
COSTS={a:c16b.VISITS[c16b.PROBES.index(a)] for a in PROBES}
PRIOR=(.25,)*4
ARMS=("pooled","greedy","first_depth_two","first_hard_query",
      "optimal","fixed_two","fixed_clean_pair","fixed_native","fixed_rotated",
      "fixed_sham","active_two","active_clean_pair","active_native",
      "active_rotated","active_sham","active_all")


def seen_graphs(pool):
    return {c16.graph_key(x) for p in pool.values()
            for x in torch.cat((p["x"],p["probe"]),1).flatten(0,1)}


def make_data(prior,earlier):
    # Exhaust the finite support explicitly instead of rejection sampling
    # indefinitely as the graph universe fills.
    seen={c16.graph_key(x) for p in prior.values() for x in p["x"]}
    seen|=seen_graphs(c16.make_cohorts(prior))
    seen|=seen_graphs(earlier)
    before=len(seen)
    rng=random.Random(171701)
    short,long=[],[]
    for perm in itertools.permutations(range(NODES)):
        if perm in seen:continue
        starts=[[],[]]
        for s in range(NODES):
            c=1;q=perm[s]
            while q!=s:q=perm[q];c+=1
            starts[int(c>=7)].append(s)
        if starts[1]:long.append((perm,starts[1],starts[0]))
        if starts[0]:short.append((perm,starts[0],starts[1]))
    rng.shuffle(short);rng.shuffle(long)
    def sample(is_long,k):
        pool=long if is_long else short
        while pool:
            perm,starts,_=pool.pop()
            if perm not in seen:break
        else:raise RuntimeError("insufficient disjoint graph support")
        seen.add(perm)
        s=rng.choice(starts);order=list(range(NODES));rng.shuffle(order)
        x=torch.tensor([v for a in order for v in (a,perm[a])]+[NODES+k,s])
        edges={int(a):int(b) for a,b in x[:-2].reshape(NODES,2)}
        expected=via=s
        for _ in range(k+1):expected=perm[expected];via=edges[via]
        if expected!=via:raise AssertionError("independent graph verifier")
        return x,expected
    out={}
    # Reserve scarce long-cycle graph identities first.
    for split in ("seen_long","unseen_long","seen_short","unseen_short"):
        for name,ks in SCHEDULES.items():
            xs,ys,ps,ms=[],[],[],[]
            for i in range(N):
                pairs=[sample(split.endswith("long"),k) for k in ks]
                probes=[sample(split.endswith("long"),2)[0] for _ in range(2)]
                xs.append(torch.stack([x for x,y in pairs]))
                ys.append(torch.tensor([y for x,y in pairs]))
                ps.append(torch.stack(probes))
                ms.append(4+i%2 if split.startswith("unseen") else i%4)
            out[split,name]={"x":torch.stack(xs),"y":torch.stack(ys),
                             "probe":torch.stack(ps),"mode":torch.tensor(ms)}
    if len(seen)!=before+len(SPLITS)*len(SCHEDULES)*N*(L+2):
        raise AssertionError("graph overlap")
    return out,before


def increment(code,k,a,r):
    # 3 bits per count, horizon six prevents overflow.
    return code+(1<<(3*(2*(3*k+a)+r)))


class Plan:
    """Exact count-state finite-horizon expectation in the fitted model.

    Unnormalized posterior mass is passed into the recursion. Each history
    count vector has a unique likelihood, independent of observation order.
    Values are joint-mass weighted; no future test labels are used.
    """
    def __init__(self,table,ks,prior):
        self.ks=ks
        self.prior=tuple(prior)
        self.memo={}
        self.table=tuple(tuple(tuple(float(x) for x in a) for a in m) for m in table)
        self.like={(k,a,r):tuple(self.table[m][k][a] if r else 1-self.table[m][k][a]
                                  for m in range(4))
                   for k in range(3) for a in range(3) for r in (0,1)}
        self.value=self.solve(0,0,self.prior)
    def solve(self,t,code,w):
        if t==L:return 0.
        key=(t,code)
        if key in self.memo:return self.memo[key][0]
        k=self.ks[t];z=sum(w)
        q=[]
        for a in range(3):
            p=self.like[k,a,1]
            immediate=sum(x*y for x,y in zip(w,p))-PRICE*a*z
            w0=tuple(x*y for x,y in zip(w,self.like[k,a,0]))
            w1=tuple(x*y for x,y in zip(w,p))
            q.append(immediate+self.solve(t+1,increment(code,k,a,0),w0)
                     +self.solve(t+1,increment(code,k,a,1),w1))
        q.append(FALLBACK*z+self.solve(t+1,code,w))
        best=max(range(4),key=lambda a:(q[a],-a))
        self.memo[key]=(q[best],best)
        return q[best]
    def act(self,t,code):
        return self.memo[t,code][1]


def compile_plans(table,models):
    t=time.process_time();plans={};choices={};receipt={}
    table=table.tolist()
    for name,ks in SCHEDULES.items():
        plans[name]={"none":Plan(table,ks,PRIOR)}
        base=plans[name]["none"].value
        vals={"none":base}
        for probe in PROBES:
            likelihood=models[probe]["likelihood"].tolist()
            v=-PRICE*COSTS[probe]
            for cat in range(4):
                mass=tuple(PRIOR[m]*likelihood[m][cat] for m in range(4))
                prob=sum(mass)
                p=tuple(x/prob for x in mass)
                plan=Plan(table,ks,p)
                plans[name][probe,cat]=plan
                v+=prob*plan.value
            vals[probe]=v
        choices[name]={p:max(("none",p),key=lambda a:(vals[a],-COSTS.get(a,0))) for p in PROBES}
        choices[name]["all"]=max(vals,key=lambda a:(vals[a],-COSTS.get(a,0)))
        pooled=sum(max(FALLBACK,*[sum(table[m][k][a] for m in range(4))/4-PRICE*a
                                   for a in range(3)]) for k in ks)
        known=sum(sum(max(FALLBACK,*[table[m][k][a]-PRICE*a for a in range(3)])
                      for m in range(4))/4 for k in ks)
        if not pooled-1e-10<=base<=known+1e-10:
            raise AssertionError("exact planning value bounds")
        receipt[name]={"pooled":pooled/L,"optimal":base/L,"known":known/L,
                       "probe_values":{p:v/L for p,v in vals.items()},
                       "chosen":choices[name],
                       "states":sum(len(p.memo) for p in plans[name].values()),
                       "first_action":plans[name]["none"].act(0,0)}
    return plans,choices,receipt,time.process_time()-t


@torch.no_grad()
def audit_bank(core,p):
    # Full clean counterfactual trajectory only for independent evaluation.
    z,_=c16.roll(core,p["x"].flatten(0,1),p["mode"].repeat_interleave(L))
    return z.reshape(N,L,3,NODES)


@torch.no_grad()
def live(core,bpd,ci,rotation,p,table,models,plans,choices,name,arm,audit=None):
    started=time.process_time()
    ks=SCHEDULES[name];n=len(p["x"])
    if arm.startswith("fixed_"):
        probe=arm[6:]
    elif arm.startswith("active_"):
        probe=choices[name][arm[7:]]
    else:probe="none"
    probe_vis=0;dose={}
    cats=None
    w=torch.full((n,4),.25,dtype=torch.double)
    if probe!="none":
        features,probe_vis,dose=c16b.one_probe(core,bpd,ci,rotation,p,probe)
        if probe_vis!=n*COSTS[probe]:raise AssertionError("actual probe visits")
        cats=models[probe]["predict"](features).argmax(1)
        w=c16b.normalized(w*models[probe]["likelihood"][:,cats].T)
    use_plan=arm=="optimal" or arm.startswith(("fixed_","active_"))
    plan_bank=plans[name]
    pp=([plan_bank[probe,int(c)] for c in cats] if probe!="none" else
        [plan_bank["none"]]*n) if use_plan else None
    codes=[0]*n
    gross=torch.zeros(n,dtype=torch.double)
    total_cost=torch.zeros(n,dtype=torch.double)
    task_vis=0;actions=[];outcomes=[]
    explored=False
    for t,k in enumerate(ks):
        query=torch.full((n,),k,dtype=torch.long)
        if use_plan:
            a=torch.tensor([pp[i].act(t,codes[i]) for i in range(n)])
        elif arm=="reference":
            a=c16b.action_values(table,F.one_hot(p["mode"],4).double(),query).argmax(1)
        else:
            a=c16b.action_values(table,w,query).argmax(1)
            if not explored and ((arm=="first_depth_two" and k==1) or (arm=="first_hard_query" and k>=1)):
                a=torch.full_like(a,k);explored=True
        r,vis,ans=c16b.execute_task(core,p["x"][:,t],p["mode"],a,p["y"][:,t])
        if audit is not None:
            expected=audit[torch.arange(n),t,a.clamp_max(2)].argmax(1)
            if not torch.equal(ans[a!=3],expected[a!=3]):
                raise AssertionError("selected task parity")
        task_vis+=vis;gross+=r
        total_cost+=PRICE*torch.where(a==3,torch.zeros_like(a),a).double()
        actions.append(a);outcomes.append(r)
        if use_plan:
            for i,(act,ret) in enumerate(zip(a.tolist(),r.tolist())):
                if act!=3:codes[i]=increment(codes[i],k,act,int(ret))
        elif arm not in ("pooled","reference"):
            ii=(a!=3).nonzero(as_tuple=True)[0]
            if len(ii):
                prob=table[:,query[ii],a[ii]].T
                like=torch.where(r[ii,None]==1,prob,1-prob)
                w[ii]=c16b.normalized(w[ii]*like)
    elapsed=time.process_time()-started
    a=torch.stack(actions,1);r=torch.stack(outcomes,1)
    u=(gross-total_cost-PRICE*COSTS.get(probe,0))/L
    if task_vis!=int(torch.where(a==3,torch.ones_like(a),a+1).sum()):
        raise AssertionError("actual task visits")
    result={"utility":float(u.mean()),"gross":float(r.mean()),
            "correct_fraction":float((r==1).double().mean()),
            "fallback_fraction":float((a==3).double().mean()),
            "mean_task_visits":task_vis/(n*L),"mean_probe_visits":probe_vis/(n*L),
            "executed_task_visits":task_vis,"executed_probe_visits":probe_vis,
            "probe":probe,"acquisition_count":n if probe!="none" else 0,
            "action_counts":torch.bincount(a.flatten(),minlength=4).tolist(),
            "first_action_counts":torch.bincount(a[:,0],minlength=4).tolist(),
            "by_task_utility":(r-PRICE*torch.where(a==3,torch.zeros_like(a),a).double()).mean(0).tolist(),
            "by_mode":{c16.MODES[int(m)]:float(u[p["mode"]==m].mean()) for m in p["mode"].unique()},
            "cohort_utility":u.tolist(),"cpu_seconds":elapsed,"dose":dose}
    if abs(result["utility"]-result["gross"]+PRICE*(result["mean_task_visits"]-1+result["mean_probe_visits"]))>1e-10:
        raise AssertionError("utility identity")
    return result


def run(checkout,seed):
    torch.set_num_threads(2)
    native,digest=import_native(checkout)
    prior=c13.data()
    core,sft=c13.fit_core(native,prior["warm"],seed,"clamped_hop")
    core_hash=digest(core)
    competence=float(c13.bank(core,prior["competence"])["reward"][:,-1].mean())
    out={"campaign":"CSM-17","seed":seed,"core":sft,"core_checkpoint":core_hash,
         "competence":competence,"bpd_revision":BPD_REV,"price":PRICE,"fallback":FALLBACK,
         "n":N,"horizon":L,"schedules":SCHEDULES,"probe_costs":COSTS}
    if competence<.90:return {**out,"status":"HOLD_competence"}
    earlier,_=c16b.make_data(prior)
    # Refit on the registered CSM-16B fitting cohorts against this exact
    # recreated checkpoint. Old table hashes are not assumed transferable.
    r,_=c16b.task_bank(core,earlier["train"])
    table=c16b.fit_tables(r,earlier["train"])
    out["table"]=table.tolist()
    started=time.process_time()
    bpd,ci,fit=c16.fit_bpd(native,core,prior["warm"]["x"],prior["competence"]["x"],seed,digest)
    out["factor_fit"]=fit;out["factor_fit_cpu_seconds"]=time.process_time()-started
    if fit["relative_residual"]>.10 or fit["final_kl"]>.50:return {**out,"status":"HOLD_fidelity"}
    v=bpd.wrappers[c16.SITE].V[:,ci].detach()
    rng=torch.Generator().manual_seed(seed+16002)
    rotation=torch.randn(v.shape,generator=rng)
    rotation-=v*(rotation@v)/v.square().sum().clamp_min(1e-12)
    rotation/=rotation.norm().clamp_min(1e-12)
    models=c16b.fit_observation_models(core,bpd,ci,rotation,earlier)
    out["observation_models"]={a:models[a]["receipt"] for a in PROBES}
    plans,choices,info,compile_seconds=compile_plans(table,models)
    out["planning"]=info;out["planning_cpu_seconds"]=compile_seconds
    data,excluded=make_data(prior,earlier)
    out["excluded_graphs"]=excluded
    out["new_graphs"]=len(data)*N*(L+2)
    out["splits"]={}
    for split in SPLITS:
        out["splits"][split]={}
        for name in SCHEDULES:
            p=data[split,name];bank=audit_bank(core,p)
            rows={}
            arms=list(ARMS)+(["reference"] if split.startswith("seen") else [])
            for arm in arms:
                row=live(core,bpd,ci,rotation,p,table,models,plans,choices,name,arm,bank)
                if arm in ("pooled","greedy","first_depth_two","optimal","fixed_native","active_all"):
                    samples=[]
                    for _ in range(3):
                        timed=live(core,bpd,ci,rotation,p,table,models,plans,choices,name,arm)
                        if abs(timed["utility"]-row["utility"])>1e-12 or timed["executed_task_visits"]!=row["executed_task_visits"] or timed["executed_probe_visits"]!=row["executed_probe_visits"]:
                            raise AssertionError("timed path differs")
                        samples.append(timed["cpu_seconds"])
                    row["timings"]=samples;row["median_cpu_seconds"]=statistics.median(samples)
                rows[arm]=row
            out["splits"][split][name]=rows
    out["checks"]={"core_frozen":digest(core)==core_hash,"factors_frozen":digest(bpd)==fit["checkpoint"],
                   "graphs_disjoint":True,"selected_task_parity":True,"actual_probe_visits":True,
                   "fixed_model_value_bounds":True}
    if not all(out["checks"].values()):raise AssertionError("qualification")
    out["status"]="development_completed"
    out["scope"]="Public synthetic native tied transformer and injected carry faults; fixed finite-horizon model fitted on previous train graphs; fresh graph-disjoint live policy evaluation, symbolic fallback and visit costs, cached-plan CPU timing separate from compilation; no pretrained model or external action."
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
    # Artifacts retain full cohort utility vectors. Split log records avoid
    # truncation of the single native result line by log collectors.
    splits=r.pop("splits",{})
    print("CSM17_META="+json.dumps(r,allow_nan=False),flush=True)
    for s,cells in splits.items():
        for name,rows in cells.items():
            for v in rows.values():v.pop("cohort_utility",None)
            print("CSM17_CELL="+json.dumps({"seed":a.seed,"split":s,"schedule":name,"rows":rows},allow_nan=False),flush=True)


if __name__=="__main__":main()
