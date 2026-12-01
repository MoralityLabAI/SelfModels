"""CSM-16B: calibrated finite-mode posterior and physically selective probing.

Fixed synthetic runtime fault fixture; no external actions or model updates.
All evaluation-time inspections execute only the selected trajectories.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from torch.nn import functional as F

import csm13_anytime as c13
import csm16_active_native as c16
from csm11_native_bpd import BPD_REV, import_native, ridge, row_norm
from csm12_depth_self_head import first_state, one_visit

SEEDS=(503,509,521,523)
NODES=8
TASKS=12
LENGTHS=(6,12)
PRICE=.04
FALLBACK=.68
PROBES=("none","first","two","clean3","clean_pair","native","rotated","sham")
VISITS=(0,1,2,3,6,6,6,6)
MODES=c16.MODES
SPECS={
    "train":(160,False,False),"likelihood":(96,False,False),
    "dev_short":(96,False,False),"dev_long":(96,True,False),
    "seen_short":(96,False,False),"seen_long":(96,True,False),
    "unseen_short":(96,False,True),"unseen_long":(96,True,True),
}
TESTS=("seen_short","seen_long","unseen_short","unseen_long")
DEVS=("dev_short","dev_long")
MARGINS=(0.,.01,.025,.05,.10,.25,1.)
TEMPS=(.5,1.,2.)
MIXES=(0.,.05,.20)


def make_data(prior):
    # Exclude all graph identities from both earlier experiments.
    previous=c16.make_cohorts(prior)
    seen={c16.graph_key(x) for p in prior.values() for x in p["x"]}
    for p in previous.values():
        for x in torch.cat((p["x"],p["probe"]),1).flatten(0,1):
            seen.add(c16.graph_key(x))
    before=len(seen)
    rng=torch.Generator().manual_seed(1061701)
    out={}
    for name,(n,long,unseen) in SPECS.items():
        xx,yy,pp,mm=[],[],[],[]
        for i in range(n):
            mode=4+i%2 if unseen else i%4
            xs,ys=[],[]
            for j in range(TASKS+2):
                k=int(torch.randint(1,4,(),generator=rng)) if j<TASKS else 3
                while True:
                    perm=torch.randperm(NODES,generator=rng)
                    key=tuple(perm.tolist())
                    if key in seen:continue
                    start=int(torch.randint(NODES,(),generator=rng))
                    cur=int(perm[start]);cycle=1
                    while cur!=start:cur=int(perm[cur]);cycle+=1
                    if (cycle>=7)!=long:continue
                    seen.add(key);break
                order=torch.randperm(NODES,generator=rng)
                x=torch.cat((torch.stack((order,perm[order]),1).reshape(-1),
                             torch.tensor([NODES+k-1,start])))
                edges={int(a):int(b) for a,b in x[:-2].reshape(-1,2)}
                direct=via=start
                for _ in range(k):direct=int(perm[direct]);via=edges[via]
                if direct!=via:raise AssertionError("independent verifier mismatch")
                xs.append(x);ys.append(direct)
            xx.append(torch.stack(xs[:TASKS]));yy.append(torch.tensor(ys[:TASKS]))
            pp.append(torch.stack(xs[TASKS:]));mm.append(mode)
        out[name]={"x":torch.stack(xx),"y":torch.stack(yy),
                   "probe":torch.stack(pp),"mode":torch.tensor(mm)}
    if len(seen)!=before+sum(n for n,_,_ in SPECS.values())*(TASKS+2):
        raise AssertionError("graph overlap")
    return out,before


@torch.no_grad()
def one_probe(core,bpd,ci,rotation,p,arm):
    """Physically execute only this chosen probe, with independent visit count.

    The mode tensor belongs to the runtime fixture, never the decision model.
    For paired probes only the selected counterfactual is executed.
    """
    x=p["probe"][:,0];mode=p["mode"];n=len(x)
    if arm in ("first","two","clean3"):
        depth={"first":1,"two":2,"clean3":3}[arm]
        z,h=c16.roll(core,x,mode,depth)
        return c16.feature_probe(core,z,h),n*depth,{}
    if arm=="clean_pair":
        a,h=c16.roll(core,x,mode)
        b,k=c16.roll(core,p["probe"][:,1],mode)
        return torch.cat((c16.feature_probe(core,a,h),c16.feature_probe(core,b,k)),1),6*n,{}
    if arm not in ("native","rotated","sham"):raise ValueError(arm)
    w=bpd.wrappers[c16.SITE];target=bpd.target_model;capture={}
    def record(mod,args,out):
        if mod.calls==2:capture["input"]=args[0].detach().float().clone()
    hook=w.register_forward_hook(record)
    try:
        with bpd.target_capture():clean,h=c16.roll(target,x,mode)
    finally:hook.remove()
    inp=capture["input"];v=w.V[:,ci].detach();u=w.U[ci].detach()
    dose=row_norm(-c16.PROBE_SCALE*(inp@v)[...,None]*u)
    raw=-(inp@rotation)[...,None]*u
    rd=row_norm(raw)
    if bool(((rd<1e-10)&(dose>1e-8)).any()):raise AssertionError("degenerate rotation")
    rotated=raw*(dose/rd.clamp_min(1e-12))[:,None,None]
    measured={}
    def edit(mod,args,out):
        if mod.calls!=2:return out
        if float((args[0].float()-inp).abs().max())>1e-5:
            raise AssertionError("changed pre-probe input")
        dense=F.linear(args[0],mod.W_target.to(args[0]),mod.bias.to(args[0]) if mod.bias is not None else None)
        y=out+rotated.to(out) if arm=="rotated" else out
        measured["dose"]=row_norm((y-dense).float())
        return y
    hook=w.register_forward_hook(edit)
    try:
        with bpd.intervene(c16.SITE,ci,passes={1},mode="add_alpha",
                           scale=-c16.PROBE_SCALE if arm=="native" else 0.):
            z,hh=c16.roll(target,x,mode)
    finally:hook.remove()
    if float((z[:,0]-clean[:,0]).abs().max())>1e-6:
        raise AssertionError("probe changed earlier readout")
    desired=torch.zeros_like(dose) if arm=="sham" else dose
    error=float((measured["dose"]-desired).abs().max())
    relative=float(((measured["dose"]-desired).abs()/desired.clamp_min(1e-5)).max())
    if error>2e-4 or relative>.02:
        raise AssertionError("physical dose mismatch")
    if arm=="sham" and float((z-clean).abs().max())>1e-5:
        raise AssertionError("sham changed output")
    return torch.cat((c16.feature_probe(target,clean,h),c16.feature_probe(target,z,hh)),1),6*n,{"error":error,"relative":relative}


@torch.no_grad()
def task_bank(core,p):
    n=len(p["x"])
    x=p["x"].flatten(0,1);mode=p["mode"].repeat_interleave(TASKS)
    z,_=c16.roll(core,x,mode)
    z=z.reshape(n,TASKS,3,NODES)
    return z.argmax(-1).eq(p["y"][:,:,None]).float(),z


def fit_tables(reward,p):
    """Beta-smoothed task accuracy; no test labels or unknown-mode fit."""
    k=p["x"][:,:,-2]-NODES
    table=torch.empty(4,3,3,dtype=torch.double)
    for m in range(4):
        for j in range(3):
            r=reward[(p["mode"][:,None]==m)&(k==j)].double()
            table[m,j]=(r.sum(0)+.5)/(len(r)+1)
    return table


def fit_observation_models(core,bpd,ci,rotation,data):
    """Train a four-class readout of the deliberately injected fault label.

    A disjoint likelihood pool calibrates P(discrete classifier output | mode).
    Priors and likelihoods are frozen at deployment.
    """
    p,q=data["train"],data["likelihood"]
    targets=F.one_hot(p["mode"],4).double()
    result={}
    for arm in PROBES[1:]:
        t=time.process_time()
        x,n,d=one_probe(core,bpd,ci,rotation,p,arm)
        y,m,e=one_probe(core,bpd,ci,rotation,q,arm)
        model=ridge(x,targets,.1)
        cat=model(y).argmax(1)
        confusion=torch.full((4,4),.5,dtype=torch.double)
        for m0,m1 in zip(q["mode"],cat):confusion[int(m0),int(m1)]+=1
        likelihood=confusion/confusion.sum(1,keepdim=True)
        result[arm]={"predict":model,"likelihood":likelihood,
                     "receipt":{"parameters_per_output":int(x.shape[1]+1),
                     "train_roots":len(x),"likelihood_roots":len(y),
                     "calibration_accuracy":float(cat.eq(q["mode"]).float().mean()),
                     "likelihood":likelihood.tolist(),
                     "executed_probe_visits":n+m,"cpu_seconds":time.process_time()-t,
                     "dose":{k:max(d.get(k,0.),e.get(k,0.)) for k in ("error","relative")}}}
    return result


def normalized(w):return w/w.sum(1,keepdim=True).clamp_min(1e-15)


def update(w,like,temp,mix):
    w=normalized(w*like.clamp_min(1e-12).pow(1/temp))
    return (1-mix)*w+mix/4


def action_values(table,w,k):
    # table[mode,depth_query,action_depth], k zero based.
    acc=torch.einsum("nm,nma->na",w,table[:,k,:].permute(1,0,2))
    q=acc-PRICE*torch.arange(3,dtype=torch.double)
    return torch.cat((q,torch.full_like(q[:,:1],FALLBACK)),1)


def expected_cohort_value(table,w,ks):
    n=len(w)
    v=action_values(table,w[:,None,:].expand(-1,ks.shape[1],-1).reshape(-1,4),ks.reshape(-1))
    return v.max(1).values.reshape(n,-1).sum(1)


def acquisition_scores(table,models,ks,temp,mix):
    n=len(ks);prior=torch.full((n,4),.25,dtype=torch.double)
    base=expected_cohort_value(table,prior,ks)
    q=torch.zeros(n,len(PROBES),dtype=torch.double)
    for i,arm in enumerate(PROBES[1:],1):
        L=models[arm]["likelihood"]
        value=torch.zeros(n,dtype=torch.double)
        # Exact expected one-probe improvement for the fitted categorical
        # model, with a heuristic tempered/shrunk posterior in its policy.
        for j in range(4):
            prob=(prior*L[:,j]).sum(1)
            post=update(prior,L[:,j][None,:],temp,mix)
            value+=prob*expected_cohort_value(table,post,ks)
        q[:,i]=value-base-PRICE*VISITS[i]
    return q


def choose_probe(scores,allowed,margin):
    q=torch.full_like(scores,-1e9);q[:,0]=0
    for arm in allowed:
        i=PROBES.index(arm);q[:,i]=scores[:,i]-margin
    return q.argmax(1)


def subpool(p,idx):return {k:v[idx] for k,v in p.items()}


@torch.no_grad()
def execute_task(core,x,mode,action,y):
    """Execute exactly the selected native row-visits; return only verifier bit.

    Gold target is used here solely by the simulator's independent verifier.
    Fallback is a fixed modeled reward, no external computation.
    """
    e,h=first_state(core,x)
    ans=core.readout(h[:,-1]).argmax(-1)
    n=len(x);vis=n
    for t in (1,2):
        idx=((action>=t)&(action<3)).nonzero(as_tuple=True)[0]
        if len(idx):
            h[idx]=one_visit(core,c16.alter_carry(h[idx],mode[idx],t),e[idx])
            ans[idx]=core.readout(h[idx,-1]).argmax(-1)
            vis+=len(idx)
    r=ans.eq(y).double()
    r=torch.where(action==3,torch.full_like(r,FALLBACK),r)
    if vis!=int(torch.where(action==3,torch.ones_like(action),action+1).sum()):
        raise AssertionError("actual task visit count")
    return r,vis,ans


def initial_posterior(n,selected,categories,models,temp,mix):
    w=torch.full((n,4),.25,dtype=torch.double)
    for i,arm in enumerate(PROBES[1:],1):
        idx=(selected==i).nonzero(as_tuple=True)[0]
        if len(idx):
            cat=categories[idx]
            like=models[arm]["likelihood"][:,cat].T
            w[idx]=update(w[idx],like,temp,mix)
    return w


@torch.no_grad()
def live(core,bpd,ci,rotation,p,table,models,L,policy,temp=1.,mix=0.,margin=0.,allowed=(),feedback=True,audit=None):
    """Policy accesses only query depths, selected probe observation and
    released verifier outcome. Runtime mode is passed only to environment calls.
    """
    start=time.process_time()
    n=len(p["x"]);ks=p["x"][:,:L,-2]-NODES
    if policy=="pooled" or policy=="posterior_no_probe" or policy=="dense" or policy=="query" or policy=="reference":
        selected=torch.zeros(n,dtype=torch.long)
    elif policy.startswith("fixed_"):
        selected=torch.full((n,),PROBES.index(policy[6:]),dtype=torch.long)
    else:
        selected=choose_probe(acquisition_scores(table,models,ks,temp,mix),allowed,margin)
    categories=torch.full((n,),-1,dtype=torch.long)
    probe_vis=0;max_dose=0.;max_rel=0.
    for i,arm in enumerate(PROBES[1:],1):
        idx=(selected==i).nonzero(as_tuple=True)[0]
        if len(idx)==0:continue
        x,vis,d=one_probe(core,bpd,ci,rotation,subpool(p,idx),arm)
        if vis!=len(idx)*VISITS[i]:raise AssertionError("wrong probe visit count")
        cat=models[arm]["predict"](x).argmax(1)
        categories[idx]=cat
        probe_vis+=vis
        max_dose=max(max_dose,d.get("error",0.));max_rel=max(max_rel,d.get("relative",0.))
        if audit is not None and not torch.equal(cat,audit["cat"][arm][idx]):
            # Small float differences in batch reductions can alter a near tie.
            raise AssertionError("selected probe category disagrees with bank")
    if probe_vis!=sum(VISITS[int(i)] for i in selected):raise AssertionError("probe count")
    w=initial_posterior(n,selected,categories,models,temp,mix)
    if policy=="reference":
        if bool((p["mode"]>=4).any()):raise ValueError("untrained mode reference")
        w=F.one_hot(p["mode"],4).double()
    initial=w.clone();gross=torch.zeros(n,dtype=torch.double);task_vis=0
    cost=torch.zeros(n,dtype=torch.double)
    action_rows=[];correct_rows=[]
    for t in range(L):
        k=ks[:,t]
        if policy=="dense":a=torch.full((n,),2,dtype=torch.long)
        elif policy=="query":a=k
        else:a=action_values(table,w,k).argmax(1)
        r,vis,ans=execute_task(core,p["x"][:,t],p["mode"],a,p["y"][:,t])
        if audit is not None:
            expected=audit["z"][torch.arange(n),t,a.clamp_max(2)].argmax(1)
            if not torch.equal(ans[a!=3],expected[a!=3]):raise AssertionError("live task parity")
        task_vis+=vis;gross+=r
        cost+=PRICE*torch.where(a==3,torch.zeros_like(a),a)
        action_rows.append(a);correct_rows.append(r)
        if feedback and policy not in ("pooled","reference","dense","query"):
            idx=(a!=3).nonzero(as_tuple=True)[0]
            if len(idx):
                # Exact chosen-answer success is released only after action.
                pr=table[:,k[idx],a[idx]].T
                like=torch.where(r[idx,None]==1,pr,1-pr)
                w[idx]=update(w[idx],like,temp,mix)
    elapsed=time.process_time()-start
    a=torch.stack(action_rows,1);r=torch.stack(correct_rows,1)
    charged=torch.tensor([VISITS[int(i)] for i in selected],dtype=torch.double)
    per=(gross-cost-PRICE*charged)/L
    correct=float((r==1).double().mean());fallback=float((a==3).double().mean())
    if abs(float(gross.mean()/L)-correct-FALLBACK*fallback)>1e-9:
        raise AssertionError("reward identity")
    if task_vis!=int(torch.where(a==3,torch.ones_like(a),a+1).sum()):
        raise AssertionError("task visits mismatch")
    return {"utility":float(per.mean()),"gross":float(gross.mean()/L),
            "correct_fraction":correct,"fallback_fraction":fallback,
            "executed_task_visits":task_vis,"executed_probe_visits":probe_vis,
            "total_executed_visits":task_vis+probe_vis,"tasks":n*L,
            "mean_task_visits":task_vis/(n*L),"mean_probe_visits":probe_vis/(n*L),
            "acquisition_counts":torch.bincount(selected,minlength=len(PROBES)).tolist(),
            "action_counts":torch.bincount(a.flatten(),minlength=4).tolist(),
            "initial_entropy":float((-(initial*initial.clamp_min(1e-15).log()).sum(1)).mean()),
            "final_entropy":float((-(w*w.clamp_min(1e-15).log()).sum(1)).mean()),
            "cpu_seconds":elapsed,"max_dose_error":max_dose,"max_dose_relative":max_rel,
            "cohort_utility":per.tolist(),
            "by_mode":{MODES[int(m)]:float(per[p["mode"]==m].mean()) for m in p["mode"].unique()}}


@torch.no_grad()
def offline_bank(core,bpd,ci,rotation,p,models):
    # Separate evaluation-only counterfactual bank; never called inside live().
    r,z=task_bank(core,p)
    cats={}
    start=time.process_time()
    for arm in PROBES[1:]:
        x,_,_=one_probe(core,bpd,ci,rotation,p,arm)
        cats[arm]=models[arm]["predict"](x).argmax(1)
    return {"reward":r,"z":z,"cat":cats,"cpu_seconds":time.process_time()-start}


def replay(p,b,table,models,L,policy,temp,mix,margin,allowed,feedback):
    """Calibration uses cached development outcomes; no test data used."""
    n=len(p["x"]);ks=p["x"][:,:L,-2]-NODES
    if policy=="pooled" or policy=="posterior_no_probe":
        selected=torch.zeros(n,dtype=torch.long)
    elif policy.startswith("fixed_"):
        selected=torch.full((n,),PROBES.index(policy[6:]),dtype=torch.long)
    else:selected=choose_probe(acquisition_scores(table,models,ks,temp,mix),allowed,margin)
    cats=torch.full((n,),-1,dtype=torch.long)
    for i,arm in enumerate(PROBES[1:],1):
        idx=selected==i;cats[idx]=b["cat"][arm][idx]
    w=initial_posterior(n,selected,cats,models,temp,mix)
    v=torch.zeros(n,dtype=torch.double)
    for t in range(L):
        k=ks[:,t];a=action_values(table,w,k).argmax(1)
        r=b["reward"][torch.arange(n),t,a.clamp_max(2)].double()
        r=torch.where(a==3,torch.full_like(r,FALLBACK),r)
        v+=r-PRICE*torch.where(a==3,torch.zeros_like(a),a)
        if feedback and policy!="pooled":
            idx=(a!=3).nonzero(as_tuple=True)[0]
            if len(idx):
                pr=table[:,k[idx],a[idx]].T
                w[idx]=update(w[idx],torch.where(r[idx,None]==1,pr,1-pr),temp,mix)
    v=(v-PRICE*torch.tensor([VISITS[int(i)] for i in selected],dtype=torch.double))/L
    return float(v.mean()),int(selected.ne(0).sum())


def calibrate(data,banks,table,models,L):
    def measure(policy,temp,mix,margin,allowed,feedback):
        r=[replay(data[s],banks[s],table,models,L,policy,temp,mix,margin,allowed,feedback) for s in DEVS]
        return statistics.mean(x[0] for x in r),sum(x[1] for x in r)
    # Calibrate posterior adaptation independently of probe selection.
    rows=[]
    for t in TEMPS:
        for m in MIXES:
            u,n=measure("posterior_no_probe",t,m,0.,(),True)
            rows.append({"temp":t,"mix":m,"utility":u})
    b=max(rows,key=lambda r:(r["utility"],r["mix"],r["temp"]))
    t,m=b["temp"],b["mix"]
    # Freeze temperature and shrinkage for all acquisition contrasts.
    choices={}
    for name,allowed in [(a,(a,)) for a in PROBES[1:]]+[("all",PROBES[1:])]:
        r=[]
        for margin in MARGINS:
            u,n=measure("active",t,m,margin,allowed,True)
            r.append({"margin":margin,"utility":u,"acquisitions":n})
        choices[name]={"best":max(r,key=lambda x:(x["utility"],-x["acquisitions"],x["margin"])),"rows":r}
    fixed=[]
    for arm in PROBES[1:]:
        u,n=measure("fixed_"+arm,t,m,0.,(),True)
        fixed.append({"arm":arm,"utility":u,"acquisitions":n})
    fixed.append({"arm":"none","utility":b["utility"],"acquisitions":0})
    return {"posterior":b,"posterior_rows":rows,"acquisition":choices,
            "fixed":max(fixed,key=lambda r:(r["utility"],-r["acquisitions"])),
            "fixed_rows":fixed}


def run(checkout,seed):
    torch.set_num_threads(2)
    native,digest=import_native(checkout)
    prior=c13.data()
    core,sft=c13.fit_core(native,prior["warm"],seed,"clamped_hop")
    core_hash=digest(core);qual=c13.bank(core,prior["competence"])
    competence=float(qual["reward"][:,-1].mean())
    result={"campaign":"CSM-16B","seed":seed,"core":sft,"core_checkpoint":core_hash,
            "competence":competence,"bpd_revision":BPD_REV,"task_lengths":LENGTHS,
            "specs":SPECS,"probe_visits":dict(zip(PROBES,VISITS)),"price":PRICE,"fallback":FALLBACK}
    if competence<.90:return {**result,"status":"HOLD_competence"}
    data,excluded=make_data(prior);result["excluded_prior_graphs"]=excluded
    train_reward,_=task_bank(core,data["train"])
    table=fit_tables(train_reward,data["train"])
    dev_reward,_=task_bank(core,data["dev_short"])
    k=data["dev_short"]["x"][:,:,-2]-NODES;mode=data["dev_short"]["mode"]
    w=F.one_hot(mode,4).double()
    def ref_value(w):
        a=action_values(table,w[:,None].expand(-1,TASKS,-1).reshape(-1,4),k.reshape(-1)).argmax(1).reshape_as(k)
        r=dev_reward.gather(2,a.clamp_max(2)[:,:,None]).squeeze(2).double()
        r=torch.where(a==3,torch.full_like(r,FALLBACK),r)
        return float((r-PRICE*torch.where(a==3,torch.zeros_like(a),a)).mean())
    opportunity=ref_value(w)-ref_value(torch.full_like(w,.25))
    result["opportunity"]=opportunity
    if opportunity<.02:return {**result,"status":"HOLD_opportunity"}
    t=time.process_time()
    bpd,ci,fit=c16.fit_bpd(native,core,prior["warm"]["x"],prior["competence"]["x"],seed,digest)
    result["factor_fit"]=fit;result["factor_fit_cpu_seconds"]=time.process_time()-t
    if fit["relative_residual"]>.10 or fit["final_kl"]>.50:return {**result,"status":"HOLD_fidelity"}
    v=bpd.wrappers[c16.SITE].V[:,ci].detach()
    rng=torch.Generator().manual_seed(seed+16002)
    rotation=torch.randn(v.shape,generator=rng)
    rotation-=v*(rotation@v)/v.square().sum().clamp_min(1e-12)
    rotation/=rotation.norm().clamp_min(1e-12)
    models=fit_observation_models(core,bpd,ci,rotation,data)
    result["observation_models"]={a:v["receipt"] for a,v in models.items()}
    result["accuracy_table"]=table.tolist()
    dev_banks={s:offline_bank(core,bpd,ci,rotation,data[s],models) for s in DEVS}
    result["calibration"]={str(L):calibrate(data,dev_banks,table,models,L) for L in LENGTHS}
    result["splits"]={}
    for s in TESTS:
        p=data[s];bank=offline_bank(core,bpd,ci,rotation,p,models)
        rows={}
        for L in LENGTHS:
            c=result["calibration"][str(L)]
            t,m=c["posterior"]["temp"],c["posterior"]["mix"]
            policies={"pooled":("pooled",0.,(),False),"posterior_no_probe":("posterior_no_probe",0.,(),True),
                      "dense":("dense",0.,(),False),"query":("query",0.,(),False)}
            if s.startswith("seen"):policies["mode_reference"]=("reference",0.,(),False)
            a=c["fixed"]["arm"]
            policies["selected_fixed"]=("posterior_no_probe" if a=="none" else "fixed_"+a,0.,(),True)
            for arm in PROBES[1:]:
                policies["fixed_"+arm]=("fixed_"+arm,0.,(),True)
                policies["active_"+arm]=("active",c["acquisition"][arm]["best"]["margin"],(arm,),True)
            policies["active_all"]=("active",c["acquisition"]["all"]["best"]["margin"],PROBES[1:],True)
            # No feedback counterpart shares the acquired-probe policy.
            policies["active_all_no_feedback"]=("active",c["acquisition"]["all"]["best"]["margin"],PROBES[1:],False)
            vals={}
            for name,(policy,margin,allowed,feedback) in policies.items():
                vals[name]=live(core,bpd,ci,rotation,p,table,models,L,policy,t,m,margin,allowed,feedback,bank)
                if policy not in ("dense","query","reference"):
                    u,n=replay(p,bank,table,models,L,policy,t,m,margin,allowed,feedback)
                    if abs(vals[name]["utility"]-u)>1e-9 or sum(vals[name]["acquisition_counts"][1:])!=n:
                        raise AssertionError("live/replay policy parity")
            # Timed actual paths, no offline reference banks used during timing.
            for name in ("pooled","posterior_no_probe","active_all","active_native","active_clean_pair"):
                policy,margin,allowed,feedback=policies[name]
                vals[name]["timings"]=[vals[name]["cpu_seconds"]]
                for _ in range(2):
                    q=live(core,bpd,ci,rotation,p,table,models,L,policy,t,m,margin,allowed,feedback)
                    if abs(q["utility"]-vals[name]["utility"])>1e-12 or q["total_executed_visits"]!=vals[name]["total_executed_visits"]:
                        raise AssertionError("timed replay differs")
                    vals[name]["timings"].append(q["cpu_seconds"])
                vals[name]["median_cpu_seconds"]=statistics.median(vals[name]["timings"])
            rows[str(L)]=vals
        result["splits"][s]={"results":rows,"offline_probe_bank_cpu_seconds":bank["cpu_seconds"],
                             "probe_classifier_accuracy":{a:float(cat.eq(p["mode"]).float().mean()) for a,cat in bank["cat"].items()} if s.startswith("seen") else None}
    result["checks"]={"core_frozen":digest(core)==core_hash,"factor_frozen":digest(bpd)==fit["checkpoint"],
                      "graphs_disjoint":True,"mode_hidden_from_learned_actions":True,
                      "actual_selected_probe_and_task_visits":True,"bank_action_parity":True}
    if not all(result["checks"].values()):raise AssertionError("checkpoint changed")
    result["status"]="development_completed"
    result["scope"]="Native tied synthetic pointer chase with deliberately injected carry faults, explicit mode-label training, fresh graph-disjoint crossed evaluation; actual selected probe/task recurrence, CPU process timing including controller and verifier comparison, modeled fallback, no pretrained-model or independent confirmation."
    return result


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
    # The complete per-cohort vectors are artifacts; emit compact audit
    # receipts too, so the connector can preserve verified numeric results.
    for s in r.get("splits",{}).values():
        for rows in s["results"].values():
            for v in rows.values():v.pop("cohort_utility",None)
    print("CSM16B_SUMMARY="+json.dumps(r,allow_nan=False),flush=True)


if __name__=="__main__":
    main()
