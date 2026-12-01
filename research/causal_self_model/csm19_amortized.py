"""CSM-19: fresh ten-node native cores, ambiguity priors and amortized feedback.

Fixed public synthetic experiment. No native BPD fit, external solver or
checkpoint promotion. The integer exploration guard is outside the student.
"""
from __future__ import annotations
import argparse
import json
import random
import statistics as st
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import csm16_active_native as c16
from csm11_native_bpd import BPD_REV, import_native
from csm12_depth_self_head import first_state, one_visit

SEEDS=(601,607,613,617)
NODES=10
WIDTH=48
CORE_STEPS=3200
BATCH=48
WARM=4800
QUAL=384
FIT_PER_MODE_QUERY=192
DEV=32
TEST=64
PRICE=.04
FALLBACK=.68
BUDGET=19
ALPHAS=(0.,.10,.25)
SCHEDULES={"balanced":(0,1,2,0,1,2),"hard":(1,2,1,2,1,2),
           "two6":(1,)*6,"three6":(2,)*6,"two12":(1,)*12}
MODES=("healthy","reset_second","reset_third","cursor_reset","cursor_once",
       "reset_both","partial_even_reset","token_shift_once")
SPLITS=("seen_short","seen_long","novel_short","novel_long")
HEAD_ARMS=("full","myopic","shuffled")
HEAD_STEPS=1200
HEAD_BATCH=64
HEAD_WIDTH=24
ARMS=("pooled","closed","open_budget","stress10","stress25","selected",
      "student_full","student_myopic","student_shuffled")


def make_data():
    rng=random.Random(1901701);seen=set()
    def graph(k,long):
        while True:
            perm=tuple(rng.sample(range(NODES),NODES))
            if perm in seen:continue
            start=rng.randrange(NODES);q=perm[start];cycle=1
            while q!=start:q=perm[q];cycle+=1
            if (cycle>=NODES-1)!=long:continue
            seen.add(perm);break
        order=rng.sample(range(NODES),NODES)
        x=torch.tensor([v for a in order for v in (a,perm[a])]+[NODES+k,start])
        edges={int(a):int(b) for a,b in x[:-2].reshape(NODES,2)}
        hops=[];a=start;b=start
        for _ in range(3):
            a=perm[a];b=edges[b]
            if a!=b:raise AssertionError("independent graph replay")
            hops.append(a)
        return x,torch.tensor(hops),hops[k]
    def individual(rows):
        xx,hh,yy,mm=[],[],[],[]
        for mode,k,long in rows:
            x,h,y=graph(k,long);xx.append(x);hh.append(h);yy.append(y);mm.append(mode)
        return {"x":torch.stack(xx),"hops":torch.stack(hh),"y":torch.tensor(yy),"mode":torch.tensor(mm)}
    warm=individual((0,i%3,False) for i in range(WARM))
    qual=individual((0,i%3,False) for i in range(QUAL))
    fit=individual((m,k,False) for m in range(6) for k in range(3) for _ in range(FIT_PER_MODE_QUERY))
    def cohorts(n,ks,modes,long):
        xs,ys,ms=[],[],[]
        for i in range(n):
            p=[graph(k,long) for k in ks]
            xs.append(torch.stack([v[0] for v in p]))
            ys.append(torch.tensor([v[2] for v in p]));ms.append(modes[i%len(modes)])
        return {"x":torch.stack(xs),"y":torch.stack(ys),"mode":torch.tensor(ms)}
    dev={(s,k):cohorts(DEV,ks,ms,False)
         for s,ms in (("known",(0,1,2,3)),("proxy",(4,5))) for k,ks in SCHEDULES.items()}
    test={(s,k):cohorts(TEST,ks,(0,1,2,3) if s.startswith("seen") else (6,7),s.endswith("long"))
          for s in SPLITS for k,ks in SCHEDULES.items()}
    count=WARM+QUAL+6*3*FIT_PER_MODE_QUERY+sum(len(ks) for ks in SCHEDULES.values())*(2*DEV+len(SPLITS)*TEST)
    if len(seen)!=count:raise AssertionError("graph identity collision")
    return warm,qual,fit,dev,test,count


def fit_core(native,p,seed):
    torch.manual_seed(seed)
    m=native.LoopedChase(NODES,d=WIDTH,layers=1,heads=4)
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01)
    g=torch.Generator().manual_seed(seed+11);losses=[]
    started=time.process_time()
    for t in range(CORE_STEPS):
        i=torch.randint(len(p["x"]),(BATCH,),generator=g)
        x=p["x"][i];k=x[:,-2]-NODES
        y=p["hops"][i].gather(1,torch.minimum(k[:,None],torch.arange(3)[None,:]))
        z=m.readout(m(x,3)).transpose(0,1)
        loss=F.cross_entropy(z.reshape(-1,NODES),y.reshape(-1))
        opt.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        if t in (0,CORE_STEPS-1):losses.append(float(loss.detach()))
    return m.eval(),{"parameters":sum(p.numel() for p in m.parameters()),"updates":CORE_STEPS,
                    "presentations":CORE_STEPS*BATCH,"loss":losses,"cpu_seconds":time.process_time()-started}


def carry(h,mode,t):
    h=c16.alter_carry(h,mode,t)
    if t==0:return h
    h=h.clone()
    # Final-only faults: a partial spatial reset and a one-time displacement.
    h[mode==6,::2]=0
    if t==2:h[mode==7]=h[mode==7].roll(2,dims=1)
    return h


@torch.no_grad()
def roll(core,x,mode):
    e,h=first_state(core,x);out=[core.readout(h[:,-1])]
    for t in (1,2):
        h=one_visit(core,carry(h,mode,t),e);out.append(core.readout(h[:,-1]))
    return torch.stack(out,1)


@torch.no_grad()
def bank(core,p):
    n,L=p["y"].shape
    z=roll(core,p["x"].flatten(0,1),p["mode"].repeat_interleave(L)).reshape(n,L,3,NODES)
    return z.argmax(-1).eq(p["y"][:,:,None]).double(),z


def fit_tables(core,p):
    z=roll(core,p["x"],p["mode"])
    r=z.argmax(-1).eq(p["y"][:,None]).double()
    k=p["x"][:,-2]-NODES
    table=torch.stack([torch.stack([(r[(p["mode"]==m)&(k==q)].sum(0)+.5)/
                                     (int(((p["mode"]==m)&(k==q)).sum())+1)
                                    for q in range(3)]) for m in range(6)])
    # The synthetic stress hypothesis is not fitted to a held-out mode.
    # It uses a conservative fraction of the minimum fitted hard accuracy.
    stress=table.min(0).values.clone()
    stress[1:]*=.5
    stress=stress.clamp(.005,.995)
    return torch.cat((table,stress[None]),0)


def prior(alpha,closed=False):
    return tuple([.25]*4+[0.,0.,0.] if closed else [( .75-alpha)/4]*4+[.125,.125,alpha])


def allowed(k,debt,budget):
    if k==0:return (0,)
    if budget is None:return (0,1,2,3)
    return tuple([a for a in range(3) if debt+17+a<=budget]+[3])


def increment(code,k,a,r):
    # Four bits per count: twelve tasks cannot overflow a field.
    return code+(1<<(4*(2*(3*k+a)+r)))


class Plan:
    def __init__(self,table,ks,p,budget):
        self.table=table.tolist();self.ks=ks;self.p=p;self.budget=budget
        self.memo={};self.values={}
        self.like={(k,a,r):tuple(self.table[m][k][a] if r else 1-self.table[m][k][a] for m in range(7))
                   for k in range(3) for a in range(3) for r in (0,1)}
        self.value=self.solve(0,0,p,0)
    def solve(self,t,c,w,d):
        if t==len(self.ks):return 0.
        key=t,c
        if key in self.memo:return self.memo[key][0]
        z=sum(w);k=self.ks[t];q={}
        for a in allowed(k,d,self.budget):
            if a==3:q[a]=FALLBACK*z+self.solve(t+1,c,w,d)
            else:
                p=self.like[k,a,1]
                w1=tuple(x*y for x,y in zip(w,p));w0=tuple(x*y for x,y in zip(w,self.like[k,a,0]))
                extra=(17+a if k else 0);gain=(25 if k else 0)
                q[a]=sum(w1)-PRICE*a*z+self.solve(t+1,increment(c,k,a,0),w0,d+extra)+self.solve(t+1,increment(c,k,a,1),w1,d+extra-gain)
        a=max(q,key=lambda a:(q[a],-a))
        # Store conditional Q and posterior for distillation, with legal mask.
        self.memo[key]=(q[a],a)
        self.values[key]=(tuple(v/z for v in w),d,{j:v/z for j,v in q.items()})
        return q[a]
    def act(self,t,c):return self.memo[t,c][1]


def compile_plans(table):
    specs={"closed":(prior(0.,True),None),
           "open_budget":(prior(0.),BUDGET),
           "stress10":(prior(.10),BUDGET),
           "stress25":(prior(.25),BUDGET)}
    start=time.process_time();plans={}
    for a,(p,b) in specs.items():
        plans[a]={k:Plan(table,ks,p,b) for k,ks in SCHEDULES.items()}
    return plans,specs,time.process_time()-start


def posterior(w,table,k,a,r):
    p=table[:,k,a].T
    like=torch.where(r[:,None]==1,p,1-p)
    w=w*like
    return w/w.sum(1,keepdim=True)


def immediate(table,w,k):
    return torch.cat((w@table[:,k,:]-PRICE*torch.arange(3,dtype=torch.double),
                      torch.full((len(w),1),FALLBACK,dtype=torch.double)),1)


def feature(table,w,d,ks):
    n=len(w);L=len(ks);k=ks[0]
    pad=torch.zeros(12,3,dtype=torch.double)
    pad[torch.arange(L),torch.tensor(ks)]=1
    v=immediate(table,w,k)
    legal=torch.tensor([[a in allowed(k,int(x),BUDGET) for a in range(4)] for x in d],dtype=torch.bool)
    x=torch.cat((w,d.double()[:,None]/25,pad.flatten()[None,:].expand(n,-1),
                 torch.full((n,1),L/12,dtype=torch.double),v[:,:3]-FALLBACK,legal.double()),1)
    return x.float(),legal,v


@torch.no_grad()
def execute(core,x,mode,a,y):
    e,h=first_state(core,x);ans=core.readout(h[:,-1]).argmax(1);vis=len(x)
    for t in (1,2):
        idx=((a>=t)&(a<3)).nonzero(as_tuple=True)[0]
        if len(idx):
            h[idx]=one_visit(core,carry(h[idx],mode[idx],t),e[idx])
            ans[idx]=core.readout(h[idx,-1]).argmax(1);vis+=len(idx)
    r=ans.eq(y).long();r=torch.where(a==3,torch.full_like(r,-1),r)
    return r,ans,vis


def evaluate(core,p,table,plans,specs,name,policy,selected=None,student=None,
             labels=None,audit=None):
    ks=SCHEDULES[name];n=len(p["x"]);L=len(ks)
    source=selected if policy.startswith("student_") or policy=="selected" else policy
    code=[0]*n
    belief=specs.get(source,(prior(0.,True),None))[0]
    w=torch.tensor(belief,dtype=torch.double)[None,:].expand(n,-1).clone()
    debt=torch.zeros(n,dtype=torch.long);peak=debt.clone();total=debt.clone()
    visits=0;ac=[];success=0;fallback=0;agreement=0;denom=0;masked=0
    start=time.process_time()
    for t,k in enumerate(ks):
        if policy=="pooled":a=torch.full((n,),0 if k==0 else 3,dtype=torch.long)
        elif policy.startswith("student_"):
            x,legal,_=feature(table,w,debt,ks[t:])
            q=student(x)
            a0=q.argmax(1);a=q.masked_fill(~legal,-1e9).argmax(1)
            masked+=int((a0!=a).sum())
            if labels is not None or audit is not None:
                teacher=torch.tensor([plans[source][name].act(t,c) for c in code])
                agreement+=int((a==teacher).sum());denom+=n
        else:a=torch.tensor([plans[source][name].act(t,c) for c in code])
        # This is the actual external admissibility gate, applied to all
        # budgeted policies regardless of the head's predictions.
        if source in ("open_budget","stress10","stress25") or policy.startswith("student_"):
            legal=torch.tensor([[j in allowed(k,int(d),BUDGET) for j in range(4)] for d in debt])
            if not bool(legal[torch.arange(n),a].all()):raise AssertionError("inadmissible selected action")
        if labels is None:
            r,ans,v=execute(core,p["x"][:,t],p["mode"],a,p["y"][:,t])
            if audit is not None:
                expected=audit[torch.arange(n),t,a.clamp_max(2)].argmax(1)
                if not torch.equal(ans[a!=3],expected[a!=3]):raise AssertionError("live answer parity")
        else:
            r=labels[torch.arange(n),t,a.clamp_max(2)].long()
            r=torch.where(a==3,torch.full_like(r,-1),r)
            v=int(torch.where(a==3,torch.ones_like(a),a+1).sum())
        visits+=v;success+=int((r==1).sum());fallback+=int((a==3).sum());ac.append(a)
        u=torch.where(a==3,torch.full_like(a,17),25*r-a)
        total+=u
        if k:
            debt+=17-u;peak=torch.maximum(peak,debt)
            if source in ("open_budget","stress10","stress25") or policy.startswith("student_"):
                if int(peak.max())>BUDGET:raise AssertionError("pathwise regret budget")
        for i,(act,out) in enumerate(zip(a.tolist(),r.tolist())):
            if act!=3:code[i]=increment(code[i],k,act,out)
        if policy.startswith("student_"):
            ii=(a!=3).nonzero(as_tuple=True)[0]
            if len(ii):w[ii]=posterior(w[ii],table,k,a[ii],r[ii])
    elapsed=time.process_time()-start
    u=total.double()/(25*L)
    a=torch.stack(ac,1)
    if visits!=int(torch.where(a==3,torch.ones_like(a),a+1).sum()):raise AssertionError("visit count")
    row={"utility":float(u.mean()),"correct":success/(n*L),"fallback":fallback/(n*L),
         "mean_visits":visits/(n*L),"executed_visits":visits,
         "actions":torch.bincount(a.flatten(),minlength=4).tolist(),
         "max_debt_units":int(peak.max()),"mean_debt_units":float(debt.double().mean()),
         "tail_p10":float(torch.quantile(u,.1)),"cohort_utility":u.tolist(),
         "cpu_seconds":elapsed,"illegal_head_proposals_masked":masked,
         "teacher_agreement":agreement/denom if denom else None}
    if abs(row["utility"]-row["correct"]-FALLBACK*row["fallback"]+PRICE*(row["mean_visits"]-1))>1e-12:
        raise AssertionError("utility identity")
    return row


def select(core,dev,table,plans,specs):
    rows={a:{} for a in ("pooled","closed","open_budget","stress10","stress25")}
    for key,p in dev.items():
        r,_=bank(core,p)
        for a in rows:rows[a]["/".join(key)]=evaluate(core,p,table,plans,specs,key[1],a,labels=r)["utility"]
    def m(a,s):return st.mean(rows[a][s+"/"+q] for q in SCHEDULES)
    base=rows["pooled"]["known/two6"]
    floor=base+.5*max(0.,rows["open_budget"]["known/two6"]-base)
    # Maximize worst development group improvement over pooled subject to
    # retaining the open-budget teacher's useful familiar six-task gain.
    elig=[a for a in ("open_budget","stress10","stress25")
          if rows[a]["known/two6"]>=floor and m(a,"known")>=m("pooled","known")-.005]
    def key(a):return (min(m(a,s)-m("pooled",s) for s in ("known","proxy")),
                        st.mean(m(a,s) for s in ("known","proxy")),-specs[a][0][-1])
    chosen=max(elig,key=key) if elig else "open_budget"
    return chosen,{"rows":rows,"eligible":elig,"known_two6_floor":floor,
                   "selection_fallback_to_fixed":not bool(elig),
                   "worst_group_relative_to_pooled":{a:key(a)[0] for a in ("open_budget","stress10","stress25")}}


def distill(table,plans,source,seed):
    rng=random.Random(seed+19001)
    xs=[];targets=[];myopic=[];masks=[];groups=[]
    for name,plan in plans[source].items():
        # Exact state enumeration is the teacher's data source; sample
        # equally across time positions to avoid terminal-state domination.
        by=defaultdict(list)
        for (t,c),v in plan.values.items():by[t].append(v)
        for t,rows in sorted(by.items()):
            rng.shuffle(rows)
            rows=rows[:512]
            w=torch.tensor([r[0] for r in rows],dtype=torch.double)
            d=torch.tensor([r[1] for r in rows])
            x,mask,im=feature(table,w,d,plan.ks[t:])
            # Center legal values; fallback or forced easy action anchors.
            q=torch.zeros(len(rows),4,dtype=torch.float)
            for i,(_,_,values) in enumerate(rows):
                anchor=values.get(3,values.get(0))
                for a,v in values.items():q[i,a]=v-anchor
            imm=(im-im[:,3:4]).float()
            if plan.ks[t]==0:imm.zero_()
            xs.append(x);targets.append(q);myopic.append(imm.masked_fill(~mask,0));masks.append(mask)
            groups.extend((len(plan.ks)-t,tuple(v.tolist())) for v in mask)
    X=torch.cat(xs);Y=torch.cat(targets);M=torch.cat(myopic);legal=torch.cat(masks)
    perm=list(range(len(X)));bucket=defaultdict(list)
    for i,g in enumerate(groups):bucket[g].append(i)
    for ix in bucket.values():
        p=ix.copy();rng.shuffle(p)
        for a,b in zip(ix,p):perm[a]=b
    shuffled=Y[torch.tensor(perm)]
    gen=torch.Generator().manual_seed(seed+19002)
    batches=torch.randint(len(X),(HEAD_STEPS,HEAD_BATCH),generator=gen)
    heads={};receipt={}
    for name,target in (("full",Y),("myopic",M),("shuffled",shuffled)):
        torch.manual_seed(seed+19003)
        net=nn.Sequential(nn.Linear(X.shape[1],HEAD_WIDTH),nn.Tanh(),nn.Linear(HEAD_WIDTH,4))
        opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
        started=time.process_time();losses=[]
        for i,ids in enumerate(batches):
            q=net(X[ids]);loss=((q-target[ids]).square()*legal[ids]).sum()/legal[ids].sum()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            if i in (0,HEAD_STEPS-1):losses.append(float(loss.detach()))
        heads[name]=net.eval()
        receipt[name]={"parameters":sum(p.numel() for p in net.parameters()),"updates":HEAD_STEPS,
                       "presentations":HEAD_STEPS*HEAD_BATCH,"examples":len(X),
                       "loss":losses,"cpu_seconds":time.process_time()-started}
    return heads,receipt


def run(checkout,seed):
    torch.set_num_threads(2)
    native,digest=import_native(checkout)
    warm,qual,fit,dev,test,ng=make_data()
    core,train=fit_core(native,warm,seed);hsh=digest(core)
    accuracy=float(roll(core,qual["x"],qual["mode"])[:,-1].argmax(1).eq(qual["y"]).float().mean())
    out={"campaign":"CSM-19","seed":seed,"core":train,"core_checkpoint":hsh,"competence":accuracy,
         "bpd_revision":BPD_REV,"nodes":NODES,"new_graphs":ng,"n":TEST,"schedules":SCHEDULES,
         "price":PRICE,"fallback":FALLBACK,"budget_units":BUDGET}
    if accuracy<.90:return {**out,"status":"HOLD_competence"}
    table=fit_tables(core,fit)
    if immediate(table,torch.tensor(prior(0.,True),dtype=torch.double)[None,:],0).argmax(1).item()!=0 or any(immediate(table,torch.tensor(prior(0.,True),dtype=torch.double)[None,:],k).argmax(1).item()!=3 for k in (1,2)):
        return {**out,"status":"HOLD_baseline","table":table.tolist()}
    plans,specs,cpu=compile_plans(table)
    out["table"]=table.tolist();out["compile_cpu_seconds"]=cpu
    out["compiled_states"]=sum(len(p.memo) for ps in plans.values() for p in ps.values())
    out["model_values"]={a:{k:p.value/len(p.ks) for k,p in ps.items()} for a,ps in plans.items()}
    selected,cal=select(core,dev,table,plans,specs);out["selected"]=selected;out["calibration"]=cal
    heads,receipt=distill(table,plans,selected,seed);out["students"]=receipt
    out["splits"]={}
    for (s,k),p in test.items():
        _,z=bank(core,p);rows={}
        for a in ARMS:
            h=heads[a[8:]] if a.startswith("student_") else None
            with torch.no_grad():v=evaluate(core,p,table,plans,specs,k,a,selected,h,audit=z)
            if a in ("pooled","selected","student_full"):
                samples=[]
                for _ in range(3):
                    with torch.no_grad():r=evaluate(core,p,table,plans,specs,k,a,selected,h)
                    if abs(r["utility"]-v["utility"])>1e-12 or r["executed_visits"]!=v["executed_visits"]:raise AssertionError("timed parity")
                    samples.append(r["cpu_seconds"])
                v["median_cpu_seconds"]=st.median(samples);v["timings"]=samples
            rows[a]=v
        out["splits"].setdefault(s,{})[k]=rows
    out["checks"]={"core_frozen":digest(core)==hsh,"distinct_graphs":True,"actual_selected_visits":True,
                   "all_budget_checks":True,"matched_student_parameters":len({r["parameters"] for r in receipt.values()})==1,
                   "matched_student_updates":len({r["updates"] for r in receipt.values()})==1}
    if not all(out["checks"].values()):raise AssertionError("guard")
    return {**out,"status":"development_completed",
            "scope":"Fresh ten-node native tied cores, deliberately injected faults, fitted proxy/stress mixture, exact finite planning and matched neural distillation. Shared public synthetic cohorts and modeled fallback; no native BPD fit or pretrained-model claim."}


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
    cells=r.pop("splits",{})
    print("CSM19_META="+json.dumps(r,allow_nan=False),flush=True)
    for s,ss in cells.items():
        for k,rows in ss.items():
            for row in rows.values():row.pop("cohort_utility",None)
            print("CSM19_CELL="+json.dumps({"seed":a.seed,"split":s,"schedule":k,"rows":rows},allow_nan=False),flush=True)


if __name__=="__main__":main()
