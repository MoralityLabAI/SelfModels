"""CSM-19B: decision-sensitive distillation and exact sparse policy automata.

Public synthetic native follow-up. Recreate the CSM-19 cores and fitted
tables; use entirely new decision graphs. All budgeted actions are checked
by an external integer guard, independent of the learned predictor.
"""
from __future__ import annotations
import argparse
import json
import math
import random
import statistics as st
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

import csm19_amortized as c19
from csm11_native_bpd import BPD_REV, import_native
from csm12_depth_self_head import first_state, one_visit

SEEDS=c19.SEEDS
NODES=10
BUDGET=19
PRICE=.04
FALLBACK=.68
TRAIN_SCHEDULES=tuple(c19.SCHEDULES)
SCHEDULES={**c19.SCHEDULES,"two8":(1,)*8,"two10":(1,)*10}
SPLITS=("seen_short","seen_long","novel_short","novel_long")
N=64
DEV=32
HEADS=("mse","occupancy","gap","policy","joint","myopic","shuffled")
STEPS=1200
BATCH=64
ARMS=("pooled","closed","exact","automaton",*HEADS)
TIMED=("pooled","exact","automaton","mse","joint")
MODES=(*c19.MODES,"sign_reversed","position_reversed")


def graph_key(x):
    e=x[:2*NODES].reshape(NODES,2)
    return tuple(e[e[:,0].argsort(),1].tolist())


def make_fresh(prior):
    warm,qual,fit,dev,test,count=prior
    seen=set()
    for p in (warm,qual,fit,*dev.values(),*test.values()):
        for x in p["x"].reshape(-1,2*NODES+2):seen.add(graph_key(x))
    if len(seen)!=count:raise AssertionError("prior graph roster")
    rng=random.Random(191701)
    def sample(k,long):
        while True:
            perm=tuple(rng.sample(range(NODES),NODES))
            if perm in seen:continue
            start=rng.randrange(NODES);cur=perm[start];cycle=1
            while cur!=start:cur=perm[cur];cycle+=1
            if (cycle>=9)!=long:continue
            seen.add(perm);break
        order=rng.sample(range(NODES),NODES)
        x=torch.tensor([v for a in order for v in (a,perm[a])]+[NODES+k,start])
        edges={int(a):int(b) for a,b in x[:-2].reshape(NODES,2)}
        direct=via=start
        for _ in range(k+1):direct=perm[direct];via=edges[via]
        if direct!=via:raise AssertionError("independent graph replay")
        return x,direct
    def cohorts(n,ks,modes,long):
        xx,yy,mm=[],[],[]
        for i in range(n):
            rows=[sample(k,long) for k in ks]
            xx.append(torch.stack([x for x,y in rows]))
            yy.append(torch.tensor([y for x,y in rows]))
            mm.append(modes[i%len(modes)])
        return {"x":torch.stack(xx),"y":torch.stack(yy),"mode":torch.tensor(mm)}
    dev={(s,k):cohorts(DEV,ks,modes,False)
         for s,modes in (("dev_known",(0,1,2,3)),("dev_proxy",(4,5)))
         for k,ks in SCHEDULES.items()}
    test={(s,k):cohorts(N,ks,(0,1,2,3) if s.startswith("seen") else (8,9),s.endswith("long"))
          for s in SPLITS for k,ks in SCHEDULES.items()}
    fresh=(2*DEV+4*N)*sum(map(len,SCHEDULES.values()))
    if len(seen)!=count+fresh:raise AssertionError("fresh graph roster")
    return dev,test,fresh


def carry(h,mode,t):
    h=c19.carry(h,mode,t)
    if t==0:return h
    h=h.clone()
    h[mode==8]=-h[mode==8]
    h[mode==9]=h[mode==9].flip(1)
    return h


@torch.no_grad()
def bank(core,p):
    n,L=p["y"].shape
    x=p["x"].flatten(0,1);mode=p["mode"].repeat_interleave(L)
    e,h=first_state(core,x);rows=[core.readout(h[:,-1])]
    for t in (1,2):
        h=one_visit(core,carry(h,mode,t),e)
        rows.append(core.readout(h[:,-1]))
    z=torch.stack(rows,1).reshape(n,L,3,NODES)
    return z.argmax(-1).eq(p["y"][:,:,None]).double(),z


@torch.no_grad()
def execute(core,x,mode,a,y):
    e,h=first_state(core,x);ans=core.readout(h[:,-1]).argmax(1);vis=len(x)
    for t in (1,2):
        idx=((a>=t)&(a<3)).nonzero(as_tuple=True)[0]
        if len(idx):
            h[idx]=one_visit(core,carry(h[idx],mode[idx],t),e[idx])
            ans[idx]=core.readout(h[idx,-1]).argmax(1);vis+=len(idx)
    r=ans.eq(y).long()
    return torch.where(a==3,torch.full_like(r,-1),r),ans,vis


def compile_automaton(plans):
    # Node 0 is the terminal sentinel. Intern identical action/continuation
    # triples across histories and schedules; all possible outcomes of
    # each selected action are preserved, including improbable failures.
    nodes=[(-1,0,0)];intern={};roots={};counts={};started=time.process_time()
    for name,p in plans.items():
        memo={}
        def visit(t,c):
            if t==len(p.ks):return 0
            key=t,c
            if key in memo:return memo[key]
            a=p.act(t,c);k=p.ks[t]
            if a==3:l=r=visit(t+1,c)
            else:
                l=visit(t+1,c19.increment(c,k,a,0))
                r=visit(t+1,c19.increment(c,k,a,1))
            node=(a,l,r)
            if node not in intern:
                intern[node]=len(nodes);nodes.append(node)
            memo[key]=intern[node]
            return memo[key]
        roots[name]=visit(0,0)
        # Independently traverse every reachable teacher history and check
        # both selected action and successor, without using a gold label.
        checked=set()
        def check(t,c,i):
            if t==len(p.ks):
                if i!=0:raise AssertionError("terminal mismatch")
                return
            key=t,c,i
            if key in checked:return
            checked.add(key)
            a,l,r=nodes[i]
            if a!=p.act(t,c):raise AssertionError("automaton action mismatch")
            if a==3:
                if l!=r:raise AssertionError("fallback branches")
                check(t+1,c,l)
            else:
                k=p.ks[t]
                check(t+1,c19.increment(c,k,a,0),l)
                check(t+1,c19.increment(c,k,a,1),r)
        check(0,0,roots[name])
        counts[name]={"reachable_states":len(memo),"checked_states":len(checked),"all_legal_states":len(p.memo)}
    compact=json.dumps({"nodes":nodes,"roots":roots},separators=(",",":")).encode()
    exact=sum(len(p.memo) for p in plans.values())
    raw_reachable=sum(v["reachable_states"] for v in counts.values())
    return torch.tensor(nodes,dtype=torch.long),roots,{"nodes_including_terminal":len(nodes),
            "all_legal_states":exact,"reachable_states":raw_reachable,
            "serialized_bytes":len(compact),"compile_cpu_seconds":time.process_time()-started,
            "by_schedule":counts,"exact_reachable_policy_parity":True}


def occupancy(plan,table):
    # Exact model visitation mass for the teacher, conditional on a fixed
    # public schedule. Distillation retains off-policy states as well.
    cur={0:1.};out={}
    for t,k in enumerate(plan.ks):
        if abs(sum(cur.values())-1)>1e-10:raise AssertionError("occupancy mass")
        nxt=defaultdict(float)
        for c,mass in cur.items():
            out[t,c]=mass
            w,d,q=plan.values[t,c];a=plan.act(t,c)
            if a==3:nxt[c]+=mass
            else:
                p=sum(wi*float(table[i,k,a]) for i,wi in enumerate(w))
                nxt[c19.increment(c,k,a,0)]+=mass*(1-p)
                nxt[c19.increment(c,k,a,1)]+=mass*p
        cur=dict(nxt)
    return out


def make_training(table,plans,seed):
    rng=random.Random(seed+19101)
    xs=[];ys=[];ms=[];masks=[];weights=[];gaps=[];groups=[];roots=[];actions=[]
    for name in TRAIN_SCHEDULES:
        plan=plans[name];occ=occupancy(plan,table)
        by=defaultdict(list)
        for (t,c),v in plan.values.items():by[t].append((c,v))
        for t,rows in sorted(by.items()):
            reached=[v for v in rows if occ.get((t,v[0]),0)>0]
            rest=[v for v in rows if not occ.get((t,v[0]),0)>0]
            rng.shuffle(rest)
            # Always include reachable teacher states. The cap applies to
            # other legal states; all arms see the same sampled data.
            rows=reached+rest[:max(0,512-len(reached))]
            rng.shuffle(rows)
            w=torch.tensor([r[1][0] for r in rows],dtype=torch.double)
            d=torch.tensor([r[1][1] for r in rows])
            x,mask,im=c19.feature(table,w,d,plan.ks[t:])
            q=torch.zeros(len(rows),4)
            gap=[]
            for i,(c,(_,_,values)) in enumerate(rows):
                anchor=values.get(3,values.get(0))
                for a,v in values.items():q[i,a]=v-anchor
                ranked=sorted(values.values(),reverse=True)
                gap.append(ranked[0]-ranked[1] if len(ranked)>1 else 0.)
                actions.append(plan.act(t,c))
                if t==0:roots.append((name,len(groups)+i))
            imm=(im-im[:,3:4]).float()
            if plan.ks[t]==0:imm.zero_()
            xs.append(x);ys.append(q);ms.append(imm.masked_fill(~mask,0));masks.append(mask)
            weights.extend(occ.get((t,c),0.) for c,_ in rows)
            gaps.extend(gap)
            groups.extend((name,t,len(plan.ks)-t,tuple(v.tolist())) for v in mask)
    X,Y,M,legal=map(torch.cat,(xs,ys,ms,masks))
    occ=torch.tensor(weights,dtype=torch.float);gap=torch.tensor(gaps,dtype=torch.float)
    # Equal mass per schedule/time for the occupancy component, plus
    # uniform enumeration coverage. Both are frozen before native tests.
    W=.5*torch.ones(len(X))+.5*occ*(len(X)/sum(occ).item())
    G=W*(.25+torch.clamp(gap/.10,max=4.))
    W/=W.mean();G/=G.mean()
    perm=list(range(len(X)));bucket=defaultdict(list)
    for i,g in enumerate(groups):bucket[g[2:]].append(i)
    for ids in bucket.values():
        z=ids.copy();rng.shuffle(z)
        for a,b in zip(ids,z):perm[a]=b
    return {"X":X,"Y":Y,"M":M,"S":Y[torch.tensor(perm)],"legal":legal,
            "W":W,"G":G,"gap":gap,"occ":occ,"roots":roots,"teacher":torch.tensor(actions),
            "examples":len(X),"teacher_reachable_examples":int((occ>0).sum())}


def train_heads(table,plans,seed):
    data=make_training(table,plans,seed)
    X,Y,legal=data["X"],data["Y"],data["legal"]
    teacher=data["teacher"]
    rng=torch.Generator().manual_seed(seed+19102)
    # Identical random batches in every arm; weighting changes the
    # objective, not the number or order of presentations.
    batches=torch.randint(len(X),(STEPS,BATCH),generator=rng)
    heads={};receipts={}
    for name in HEADS:
        torch.manual_seed(seed+19103)
        net=nn.Sequential(nn.Linear(X.shape[1],24),nn.Tanh(),nn.Linear(24,4))
        opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
        target=data["M"] if name=="myopic" else data["S"] if name=="shuffled" else Y
        wt=data["W"] if name=="occupancy" else data["G"] if name in ("gap","policy","joint") else torch.ones(len(X))
        started=time.process_time();losses=[]
        for i,ids in enumerate(batches):
            q=net(X[ids]);mask=legal[ids];z=wt[ids]
            mse=((q-target[ids]).square()*mask).sum(1)/mask.sum(1)
            ce=F.cross_entropy(q.masked_fill(~mask,-1e9),teacher[ids],reduction="none")
            row=ce if name=="policy" else mse+.25*ce if name=="joint" else mse
            loss=(row*z).sum()/z.sum().clamp_min(1e-9)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            if i in (0,STEPS-1):losses.append(float(loss.detach()))
        net.eval();heads[name]=net
        with torch.no_grad():
            q=net(X).masked_fill(~legal,-1e9);a=q.argmax(1)
            # Y has zero on illegal actions; use the legal maximum.
            regret=Y.masked_fill(~legal,-1e9).max(1).values-Y[torch.arange(len(X)),a]
            roots={k:{"chosen":int(a[i]),"teacher":int(teacher[i]),"gap":float(data["gap"][i]),"model_regret":float(regret[i])}
                   for k,i in data["roots"]}
        receipts[name]={"parameters":sum(p.numel() for p in net.parameters()),"updates":STEPS,
                        "presentations":STEPS*BATCH,"examples":data["examples"],
                        "loss":losses,"cpu_seconds":time.process_time()-started,
                        "train_agreement":float(a.eq(teacher).float().mean()),
                        "train_occ_weighted_regret":float((regret*data["occ"]).sum()/data["occ"].sum()),
                        "roots":roots}
    return heads,receipts,{"examples":data["examples"],"teacher_reachable_examples":data["teacher_reachable_examples"],
                           "root_count":len(data["roots"]),"weight_max_occupancy":float(data["W"].max()),
                           "weight_max_gap":float(data["G"].max()),"train_schedules":TRAIN_SCHEDULES}


@torch.no_grad()
def evaluate(core,p,table,plans,closed,auto,roots,name,arm,heads,audit=None,labels=None):
    ks=SCHEDULES[name];n=len(p["x"]);L=len(ks)
    code=[0]*n;w=torch.tensor(c19.prior(0.),dtype=torch.double)[None,:].repeat(n,1)
    state=torch.full((n,),roots[name],dtype=torch.long)
    debt=torch.zeros(n,dtype=torch.long);peak=debt.clone();total=debt.clone()
    visits=success=fallback=masked=agree=decisions=critical=critical_correct=0
    model_regret=0.;critical_regret=0.;first=[];ac=[]
    started=time.process_time()
    for t,k in enumerate(ks):
        if arm=="pooled":a=torch.full((n,),0 if k==0 else 3,dtype=torch.long)
        elif arm=="closed":a=torch.tensor([closed[name].act(t,c) for c in code])
        elif arm=="exact":a=torch.tensor([plans[name].act(t,c) for c in code])
        elif arm=="automaton":a=auto[state,0]
        else:
            x,mask,_=c19.feature(table,w,debt,ks[t:])
            q=heads[arm](x)
            raw=q.argmax(1);a=q.masked_fill(~mask,-1e9).argmax(1)
            masked+=int(raw.ne(a).sum())
        if arm!="closed":
            # The actual guard applies after every policy proposal. A
            # learned head's own mask/score never supplies authority.
            legal=torch.tensor([[j in c19.allowed(k,int(d),BUDGET) for j in range(4)] for d in debt])
            if not bool(legal[torch.arange(n),a].all()):raise AssertionError("external action guard")
        if (audit is not None or labels is not None) and arm in ("automaton",*HEADS):
            for i,c in enumerate(code):
                ww,dd,q=plans[name].values[t,c]
                best=plans[name].act(t,c);chosen=int(a[i]);reg=max(q.values())-q[chosen]
                agree+=int(chosen==best);decisions+=1;model_regret+=reg
                rank=sorted(q.values(),reverse=True)
                # Critical = nontrivial choice with >=.05 best/runner-up gap.
                if len(rank)>1 and rank[0]-rank[1]>=.05:
                    critical+=1;critical_correct+=int(chosen==best);critical_regret+=reg
                if arm=="automaton" and chosen!=best:raise AssertionError("automaton live parity")
                if arm in HEADS and (dd!=int(debt[i]) or max(abs(float(w[i,j])-ww[j]) for j in range(7))>1e-10):
                    raise AssertionError("student belief parity")
        if labels is None:
            r,ans,v=execute(core,p["x"][:,t],p["mode"],a,p["y"][:,t])
            if audit is not None:
                expected=audit[torch.arange(n),t,a.clamp_max(2)].argmax(1)
                if not torch.equal(ans[a!=3],expected[a!=3]):raise AssertionError("chosen task parity")
        else:
            r=labels[torch.arange(n),t,a.clamp_max(2)].long()
            r=torch.where(a==3,torch.full_like(r,-1),r)
            v=int(torch.where(a==3,torch.ones_like(a),a+1).sum())
        visits+=v;success+=int((r==1).sum());fallback+=int((a==3).sum());ac.append(a)
        u=torch.where(a==3,torch.full_like(a,17),25*r-a)
        total+=u
        if k:
            debt+=17-u;peak=torch.maximum(peak,debt)
            if arm!="closed" and int(peak.max())>BUDGET:raise AssertionError("budget violation")
        if arm=="automaton":
            state=auto[state,torch.where(r==1,torch.full_like(r,2),torch.ones_like(r))]
        # Exact lookup uses the count code. For the timed automaton no
        # count or posterior update is necessary. Audit-only comparison
        # reconstructs counts independently.
        if arm in ("closed","exact") or (audit is not None or labels is not None) and arm in ("automaton",*HEADS):
            for i,(act,y) in enumerate(zip(a.tolist(),r.tolist())):
                if act!=3:code[i]=c19.increment(code[i],k,act,y)
        if arm in HEADS:
            ii=(a!=3).nonzero(as_tuple=True)[0]
            if len(ii):w[ii]=c19.posterior(w[ii],table,k,a[ii],r[ii])
    elapsed=time.process_time()-started
    if arm=="automaton" and bool((state!=0).any()):raise AssertionError("terminal state")
    a=torch.stack(ac,1);u=total.double()/(25*L)
    if visits!=int(torch.where(a==3,torch.ones_like(a),a+1).sum()):raise AssertionError("visit count")
    row={"utility":float(u.mean()),"correct":success/(n*L),"fallback":fallback/(n*L),
         "mean_visits":visits/(n*L),"executed_visits":visits,
         "actions":torch.bincount(a.flatten(),minlength=4).tolist(),
         "first_actions":torch.bincount(a[:,0],minlength=4).tolist(),
         "max_debt_units":int(peak.max()),"tail_p10":float(torch.quantile(u,.1)),
         "agreement":agree/decisions if decisions else None,"critical_n":critical,
         "critical_agreement":critical_correct/critical if critical else None,
         "model_regret_per_decision":model_regret/decisions if decisions else None,
         "critical_model_regret":critical_regret/critical if critical else None,
         "masked":masked,"cpu_seconds":elapsed,"cohort_utility":u.tolist(),
         "by_mode":{MODES[int(m)]:float(u[p["mode"]==m].mean()) for m in p["mode"].unique()}}
    if abs(row["utility"]-row["correct"]-FALLBACK*row["fallback"]+PRICE*(row["mean_visits"]-1))>1e-12:
        raise AssertionError("utility identity")
    return row


def run(checkout,seed):
    torch.set_num_threads(2)
    native,digest=import_native(checkout)
    old=c19.make_data();warm,qual,fit=old[:3]
    core,train=c19.fit_core(native,warm,seed);hsh=digest(core)
    competence=float(c19.roll(core,qual["x"],qual["mode"])[:,-1].argmax(1).eq(qual["y"]).float().mean())
    out={"campaign":"CSM-19B","seed":seed,"core":train,"core_checkpoint":hsh,"competence":competence,
         "bpd_revision":BPD_REV,"nodes":10,"n":N,"dev_n":DEV,"schedules":SCHEDULES,
         "train_schedules":TRAIN_SCHEDULES,"price":PRICE,"fallback":FALLBACK,"budget_units":BUDGET}
    if competence<.90:return {**out,"status":"HOLD_competence"}
    table=c19.fit_tables(core,fit)
    p=torch.tensor(c19.prior(0.,True),dtype=torch.double)[None,:]
    if [int(c19.immediate(table,p,k).argmax(1)) for k in range(3)]!=[0,3,3]:
        return {**out,"status":"HOLD_baseline"}
    out["table"]=table.tolist()
    dev,test,new=make_fresh(old);out["new_graphs"]=new;out["excluded_graphs"]=old[-1]
    t=time.process_time()
    plans={k:c19.Plan(table,ks,c19.prior(0.),BUDGET) for k,ks in SCHEDULES.items()}
    closed={k:c19.Plan(table,ks,c19.prior(0.,True),None) for k,ks in SCHEDULES.items()}
    out["plan_compile_cpu_seconds"]=time.process_time()-t
    auto,roots,comp=compile_automaton(plans);out["automaton"]=comp
    out["model_values"]={k:{"exact":p.value/len(p.ks),"closed":closed[k].value/len(p.ks)} for k,p in plans.items()}
    heads,receipts,tr= train_heads(table,plans,seed)
    out["heads"]=receipts;out["training"]=tr
    out["head_weights"]={name:{k:v.detach().tolist() for k,v in h.state_dict().items()} for name,h in heads.items()}
    # Dev comparison recorded, but no head or hyperparameter selected
    # using dev or final results. All fixed arms are reported.
    out["dev"]={}
    for (s,k),p in dev.items():
        r,_=bank(core,p)
        out["dev"].setdefault(s,{})[k]={a:evaluate(core,p,table,plans,closed,auto,roots,k,a,heads,labels=r)["utility"] for a in ARMS}
    out["splits"]={}
    for (s,k),p in test.items():
        _,z=bank(core,p);rows={}
        for a in ARMS:
            v=evaluate(core,p,table,plans,closed,auto,roots,k,a,heads,audit=z)
            if a in TIMED:
                samples=[]
                for _ in range(3):
                    q=evaluate(core,p,table,plans,closed,auto,roots,k,a,heads)
                    if abs(q["utility"]-v["utility"])>1e-12 or q["executed_visits"]!=v["executed_visits"]:
                        raise AssertionError("timed policy parity")
                    samples.append(q["cpu_seconds"])
                v["median_cpu_seconds"]=st.median(samples);v["timings"]=samples
            rows[a]=v
        if rows["automaton"]["cohort_utility"]!=rows["exact"]["cohort_utility"] or rows["automaton"]["actions"]!=rows["exact"]["actions"]:
            raise AssertionError("automaton execution parity")
        out["splits"].setdefault(s,{})[k]=rows
    out["checks"]={"core_frozen":digest(core)==hsh,"fresh_graphs":True,
                   "actual_selected_execution":True,"external_guard":True,
                   "automaton_exact_policy":True,"matched_head_budgets":len({(h["parameters"],h["updates"],h["presentations"],h["examples"]) for h in receipts.values()})==1}
    if not all(out["checks"].values()):raise AssertionError("qualification")
    return {**out,"status":"development_completed",
            "scope":"Native synthetic ten-node graph fixture, recreated CSM-19 core/table; new disjoint evaluation, selected actions and exact integer guard; held-out schedule lengths for neural heads only, exact automaton compiled per schedule; no pretrained-model or hardware generalization claim."}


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
    r.pop("head_weights",None)
    print("CSM19B_META="+json.dumps(r,allow_nan=False),flush=True)
    for s,ss in cells.items():
        for k,rows in ss.items():
            for v in rows.values():v.pop("cohort_utility",None)
            print("CSM19B_CELL="+json.dumps({"seed":a.seed,"split":s,"schedule":k,"rows":rows},allow_nan=False),flush=True)


if __name__=="__main__":main()
