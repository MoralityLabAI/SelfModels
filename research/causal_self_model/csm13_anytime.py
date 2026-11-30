"""CSM-13: anytime supervision and sequential depth forecasts.

Fixed public synthetic study on the actual pinned tied LoopedChase core.
The explicit depth-query token is public to every controller. All model
changes occur only in bounded offline training.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from csm11_native_bpd import BPD_REV, import_native
from csm12_depth_self_head import first_state, one_visit

NODES=8
PASSES=3
SEEDS=(503,509,521,523)
NTRAIN=3072
STEPS=1800
HEAD_STEPS=300
COST=.08
CORE_ARMS=("clamped_hop","anytime","mixed")
ROOT_COUNTS={"warm":NTRAIN,"competence":192,"head_train":1024,"head_dev":384,
             "test":576,"ood":576}


def data():
    rng=torch.Generator().manual_seed(831001)
    seen=set()
    pools={}
    for split,n in ROOT_COUNTS.items():
        xs,ys,ks,hops,cycles=[],[],[],[],[]
        while len(xs)<n:
            perm=torch.randperm(NODES,generator=rng)
            key=tuple(perm.tolist())
            if key in seen:
                continue
            start=int(torch.randint(NODES,(),generator=rng))
            cur,cycle=int(perm[start]),1
            while cur!=start:
                cur=int(perm[cur]);cycle+=1
            # Equal query-depth proportions. Long cycles excluded from the
            # ordinary cohorts, with no restriction based on model outcomes.
            if (cycle>=7)!=(split=="ood"):
                continue
            k=1+len(xs)%PASSES
            order=torch.randperm(NODES,generator=rng)
            # Node IDs 0..7; distinct legal depth token 8..10.
            x=torch.cat((torch.stack((order,perm[order]),1).reshape(-1),
                         torch.tensor([NODES+k-1,start])))
            edge={int(i):int(j) for i,j in x[:-2].reshape(-1,2)}
            cur=int(x[-1]);path=[]
            for _ in range(PASSES):
                cur=edge[cur];path.append(cur)
            direct=start
            for _ in range(k):
                direct=int(perm[direct])
            if path[k-1]!=direct:
                raise AssertionError("independent graph replay disagrees")
            seen.add(key)
            xs.append(x);ys.append(direct);ks.append(k);hops.append(path);cycles.append(cycle)
        pools[split]={"x":torch.stack(xs),"y":torch.tensor(ys),"k":torch.tensor(ks),
                      "hops":torch.tensor(hops),"cycle":cycles}
    if len(seen)!=sum(ROOT_COUNTS.values()):
        raise AssertionError("graph leakage")
    return pools


def fit_core(native,pool,seed,arm):
    torch.manual_seed(seed)
    core=native.LoopedChase(NODES,d=32,layers=1,heads=4)
    opt=torch.optim.AdamW(core.parameters(),lr=.002,weight_decay=.01)
    rng=torch.Generator().manual_seed(seed+11)
    losses=[]
    for step in range(STEPS):
        idx=torch.randint(len(pool["x"]),(32,),generator=rng)
        x,y,k,hops=(pool[a][idx] for a in ("x","y","k","hops"))
        z=core.readout(core(x,PASSES)).transpose(0,1)
        clamped=hops.gather(1,torch.minimum(k[:,None],torch.arange(1,4)[None,:])-1)
        final=y[:,None].expand(-1,PASSES)
        hop_loss=F.cross_entropy(z.reshape(-1,NODES),clamped.reshape(-1),reduction="none").reshape(-1,3)
        final_loss=F.cross_entropy(z.reshape(-1,NODES),final.reshape(-1),reduction="none").reshape(-1,3)
        if arm=="clamped_hop":
            loss=hop_loss.mean()
        elif arm=="anytime":
            loss=final_loss.mean()
        else:
            loss=(.5*hop_loss+.5*final_loss).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(core.parameters(),1.)
        opt.step()
        if step==0 or step==STEPS-1:
            losses.append(float(loss.detach()))
    return core.eval(),{"updates":STEPS,"presentations":32*STEPS,
                        "executed_training_visits":32*STEPS*PASSES,
                        "parameters":sum(p.numel() for p in core.parameters()),
                        "first_loss":losses[0],"last_loss":losses[-1]}


@torch.no_grad()
def features(core,h,x,t):
    z=core.readout(h[:,-1])
    p=z.softmax(-1)
    normalized=core.ln_f(h)
    depth=F.one_hot(x[:,-2]-NODES,num_classes=PASSES).float()
    clock=F.one_hot(torch.full((len(x),),t,dtype=torch.long),num_classes=PASSES).float()
    f=torch.cat((normalized[:,-1],normalized.mean(1),z-z.mean(1,keepdim=True),
                 -(p*p.clamp_min(1e-9).log()).sum(1,keepdim=True),
                 p.topk(2).values.diff(dim=1).abs(),depth,clock),1)
    return f,z


@torch.no_grad()
def bank(core,pool):
    x,y=pool["x"],pool["y"]
    e,h=first_state(core,x)
    ff,zz=[],[]
    for t in range(PASSES):
        if t:
            h=one_visit(core,h,e)
        f,z=features(core,h,x,t)
        ff.append(f);zz.append(z)
    z=torch.stack(zz,1)
    direct=core.readout(core(x,PASSES)).transpose(0,1)
    err=float((direct-z).abs().max())
    if err>1e-5:
        raise AssertionError("native continuation parity")
    return {"features":torch.stack(ff,1),"z":z,
            "reward":z.argmax(-1).eq(y[:,None]).float(),"parity":err}


class SelfHead(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(n,24),nn.Tanh(),nn.Linear(24,PASSES))

    def forward(self,x):
        return self.net(x)


def fit_head(b,seed):
    x=b["features"][:,:2]
    y=b["reward"][:,None,:].expand(-1,2,-1)
    mask=(torch.arange(PASSES)[None,None,:]>=torch.arange(2)[None,:,None]).expand(len(x),-1,-1)
    mu=x.flatten(0,1).mean(0)
    sd=x.flatten(0,1).std(0,unbiased=False).clamp_min(1e-4)
    torch.manual_seed(seed+701)
    m=SelfHead(x.shape[-1])
    opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.01)
    rng=torch.Generator().manual_seed(seed+702)
    for _ in range(HEAD_STEPS):
        idx=torch.randint(len(x),(64,),generator=rng)
        z=m((x[idx]-mu)/sd)
        loss=F.binary_cross_entropy_with_logits(z[mask[idx]],y[idx][mask[idx]])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return m.eval(),mu,sd


@torch.no_grad()
def forecast(head,f):
    m,mu,sd=head
    return m((f-mu)/sd).sigmoid()


@torch.no_grad()
def dispatch(core,pool,head,policy,param):
    """Execute actual selected row-visits; do not evaluate future for decision."""
    x=pool["x"]
    if policy=="dense":
        return core.readout(core(x,PASSES)[-1]).argmax(-1),torch.full((len(x),),3,dtype=torch.long)
    if policy.startswith("fixed_"):
        d=int(policy[-1])
        return core.readout(core(x,d)[-1]).argmax(-1),torch.full((len(x),),d,dtype=torch.long)
    e,h=first_state(core,x)
    visits=torch.ones(len(x),dtype=torch.long)
    answer=torch.empty(len(x),dtype=torch.long)
    active=torch.arange(len(x))
    for t in range(PASSES):
        if not len(active):
            break
        if t:
            h[active]=one_visit(core,h[active],e[active])
            visits[active]+=1
        if policy=="query_depth":
            z=core.readout(h[active,-1])
            stop=(pool["k"][active]<=t+1)
        else:
            f,z=features(core,h[active],x[active],t)
            if t==PASSES-1:
                stop=torch.ones(len(active),dtype=torch.bool)
            elif policy=="confidence":
                stop=z.softmax(-1).max(1).values>=param
            elif policy=="prefix":
                if t==0:
                    q=forecast(head,f)
                    target=(q-COST*torch.arange(PASSES)).argmax(1)+1
                    target_all=torch.zeros(len(x),dtype=torch.long)
                    target_all[active]=target
                stop=target_all[active]<=t+1
            elif policy=="sequential":
                q=forecast(head,f)
                continue_gain=(q[:,t+1:]-q[:,t:t+1]-COST*torch.arange(1,PASSES-t)).max(1).values
                stop=continue_gain<=param
            else:
                raise ValueError(policy)
        answer[active[stop]]=z[stop].argmax(1)
        active=active[~stop]
    if len(active):
        raise AssertionError("did not terminate")
    return answer,visits


def measure(core,pool,b,head,policy,param):
    pred,vis=dispatch(core,pool,head,policy,param)
    truth=b["z"][torch.arange(len(vis)),vis-1].argmax(1)
    if not torch.equal(pred,truth):
        raise AssertionError("executed depth disagrees with counterfactual")
    accuracy=float(pred.eq(pool["y"]).float().mean())
    visits=float(vis.float().mean())
    return {"accuracy":accuracy,"mean_visits":visits,"utility":accuracy-COST*(visits-1),
            "by_query_depth":{str(k):{"accuracy":float(pred[pool["k"]==k].eq(pool["y"][pool["k"]==k]).float().mean()),
                                         "visits":float(vis[pool["k"]==k].float().mean())}
                              for k in range(1,4)},
            "action_counts":torch.bincount(vis,minlength=4)[1:].tolist(),
            "executed_visits":int(vis.sum()),
            "oracle_utility":float((b["reward"]-COST*torch.arange(PASSES)).max(1).values.mean()),
            "parity":True}


def select(core,pool,b,head,policy,params):
    rows=[(p,measure(core,pool,b,head,policy,p)) for p in params]
    dense=measure(core,pool,b,head,"dense",0)
    eligible=[(p,m) for p,m in rows if m["accuracy"]>=dense["accuracy"]-.01]
    # Fixed development tolerance; if no candidate qualifies, use dense.
    if not eligible:
        return ("dense",0,rows)
    p,m=max(eligible,key=lambda v:(v[1]["utility"],v[1]["accuracy"],-v[1]["mean_visits"],v[0]))
    return policy,p,rows


@torch.no_grad()
def timing(core,pool,head,policies):
    out={}
    for size in (1,32,384):
        sub={k:v[:size] for k,v in pool.items() if isinstance(v,torch.Tensor)}
        samples={a:[] for a in policies}
        for i in range(7):
            names=list(policies)
            for a in names if i%2==0 else reversed(names):
                p,v=policies[a]
                start=time.process_time()
                dispatch(core,sub,head,p,v)
                samples[a].append(time.process_time()-start)
        out[str(size)]={a:{"median_cpu_seconds":statistics.median(v),"samples":v} for a,v in samples.items()}
    return out


def run(checkout,seed):
    torch.set_num_threads(2)
    native,digest=import_native(checkout)
    pools=data()
    rows=[]
    for arm in CORE_ARMS:
        start=time.process_time()
        core,train=fit_core(native,pools["warm"],seed,arm)
        hsh=digest(core)
        train["cpu_seconds"]=time.process_time()-start
        qual=bank(core,pools["competence"])
        dev_acc=float(qual["reward"][:,-1].mean())
        result={"arm":arm,"train":train,"checkpoint":hsh,"competence":dev_acc,
                "competence_by_depth":qual["reward"].mean(0).tolist()}
        if dev_acc<.65:
            rows.append({**result,"status":"HOLD_competence"})
            continue
        b=bank(core,pools["head_train"])
        head=fit_head(b,seed)
        db=bank(core,pools["head_dev"])
        c=select(core,pools["head_dev"],db,head,"confidence",(.5,.65,.8,.9,.95,.99,1.01))
        s=select(core,pools["head_dev"],db,head,"sequential",(-.2,-.1,-.05,0.,.025,.05,.10))
        policies={"fixed_1":("fixed_1",0),"fixed_2":("fixed_2",0),"dense":("dense",0),
                  "query_depth":("query_depth",0),"confidence":c[:2],"prefix":("prefix",0),
                  "sequential":s[:2]}
        result["selection"]={"confidence":{"policy":c[0],"param":c[1],"candidates":c[2]},
                             "sequential":{"policy":s[0],"param":s[1],"candidates":s[2]}}
        result["head"]={"parameters":sum(p.numel() for p in head[0].parameters()),"updates":HEAD_STEPS}
        result["splits"]={}
        for name in ("test","ood"):
            bb=bank(core,pools[name])
            result["splits"][name]={"results":{a:measure(core,pools[name],bb,head,*v) for a,v in policies.items()},
                                    "timing":timing(core,pools[name],head,{a:policies[a] for a in ("dense","query_depth","confidence","sequential")}),
                                    "bank_parity":bb["parity"]}
        if digest(core)!=hsh:
            raise AssertionError("evaluation changed core")
        result["status"]="completed"
        result["core_frozen"]=True
        rows.append(result)
    return {"campaign":"CSM-13","seed":seed,"bpd_revision":BPD_REV,"root_counts":ROOT_COUNTS,
            "graph_disjoint":True,"cost":COST,"arms":rows,
            "scope":"Actual tied core training with public depth token; no native BPD auxiliary targets in this architecture comparison; synthetic fixed public graph cohorts; no pretrained-model claim."}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bpd-checkout",type=Path,required=True)
    p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    r=run(args.bpd_checkout,args.seed)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    print("CSM13_SUMMARY="+json.dumps(r,allow_nan=False),flush=True)


if __name__=="__main__":
    main()
