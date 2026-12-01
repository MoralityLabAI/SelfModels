"""CSM-12: offline native BPD auxiliary targets for a cheap depth self-model.

Development follow-up to CSM-11; same registered core seeds and warm data,
fresh graph-disjoint decision cohorts, no inference-time diagnostic queries.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from csm11_native_bpd import (
    BPD_REV, NODES, PASSES, SEEDS, SITE, data, diagnostic_bank, import_native,
)

SIZES = {"train": 1024, "dev": 256, "test": 384, "ood": 384}
ARMS = ("verifier", "future_logits", "native_aux", "rotated_aux", "shuffled_aux")
COSTS = (.02, .08, .16)
PRIMARY_COST = .08


def new_data(prior):
    seen = {tuple(map(int, k.split(","))) for _, _, keys, _ in prior.values() for k in keys}
    initial_size = len(seen)
    g = torch.Generator().manual_seed(712001)
    result = {}
    for name, n in SIZES.items():
        xs, ys, cycles = [], [], []
        while len(xs) < n:
            perm = torch.randperm(NODES, generator=g)
            key = tuple(perm.tolist())
            if key in seen:
                continue
            start = int(torch.randint(NODES, (), generator=g))
            cur, cycle = int(perm[start]), 1
            while cur != start:
                cur = int(perm[cur])
                cycle += 1
            # Balance short-cycle decision opportunities independently of labels.
            wanted = 7 + len(xs)%2 if name == "ood" else 1 + len(xs)%6
            if cycle != wanted:
                continue
            order = torch.randperm(NODES, generator=g)
            x = torch.cat((torch.stack((order, perm[order]),1).reshape(-1),torch.tensor([start])))
            edges = {int(i):int(j) for i,j in x[:-1].reshape(-1,2)}
            cur = start
            answers = []
            for _ in range(PASSES):
                cur = edges[cur]
                answers.append(cur)
            seen.add(key)
            xs.append(x); ys.append(answers); cycles.append(cycle)
        result[name]=(torch.stack(xs),torch.tensor(ys),cycles)
    if len(seen)!=initial_size+sum(SIZES.values()):
        raise AssertionError("new graph split leakage")
    return result


def one_visit(core, h, e):
    h=core.inject(h)+e
    for block in core.core:
        h=block(h)
    return h


@torch.no_grad()
def first_state(core, x):
    n=core.n_nodes
    edges=x[:,:2*n].reshape(len(x),n,2)
    e=torch.cat((core.tok(edges[...,0])+core.dst(edges[...,1]),core.tok(x[:,2*n:])),dim=1)
    e=e+core.pos(torch.arange(e.shape[1]))
    h=one_visit(core,torch.zeros_like(e),e)
    return e,h


@torch.no_grad()
def prefix(core, h):
    z=core.readout(h[:,-1])
    p=z.softmax(-1)
    state=core.ln_f(h)
    x=torch.cat((state[:,-1],state.mean(1),z-z.mean(1,keepdim=True),
                 -(p*p.clamp_min(1e-9).log()).sum(-1,keepdim=True),
                 p.topk(2).values.diff(dim=1).abs()),dim=1)
    return x,z


@torch.no_grad()
def clean_bank(core,x,y):
    begin=time.process_time()
    e,h=first_state(core,x)
    features,first=prefix(core,h)
    outputs=[first]
    for _ in range(1,PASSES):
        h=one_visit(core,h,e)
        outputs.append(core.readout(h[:,-1]))
    z=torch.stack(outputs,dim=1)
    official=core.readout(core(x,PASSES)).transpose(0,1)
    parity=float((official-z).abs().max())
    if parity>1e-5:
        raise AssertionError("prefix continuation disagrees with native core")
    reward=z.argmax(-1).eq(y[:,-1,None]).float()
    future=(z[:,1:]-z[:,1:].mean(-1,keepdim=True)).flatten(1)
    return {"x":features,"reward":reward,"z":z,"future":future,
            "parity":parity,"cpu_seconds":time.process_time()-begin}


class Head(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.shared=nn.Sequential(nn.Linear(d,32),nn.Tanh())
        self.reward=nn.Linear(32,PASSES)
        self.aux=nn.Linear(32,16)

    def forward(self,x):
        h=self.shared(x)
        return self.reward(h),self.aux(h)


def train_heads(train,aux,seed):
    x,y=train["x"],train["reward"]
    mu=x.mean(0)
    sd=x.std(0,unbiased=False).clamp_min(1e-4)
    xx=(x-mu)/sd
    g=torch.Generator().manual_seed(seed+7000)
    batches=torch.randint(len(x),(300,64),generator=g)
    heads={}
    for name in ARMS:
        torch.manual_seed(seed+8000)
        model=Head(x.shape[1])
        opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
        target=aux[name]
        target=((target-target.mean(0))/target.std(0,unbiased=False).clamp_min(.001)).clamp(-6,6)
        start=time.process_time()
        for idx in batches:
            r,a=model(xx[idx])
            rl=F.binary_cross_entropy_with_logits(r,y[idx])
            al=F.mse_loss(a,target[idx])
            loss=rl+(0 if name=="verifier" else .25)*al
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        heads[name]=(model.eval(),mu,sd,{"optimizer_updates":len(batches),
                   "presentations":batches.numel(),"parameters":sum(p.numel() for p in model.parameters()),
                   "train_cpu_seconds":time.process_time()-start})
    return heads


@torch.no_grad()
def predict(head,features):
    m,mu,sd,_=head
    return m((features-mu)/sd)[0].sigmoid()


def choose(prob,cost):
    return (prob-cost*torch.arange(PASSES)).argmax(1)


@torch.no_grad()
def dispatch(core,head,x,cost,fixed=None):
    e,h=first_state(core,x)
    features,z=prefix(core,h)
    if fixed is None:
        prob=predict(head,features)
        a=choose(prob,cost)
    else:
        a=torch.full((len(x),),fixed,dtype=torch.long)
    answer=z.argmax(-1).clone()
    visits=len(x)
    for depth in range(1,PASSES):
        ii=(a>=depth).nonzero(as_tuple=True)[0]
        if len(ii)==0:
            break
        # Each active row executes only the chosen remaining visits.
        h[ii]=one_visit(core,h[ii],e[ii])
        answer[ii]=core.readout(h[ii,-1]).argmax(-1)
        visits+=len(ii)
    if visits!=int((a+1).sum()):
        raise AssertionError("executed visit count mismatch")
    return answer,a,visits


@torch.no_grad()
def evaluate(core,head,x,y,bank,cost,fixed=None):
    answer,a,visits=dispatch(core,head,x,cost,fixed)
    oracle_answer=bank["z"][torch.arange(len(x)),a].argmax(-1)
    if not torch.equal(answer,oracle_answer):
        raise AssertionError("selected execution disagrees with full counterfactual")
    acc=float(answer.eq(y[:,-1]).float().mean())
    depth=visits/len(x)
    return {"accuracy":acc,"mean_visits":depth,
            "utility":acc-cost*(depth-1),
            "executed_row_visits":visits,"action_counts":torch.bincount(a,minlength=PASSES).tolist(),
            "oracle_utility":float((bank["reward"]-cost*torch.arange(PASSES)).max(1).values.mean()),
            "execution_parity":True}


@torch.no_grad()
def timing(core,heads,x):
    # All timings use selected execution only, with alternating order and no
    # BPD calls. Core training and offline diagnostic cost remain separate.
    controls={"fixed_3":None,**heads}
    samples={name:[] for name in controls}
    for i in range(5):
        names=list(controls)
        for name in names if i%2==0 else reversed(names):
            t=time.process_time()
            if name=="fixed_3":
                core.readout(core(x,PASSES)[-1]).argmax(-1)
            else:
                dispatch(core,controls[name],x,PRIMARY_COST)
            samples[name].append(time.process_time()-t)
    return samples


def run(checkout,seed):
    torch.set_num_threads(2)
    native,digest=import_native(checkout)
    old=data()
    pools=new_data(old)
    x,y,_,_=old["warm"]
    core,sft=native.fit_core(seed,1200,x,y)
    checkpoint=digest(core)
    qx,qy,_,_=old["factor_dev"]
    competence=native.accuracy(core,qx,qy)
    result={"campaign":"CSM-12","seed":seed,"scope":"offline BPD auxiliary targets for native tied synthetic pointer-chase early exit; CSM-11 warm data and seeds reused, fresh graph-disjoint decision cohorts; no pretrained SLM","bpd_revision":BPD_REV,"core":sft,"core_checkpoint":checkpoint,"core_dev_accuracy":competence,"fresh_graph_counts":SIZES,"overlap_with_csm11_graphs":0}
    if competence<.65:
        return {**result,"status":"HOLD_competence"}
    start=time.process_time()
    bpd,trainer,fit=native.fit_factors(core,x,64,seed)
    result["factor_fit_cpu_seconds"]=time.process_time()-start
    dev_metrics,_,_=trainer.evaluate(qx[:32])
    result["factor_metrics"]=dev_metrics
    result["relative_weight_residual"]=fit["relative_weight_residual"]
    if fit["relative_weight_residual"]>.10 or dev_metrics["final_kl"]>.50:
        return {**result,"status":"HOLD_fidelity"}
    factor_hash=digest(bpd)
    w=bpd.wrappers[SITE]
    components=(w.V.detach().norm(dim=0)*w.U.detach().norm(dim=1)).argsort(descending=True,stable=True)[:2].tolist()
    # Zero head is used only to reuse the label-free CSM-11 diagnostic extractor.
    zero=nn.Linear(32,NODES)
    nn.init.zeros_(zero.weight);nn.init.zeros_(zero.bias);zero.eval()
    tx,ty,_=pools["train"]
    clean=clean_bank(core,tx,ty)
    diag=diagnostic_bank(core,bpd,trainer,zero,tx,components,seed+9000,seed+10000)
    base_dim=diag["features"]["clean"].shape[1]
    aux={"verifier":torch.zeros(len(tx),16),"future_logits":clean["future"],
         "native_aux":diag["features"]["native_later"][:,base_dim:],
         "rotated_aux":diag["features"]["rotated_later"][:,base_dim:],
         "shuffled_aux":diag["features"]["shuffled_later"][:,base_dim:]}
    if any(a.shape!=(len(tx),16) for a in aux.values()):
        raise AssertionError("auxiliary target dimensions differ")
    heads=train_heads(clean,aux,seed)
    result["training"]={a:h[3] for a,h in heads.items()}
    result["training_diagnostic_receipt"]=diag["diagnostics"]
    result["training_clean_cpu_seconds"]=clean["cpu_seconds"]
    result["splits"]={}
    # Native diagnostic extraction has ended; no BPD calls in dev/test/OOD.
    for name in ("dev","test","ood"):
        xx,yy,cycles=pools[name]
        bank=clean_bank(core,xx,yy)
        row={}
        for cost in COSTS:
            res={f"fixed_{k+1}":evaluate(core,None,xx,yy,bank,cost,k) for k in range(PASSES)}
            for arm,h in heads.items():
                pred=predict(h,bank["x"])
                res[arm]={**evaluate(core,h,xx,yy,bank,cost),
                          "forecast_brier":float((pred-bank["reward"]).square().mean())}
            row[str(cost)]=res
        result["splits"][name]={"results":row,"prefix_parity":bank["parity"],
                                "cycle_counts":{str(k):cycles.count(k) for k in sorted(set(cycles))}}
        if name!="dev":
            result["splits"][name]["timing_cpu_seconds"]=timing(core,heads,xx)
    result["checks"]={"core_frozen":digest(core)==checkpoint,"factor_frozen":digest(bpd)==factor_hash,
                      "matched_head_parameters":len({h[3]["parameters"] for h in heads.values()})==1,
                      "matched_head_updates":len({h[3]["optimizer_updates"] for h in heads.values()})==1,
                      "no_eval_probe_calls":True}
    if not all(result["checks"].values()):
        raise AssertionError("checkpoint or head budget mismatch")
    result["status"]="development_completed"
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bpd-checkout",type=Path,required=True)
    p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    result=run(a.bpd_checkout,a.seed)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("CSM12_SUMMARY="+json.dumps(result,allow_nan=False),flush=True)


if __name__=="__main__":
    main()
