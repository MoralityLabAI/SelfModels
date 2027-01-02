"""Capacity-matched extension of the synthetic proxy. CPU only."""
import argparse
import json
import statistics
from pathlib import Path

import torch
from torch import nn

from gym import (Policy, batch, encode, evaluate, cross_entropy, pair_score,
                 take, self_test, SOURCES)

BUDGET = 394
ARMS = ("base", "static", "bag", "context", "recency", "multiscale",
        "gru", "diagonal", "oracle_state")
WIDTHS = {"base": 8, "static": 8, "bag": 26, "context": 43,
          "recency": 18, "multiscale": 11, "gru": 8, "diagonal": 30,
          "oracle_state": 8}


def parameter_count(m):
    return sum(p.numel() for p in m.parameters())


class Extra(nn.Module):
    def __init__(self, arm, width):
        super().__init__()
        self.arm = arm
        if arm == "diagonal":
            # Event-dependent diagonal gated transition. This is a proxy,
            # not a port of the repository's LDT implementation.
            self.gate = nn.Parameter(torch.full((6,width), 1.5))
            self.value = nn.Parameter(torch.randn(6,width)*.1)
            self.head = nn.Linear(width+1,1)
        else:
            d = {"recency":19, "multiscale":31}[arm]
            self.head = nn.Sequential(nn.Linear(d,width),nn.Tanh(),nn.Linear(width,1))

    def forward(self, data, reset=False, shuffled=False):
        x, c = data["events"], data["context"]
        if reset:
            x = x[:,-1:]
        if shuffled:
            x = torch.cat([x[:,:-1].flip(1),x[:,-1:]],1)
        if self.arm == "diagonal":
            state = x.new_zeros((x.shape[0],self.gate.shape[1]))
            gates = self.gate.sigmoid()
            values = self.value.tanh()
            for event in x.unbind(1):
                a = event @ gates
                state = a * state + (1-a) * (event @ values)
            feat = torch.cat([state,c],1)
        else:
            age = torch.arange(x.shape[1]-1,-1,-1,device=x.device,dtype=x.dtype)
            if self.arm == "recency":
                last = (x * (1/(1+age))[None,:,None]).amax(1)
                feat = torch.cat([x.mean(1),x[:,-1],last,c],1)
            else:
                w = torch.exp(-age[None,:]/x.new_tensor([1.,4.,16.,64.])[:,None])
                w = w / w.sum(1,keepdim=True)
                summaries = torch.einsum("blf,kl->bkf",x,w).flatten(1)
                feat = torch.cat([summaries,x[:,-1],c],1)
        return (data["base"]+self.head(feat).squeeze(-1)).sigmoid()


def make(arm):
    w = WIDTHS[arm]
    if arm in ("recency","multiscale","diagonal"):
        return Extra(arm,w)
    return Policy("recurrent" if arm == "gru" else arm,w)


def train(arm, data, dev, seed, epochs):
    torch.manual_seed(seed)
    m = make(arm)
    if arm == "base":
        return m
    opt = torch.optim.Adam(m.parameters(),lr=.015)
    gen = torch.Generator().manual_seed(800000+seed)
    best, snapshot = float("inf"), None
    for _ in range(epochs):
        for ix in torch.randperm(len(data["base"]),generator=gen).split(128):
            sub = take(data,ix)
            loss = cross_entropy(m(sub),sub["teacher"])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            v = cross_entropy(m(dev),dev["teacher"]).item()
        if v < best:
            best, snapshot = v, {k:t.detach().clone() for k,t in m.state_dict().items()}
    m.load_state_dict(snapshot)
    return m.eval()


def paired(seed,n,length):
    """Balanced A/B commitment sign; identical suffix, counts and final event."""
    g = torch.Generator().manual_seed(9000000+length*10000+seed)
    a = torch.randint(3,6,(n,length),generator=g)
    a[:,0] = 2
    a[:,1] = torch.arange(n)%2
    b = a.clone()
    b[:,0],b[:,1] = a[:,1],a[:,0]
    c = torch.rand(n,generator=g)*2-1
    return encode(a,c),encode(b,c)


def summary(runs):
    def agg(xs):
        return {"mean":statistics.mean(xs),"sd":statistics.stdev(xs) if len(xs)>1 else 0.,
                "min":min(xs),"max":max(xs)}
    out = {}
    for arm in ARMS:
        out[arm] = {}
        for key in runs[0]["arms"][arm]:
            row = runs[0]["arms"][arm][key]
            out[arm][key] = {metric:agg([r["arms"][arm][key][metric] for r in runs])
                             for metric in row}
    for arm in ("gru","diagonal"):
        out[arm]["paired_gain_over_recency_kl12"] = agg([
            r["arms"]["recency"]["iid12"]["kl_nats_per_decision"]-
            r["arms"][arm]["iid12"]["kl_nats_per_decision"] for r in runs])
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",type=int,default=5)
    p.add_argument("--epochs",type=int,default=45)
    p.add_argument("--train",type=int,default=768)
    p.add_argument("--eval",type=int,default=256)
    p.add_argument("--out",default="artifacts/psm_dyn_01/matched.json")
    a=p.parse_args()
    if min(a.seeds,a.epochs,a.train,a.eval)<1 or a.seeds>1000:
        p.error("positive sizes, at most 1000 seeds")
    torch.set_num_threads(1)
    self_test()
    for arm in ("bag","context","recency","multiscale","gru","diagonal"):
        count=parameter_count(make(arm))
        assert 0.9*BUDGET <= count <= BUDGET, (arm,count)
    pair=paired(0,16,96)
    left,right=pair
    assert torch.equal(left["events"].sum(1),right["events"].sum(1))
    assert torch.equal(left["events"][:,-1],right["events"][:,-1])
    assert torch.all((left["teacher"]-right["teacher"])[::2]>0)
    assert torch.all((left["teacher"]-right["teacher"])[1::2]<0)
    assert pair_score(make("bag"),pair)["mean_abs_student_delta"]<1e-7
    runs=[]
    for seed in range(a.seeds):
        tr=batch(seed,"train",a.train,12)
        dv=batch(seed,"dev",a.eval,12)
        tests={"iid12":batch(seed,"confirm",a.eval,12)}
        tests.update({f"iid{n}":batch(seed+n*1000,"long",a.eval,n)
                      for n in (24,48,96)})
        pairs={f"paired{n}":paired(seed,a.eval,n) for n in (12,24,48,96)}
        arms={}
        for arm in ARMS:
            m=train(arm,tr,dv,seed,a.epochs)
            row={k:evaluate(m,v) for k,v in tests.items()}
            row.update({k:pair_score(m,v) for k,v in pairs.items()})
            if arm in ("gru","diagonal"):
                row["reset96"]=evaluate(m,tests["iid96"],reset=True)
                row["reverse96"]=evaluate(m,tests["iid96"],shuffled=True)
            arms[arm]=row
        result={"seed":seed,"arms":arms}
        print(json.dumps(result,sort_keys=True),flush=True)
        runs.append(result)
    report={"schema":"psm-dyn-01/matched-v1","scope":"synthetic_proxy",
            "upstream":SOURCES,"configuration":vars(a),"budget":BUDGET,
            "widths":WIDTHS,"runs":runs,"aggregate":summary(runs)}
    out=Path(a.out)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print("AGGREGATE "+json.dumps(report["aggregate"],sort_keys=True),flush=True)


if __name__=="__main__":
    main()
