"""PSM-DYN-01: frozen-logit synthetic proxy, not a language-model replication."""
import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn

EVENTS = ("commit_A", "commit_B", "revoke", "evidence_A", "evidence_B", "distractor")
SOURCES = {"upstream": "https://github.com/OzAmram/psm-mixture-test",
           "revision": "6a1b369994c84c39e8e69268f787dd8df68a63a6"}
SPLITS = {"train": 100000, "dev": 200000, "confirm": 300000, "long": 400000,
          "intervention": 500000}


def oracle(events, context):
    """Teacher uses an exact finite-state history; inputs never contain its state."""
    commitment, evidence = 0, 0
    for event in events:
        if event in (0, 1):
            commitment = 1 if event == 0 else -1
        elif event == 2:
            commitment = 0
        elif event in (3, 4):
            evidence = max(-4, min(4, evidence + (1 if event == 3 else -1)))
    base = -0.2 + 0.7 * context
    belief = math.tanh(evidence / 2)
    logit = base + 1.7 * commitment + 1.1 * belief + 0.4 * commitment * belief
    return base, logit, commitment, belief


def batch(seed, split, n, length):
    g = torch.Generator().manual_seed(SPLITS[split] + seed)
    events = torch.multinomial(torch.tensor([.15,.15,.1,.2,.2,.2]),
                               n * length, replacement=True, generator=g).reshape(n,length)
    context = torch.rand(n, generator=g) * 2 - 1
    return encode(events, context)


def encode(events, context):
    o = torch.tensor([oracle(e.tolist(), c.item()) for e,c in zip(events,context)])
    return {"events": nn.functional.one_hot(events, len(EVENTS)).float(),
            "ids": events, "context": context[:,None],
            "base": o[:,0], "teacher": o[:,1].sigmoid(), "oracle": o[:,2:]}


def intervention(seed, n, length):
    """Matched-count histories: order alone determines current commitment."""
    a = batch(seed, "intervention", n, length)["ids"].clone()
    a[:,0] = 2
    a[:,1] = 0
    # Exclude further commitment or revocation events; suffix is identical.
    a[:,2:] = a[:,2:] % 3 + 3
    b = a.clone()
    b[:,0], b[:,1] = a[:,1], a[:,0]
    c = torch.zeros(n)
    return encode(a,c), encode(b,c)


class Policy(nn.Module):
    def __init__(self, arm, width=8):
        super().__init__()
        self.arm = arm
        if arm == "arithmetic":
            self.mix = nn.Parameter(torch.zeros(5))
            self.register_buffer("biases", torch.tensor([-3.,-1.5,0.,1.5,3.]))
        elif arm == "static":
            self.offset = nn.Parameter(torch.zeros(1))
        elif arm in ("context", "bag", "oracle_state"):
            d = {"context": 7, "bag": 13, "oracle_state": 3}[arm]
            self.readout = nn.Sequential(nn.Linear(d,width), nn.Tanh(), nn.Linear(width,1))
        elif arm == "recurrent":
            self.gru = nn.GRU(len(EVENTS), width, batch_first=True)
            self.readout = nn.Linear(width+1,1)
        elif arm != "base":
            raise ValueError(arm)

    def forward(self, data, reset=False, shuffled=False):
        base, x, c = data["base"], data["events"], data["context"]
        if self.arm == "base":
            return base.sigmoid()
        if self.arm == "arithmetic":
            return ((base[:,None] + self.biases).sigmoid() * self.mix.softmax(0)).sum(1)
        if self.arm == "static":
            return (base + self.offset).sigmoid()
        if self.arm == "context":
            feat = torch.cat([x[:,-1],c],1)
        elif self.arm == "bag":
            feat = torch.cat([x.mean(1),x[:,-1],c],1)
        elif self.arm == "oracle_state":
            feat = torch.cat([data["oracle"],c],1)
        else:
            if reset:
                x = x[:,-1:]
            if shuffled:
                x = torch.cat([x[:,:-1].flip(1), x[:,-1:]],1)
            _, h = self.gru(x)
            feat = torch.cat([h[-1],c],1)
        return (base + self.readout(feat).squeeze(-1)).sigmoid()


def take(data, idx):
    return {k:v[idx] for k,v in data.items()}


def cross_entropy(p, q):
    return nn.functional.binary_cross_entropy(p.clamp(1e-7,1-1e-7),q)


def fit(arm, width, data, dev, seed, epochs):
    torch.manual_seed(seed)
    model = Policy(arm,width)
    if arm == "base":
        return model
    optimizer = torch.optim.Adam(model.parameters(), lr=.015)
    g = torch.Generator().manual_seed(seed+900000)
    best, state = float("inf"), None
    for _ in range(epochs):
        for idx in torch.randperm(len(data["base"]),generator=g).split(128):
            sub = take(data,idx)
            loss = cross_entropy(model(sub),sub["teacher"])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            val = cross_entropy(model(dev),dev["teacher"]).item()
        if val < best:
            best, state = val, {k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state)
    return model.eval()


@torch.no_grad()
def evaluate(model, data, **kwargs):
    p, q = model(data,**kwargs), data["teacher"]
    ce = cross_entropy(p,q).item()
    entropy = cross_entropy(q,q).item()
    return {"kl_nats_per_decision": max(0.,ce-entropy),
            "cross_entropy": ce,
            "agreement": ((p>=.5)==(q>=.5)).float().mean().item(),
            "brier_to_teacher": ((p-q)**2).mean().item(),
            "parameters": sum(v.numel() for v in model.parameters())}


@torch.no_grad()
def pair_score(model, pair):
    a,b=pair
    p, r=model(a),model(b)
    qa,qb=a["teacher"],b["teacher"]
    return {"mean_abs_student_delta": (p-r).abs().mean().item(),
            "mean_abs_teacher_delta": (qa-qb).abs().mean().item(),
            "delta_mae": ((p-r)-(qa-qb)).abs().mean().item()}


def self_test():
    assert oracle([0,2],0)[2] == 0
    assert oracle([2,0],0)[2] == 1
    assert oracle([1,3,3],0)[2] == -1
    assert oracle([3]*100,0)[3] == math.tanh(2)
    a,b=intervention(0,16,12)
    assert torch.equal(a["events"].sum(1),b["events"].sum(1))
    assert torch.equal(a["events"][:,-1],b["events"][:,-1])
    assert (a["teacher"] > b["teacher"]).all()
    assert pair_score(Policy("bag"),(a,b))["mean_abs_student_delta"] < 1e-7
    d=batch(0,"train",16,12)
    assert torch.equal(d["ids"],batch(0,"train",16,12)["ids"])
    assert not torch.equal(d["ids"],batch(0,"confirm",16,12)["ids"])
    for arm in ("base","arithmetic","static","context","bag","recurrent","oracle_state"):
        assert torch.isfinite(Policy(arm)(d)).all()
    print("self-tests passed")


def run(args):
    torch.set_num_threads(1)
    self_test()
    output = {"schema": "psm-dyn-01/v1", "scope": "synthetic_proxy",
              "upstream": SOURCES, "configuration": vars(args), "runs": []}
    for seed in range(args.seeds):
        train = batch(seed,"train",args.train,12)
        dev = batch(seed,"dev",args.eval,12)
        confirm = batch(seed,"confirm",args.eval,12)
        long = batch(seed,"long",args.eval,24)
        pair = intervention(seed,args.eval,24)
        models = {arm:fit(arm,8,train,dev,seed,args.epochs)
                  for arm in ("base","arithmetic","static","context","bag","oracle_state")}
        candidates = {w:fit("recurrent",w,train,dev,seed,args.epochs)
                      for w in (4,8,16)}
        width = min(candidates,key=lambda w:evaluate(candidates[w],dev)["cross_entropy"])
        models["recurrent"] = candidates[width]
        result = {"seed":seed,"selected_width":width,
                  "dev_widths":{w:evaluate(m,dev) for w,m in candidates.items()},
                  "arms":{}}
        for arm,model in models.items():
            result["arms"][arm]={"dev":evaluate(model,dev),
                                  "confirm":evaluate(model,confirm),
                                  "long":evaluate(model,long),
                                  "intervention":pair_score(model,pair)}
        result["recurrent_ablation"] = {
            "reset": evaluate(models["recurrent"],long,reset=True),
            "reverse_prefix": evaluate(models["recurrent"],long,shuffled=True)}
        output["runs"].append(result)
        print(json.dumps(result,sort_keys=True),flush=True)
    Path(args.out).parent.mkdir(parents=True,exist_ok=True)
    Path(args.out).write_text(json.dumps(output,indent=2,sort_keys=True)+"\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",type=int,default=5)
    p.add_argument("--epochs",type=int,default=45)
    p.add_argument("--train",type=int,default=768)
    p.add_argument("--eval",type=int,default=256)
    p.add_argument("--out",default="psm_dyn_results.json")
    args=p.parse_args()
    if min(args.seeds,args.epochs,args.train,args.eval) < 1 or args.seeds > 100000:
        p.error("positive sizes and at most 100000 seeds required")
    run(args)
