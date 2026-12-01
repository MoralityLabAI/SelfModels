"""CSM-11: native BPD component diagnostics for frozen residual routing.

Public synthetic development protocol. No external model modifications.
All predictions and candidate actions are constructed before the verifier
outcomes are used for router fitting or evaluation.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

BPD_REV = "2545440e57fbfac4f10eb71331fa49fa46f94ed0"
SEEDS = (479, 487, 491, 499)
NODES = 8
PASSES = 3
SITE = "core.0.fc2"
STRENGTHS = (0.0, 0.25, 0.5, 1.0, 2.0)
PROBE_SCALE = 0.25
ROOT_COUNTS = {"warm": 2048, "factor_dev": 128, "adapt": 512,
               "router_train": 512, "router_dev": 256, "test": 384, "ood": 384}
ARMS = ("clean", "native_now", "native_later", "rotated_now",
        "rotated_later", "shuffled_later", "both_native", "both_rotated")


def import_native(checkout: Path):
    checkout = checkout.resolve()
    sha = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if sha != BPD_REV:
        raise ValueError("BPD revision mismatch")
    subprocess.run(["git", "-C", str(checkout), "diff", "--quiet", "HEAD", "--", "mechinterp"], check=True)
    sys.path.insert(0, str(checkout))
    from mechinterp.bpd.experiments.loop_reinforcement import native_pilot as native
    from mechinterp.bpd.experiments.loop_reinforcement.checkpoint_credit import model_digest
    if not Path(native.__file__).resolve().is_relative_to(checkout):
        raise ValueError("native BPD import escaped pinned checkout")
    return native, model_digest


def data():
    """Entire labeled graphs, rather than graph/start pairs, are split disjoint."""
    g = torch.Generator().manual_seed(641001)
    seen = set()
    pools = {}
    for name, n in ROOT_COUNTS.items():
        rows, ys, keys, cycles = [], [], [], []
        while len(rows) < n:
            perm = torch.randperm(NODES, generator=g)
            key = tuple(perm.tolist())
            if key in seen:
                continue
            start = int(torch.randint(NODES, (), generator=g))
            cur, cycle = int(perm[start]), 1
            while cur != start:
                cur = int(perm[cur])
                cycle += 1
            if (cycle >= 7) != (name == "ood"):
                continue
            order = torch.randperm(NODES, generator=g)
            x = torch.cat((torch.stack((order, perm[order]), 1).reshape(-1), torch.tensor([start])))
            # Reconstruct the task from the actual presented tokens.
            edges = {int(i): int(j) for i, j in x[:-1].reshape(-1, 2)}
            y = []
            cur = start
            for _ in range(PASSES):
                cur = edges[cur]
                y.append(cur)
            direct = start
            for answer in y:
                direct = int(perm[direct])
                if answer != direct:
                    raise AssertionError("verifier mismatch")
            seen.add(key)
            rows.append(x)
            ys.append(y)
            keys.append(",".join(map(str, key)))
            cycles.append(cycle)
        pools[name] = (torch.stack(rows), torch.tensor(ys), keys, cycles)
    if len(seen) != sum(ROOT_COUNTS.values()):
        raise AssertionError("graph leakage")
    return pools


@torch.no_grad()
def core_features(core, x):
    h = core(x, PASSES)
    z = core.readout(h).transpose(0, 1).contiguous()
    # Normalized hidden features preserve the original head's normalization.
    return z, core.ln_f(h[-1])


def train_residual(core, x, y, seed):
    z, h = core_features(core, x)
    head = nn.Linear(h.shape[-1], NODES)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    opt = torch.optim.AdamW(head.parameters(), lr=.005, weight_decay=.01)
    g = torch.Generator().manual_seed(seed + 1000)
    losses = []
    for _ in range(160):
        idx = torch.randint(len(x), (32,), generator=g)
        d = 2 * head(h[idx]).tanh()
        loss = F.cross_entropy(z[idx, -1] + d, y[idx, -1]) + .02 * d.square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    return head.eval(), {"parameters": sum(p.numel() for p in head.parameters()),
                         "updates": 160, "presentations": 5120,
                         "first_loss": losses[0], "last_loss": losses[-1]}


def row_norm(x):
    return x.flatten(1).norm(dim=1)


@torch.no_grad()
def diagnostic_bank(core, bpd, trainer, head, x, components, rotation_seed, shuffle_seed):
    """True native add-alpha and per-root matched random-read perturbations.

    The null uses a fixed random read direction orthogonal to the fitted V,
    the same fitted U, and a per-root scalar to match the realized pre-
    rescaling physical-write norm. Both use the same intervention pass and
    full closed-loop continuation. No answer labels are an input.
    """
    begin = time.process_time()
    z, h = core_features(core, x)
    d = 2 * head(h).tanh()
    logits = z[:, -1, None, :] + torch.tensor(STRENGTHS)[None, :, None] * d[:, None, :]
    predictions = logits.argmax(-1)
    probs = z.softmax(-1)
    clean_features = torch.cat((
        (z - z.mean(-1, keepdim=True)).flatten(1), h, d,
        (-(probs * probs.clamp_min(1e-9).log()).sum(-1)),
        probs.topk(2).values.diff(dim=-1).squeeze(-1).abs(),
        logits.softmax(-1).topk(2).values.diff(dim=-1).squeeze(-1).abs(),
        predictions.eq(predictions[:, :1]).float(),
    ), dim=1)
    base_time = time.process_time() - begin
    begin = time.process_time()
    w = bpd.wrappers[SITE]
    tr = trainer.run_clean_rollout(x)
    clean = torch.stack([tr.readouts[t][:, -1] for t in range(PASSES)], dim=1)
    parity = float((clean-z).abs().max())
    if parity > 1e-5:
        raise AssertionError("native clean/readout parity")
    module_inputs = tr.module_inputs[SITE]
    adapter = trainer.rollout_adapter
    clean_calls = 1
    # Native sham at an interior pass.
    with bpd.intervene(SITE, components[0], passes={1}, mode="add_alpha", scale=0.0):
        sham, _, _, _ = adapter(x, PASSES, 0, None)
    sham_error = float((sham[2][:, -1]-clean[:, 2]).abs().max())
    if sham_error > 1e-5:
        raise AssertionError("zero-dose sham mismatch")
    true_now, true_later, null_now, null_later = [], [], [], []
    receipts = []
    rng = torch.Generator().manual_seed(rotation_seed)
    for pass_idx in (0, 1):
        for ci in components:
            v, u = w.V[:, ci].detach(), w.U[ci].detach()
            inp = module_inputs[:, pass_idx].float()
            r = torch.randn(v.shape, generator=rng)
            r -= v * (r @ v) / v.square().sum().clamp_min(1e-12)
            r /= r.norm().clamp_min(1e-12)
            target = -PROBE_SCALE * (inp @ v)[..., None] * u
            raw = -(inp @ r)[..., None] * u
            denom = row_norm(raw)
            dose = row_norm(target)
            if bool(((denom < 1e-10) & (dose > 1e-8)).any()):
                raise AssertionError("degenerate rotated-read control")
            scale = dose / denom.clamp_min(1e-12)
            rotated = raw * scale[:, None, None]
            # Observe realized injection, including float rounding. The hook
            # never uses target labels and runs only at the named physical call.
            realized = {}
            def hook(kind):
                def apply(module, args, out):
                    if module.calls != pass_idx + 1:
                        return out
                    if float((args[0].float()-inp).abs().max()) > 1e-5:
                        raise AssertionError("pre-intervention site input changed")
                    dense = F.linear(args[0], module.W_target.to(args[0]), module.bias.to(args[0]) if module.bias is not None else None)
                    result = out if kind == "native" else out + rotated.to(out)
                    realized[kind] = row_norm((result-dense).float())
                    return result
                return apply
            handle = w.register_forward_hook(hook("native"))
            try:
                with bpd.intervene(SITE, ci, passes={pass_idx}, mode="add_alpha", scale=-PROBE_SCALE):
                    out, _, _, _ = adapter(x, PASSES, 0, None)
            finally:
                handle.remove()
            handle = w.register_forward_hook(hook("rotated"))
            try:
                with bpd.intervene(SITE, ci, passes={pass_idx}, mode="add_alpha", scale=0.0):
                    control, _, _, _ = adapter(x, PASSES, 0, None)
            finally:
                handle.remove()
            if set(realized) != {"native", "rotated"}:
                raise AssertionError("missing physical-site dose")
            dose_err = float((realized["native"]-realized["rotated"]).abs().max())
            dose_rel = float(((realized["native"]-realized["rotated"]).abs() / realized["native"].clamp_min(1e-5)).max())
            if dose_err > 2e-4 or dose_rel > .02:
                raise AssertionError(f"unmatched physical dose {dose_err} {dose_rel}")
            if pass_idx:
                for alt in (out, control):
                    if float((alt[pass_idx-1][:, -1]-clean[:, pass_idx-1]).abs().max()) > 1e-6:
                        raise AssertionError("future probe changed earlier output")
            def effect(alt, tau):
                a = clean[:, tau].softmax(-1)
                b = alt[tau][:, -1].softmax(-1)
                top = a.argmax(-1, keepdim=True)
                return torch.stack(((a-b).gather(1, top).squeeze(1),
                                    (a-b).abs().sum(-1)/2,
                                    a.argmax(-1).ne(b.argmax(-1)).float(),
                                    dose.log1p()), dim=1)
            true_now.append(effect(out, pass_idx))
            true_later.append(effect(out, 2))
            null_now.append(effect(control, pass_idx))
            null_later.append(effect(control, 2))
            receipts.append({"pass": pass_idx, "component": ci, "dose_mean": float(dose.mean()),
                             "max_realized_dose_error": dose_err, "max_relative_error": dose_rel,
                             "native_final_tv": float(true_later[-1][:,1].mean()),
                             "rotated_final_tv": float(null_later[-1][:,1].mean())})
    now, later, rn, rl = [torch.cat(a, dim=1) for a in (true_now,true_later,null_now,null_later)]
    if not bool(torch.isfinite(torch.cat((clean_features, now, later, rn, rl),1)).all()):
        raise AssertionError("nonfinite router features")
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(shuffle_seed))
    features = {"clean": clean_features}
    for name, extra in (("native_now",now),("native_later",later),("rotated_now",rn),
                        ("rotated_later",rl),("shuffled_later",later[perm]),
                        ("both_native",torch.cat((now,later),1)),("both_rotated",torch.cat((rn,rl),1))):
        features[name] = torch.cat((clean_features,extra),1)
    return {"features":features,"predictions":predictions,"logits":logits,
            "diagnostics":{"clean_parity":parity,"sham_error":sham_error,"site_doses":receipts,
                           "base_cpu_seconds":base_time,"diagnostic_cpu_seconds":time.process_time()-begin,
                           "base_row_visits":len(x)*PASSES,
                           "diagnostic_row_visits":len(x)*PASSES*(2+8),
                           "rotation_seed":rotation_seed,"shuffle_seed":shuffle_seed}}


def targets(bank, y):
    return bank["predictions"].eq(y[:, -1, None]).float()


def metrics(bank, y, a):
    reward = targets(bank, y)
    rows = torch.arange(len(y))
    chosen = reward[rows, a]
    base = reward[:,0]
    return {"accuracy":float(chosen.mean()),"base_accuracy":float(base.mean()),
            "rescue":int(((chosen==1)&(base==0)).sum()),
            "damage":int(((chosen==0)&(base==1)).sum()),
            "active_fraction":float(a.ne(0).float().mean()),
            "nll":float(F.cross_entropy(bank["logits"][rows,a],y[:,-1])),
            "oracle_accuracy":float(reward.max(1).values.mean()),
            "action_counts":torch.bincount(a,minlength=len(STRENGTHS)).tolist()}


def ridge(x, y, reg):
    mu, sd = x.double().mean(0), x.double().std(0,unbiased=False).clamp_min(1e-5)
    def design(v):
        a=(v.double()-mu)/sd
        return torch.cat((torch.ones(len(v),1,dtype=torch.double),a),1)
    a=design(x)
    eye=torch.eye(a.shape[1],dtype=torch.double)*reg
    eye[0,0]=1e-9
    w=torch.linalg.solve(a.T@a/len(a)+eye,a.T@y.double()/len(a))
    return lambda v: design(v)@w


def action(p, margin):
    # No residual is the legal fallback. Train target is hard verifier gain.
    top=p[:,1:].argmax(1)+1
    best=p.gather(1,top[:,None]).squeeze(1)
    return torch.where(best>margin,top,0)


def select_router(name, train, dev, ty, dy):
    gains=targets(train,ty)-targets(train,ty)[:,:1]
    best=None
    for reg in (.01,.1,1.0):
        predict=ridge(train["features"][name],gains,reg)
        p=predict(dev["features"][name])
        for margin in (0.,.01,.025,.05):
            a=action(p,margin)
            m=metrics(dev,dy,a)
            key=(m["accuracy"],-m["active_fraction"],reg,margin)
            if best is None or key>best[0]:
                best=(key,predict,reg,margin,m)
    return best[1:]


def run(checkout, seed):
    torch.set_num_threads(2)
    native, digest=import_native(checkout)
    pools=data()
    x,y,_,_=pools["warm"]
    core,sft=native.fit_core(seed,1200,x,y)
    core.eval()
    checkpoint=digest(core)
    qx,qy,_,_=pools["factor_dev"]
    accuracy=native.accuracy(core,qx,qy)
    result={"campaign":"CSM-11","seed":seed,"scope":"native BPD on synthetic tied pointer-chase transformer; public graph-disjoint development; no pretrained SLM","root_counts":ROOT_COUNTS,"graph_overlap":0,"core":sft,"core_checkpoint":checkpoint,"core_dev_accuracy":accuracy,"bpd_revision":BPD_REV}
    if accuracy<.65:
        return {**result,"status":"HOLD_competence"}
    t=time.process_time()
    bpd,trainer,receipt=native.fit_factors(core,x,64,seed)
    fit_seconds=time.process_time()-t
    fit_metrics,_,_=trainer.evaluate(qx[:32])
    result["factor_fit"]={k:v for k,v in receipt.items() if k!="history"}
    result["factor_metrics"]=fit_metrics
    result["factor_fit_cpu_seconds"]=fit_seconds
    if receipt["relative_weight_residual"]>.10 or fit_metrics["final_kl"]>.50:
        return {**result,"status":"HOLD_fidelity"}
    w=bpd.wrappers[SITE]
    components=(w.V.detach().norm(dim=0)*w.U.detach().norm(dim=1)).argsort(descending=True,stable=True)[:2].tolist()
    ax,ay,_,_=pools["adapt"]
    head,head_receipt=train_residual(core,ax,ay,seed)
    result["residual"]=head_receipt
    result["residual_checkpoint"]=digest(head)
    factor_hash=digest(bpd)
    result["factor_checkpoint_post_calibration"]=factor_hash
    result["component_ids"]=components
    def bank(name,k):
        xx,_,_,_=pools[name]
        return diagnostic_bank(core,bpd,trainer,head,xx,components,seed+3000,seed+5000+k)
    tr,dv=bank("router_train",0),bank("router_dev",1)
    ty,dy=pools["router_train"][1],pools["router_dev"][1]
    constant=max(range(len(STRENGTHS)),key=lambda k:(metrics(dv,dy,torch.full((len(dy),),k,dtype=torch.long))["accuracy"],-k))
    fitted={name:select_router(name,tr,dv,ty,dy) for name in ARMS}
    # Only now extract held-out and OOD diagnostic banks.
    tests={name:bank(name,i+2) for i,name in enumerate(("test","ood"))}
    result["diagnostics"]={"router_train":tr["diagnostics"],"router_dev":dv["diagnostics"],**{k:v["diagnostics"] for k,v in tests.items()}}
    result["arms"]={}
    for name,b in tests.items():
        yy=pools[name][1]
        row={"off":metrics(b,yy,torch.zeros(len(yy),dtype=torch.long)),
             "constant":metrics(b,yy,torch.full((len(yy),),constant,dtype=torch.long))}
        for arm,(predict,reg,margin,dev_metrics) in fitted.items():
            pred=predict(b["features"][arm])
            row[arm]={**metrics(b,yy,action(pred,margin)),"reg":reg,"margin":margin,
                      "dev_accuracy":dev_metrics["accuracy"],
                      "gain_mse":float((pred-(targets(b,yy)-targets(b,yy)[:,:1])).square().mean()),
                      "feature_count":b["features"][arm].shape[1]}
        result["arms"][name]=row
    result["constant_strength"]=STRENGTHS[constant]
    result["checks"]={"core_frozen":digest(core)==checkpoint,"factors_frozen":digest(bpd)==factor_hash,
                      "residual_frozen":digest(head)==result["residual_checkpoint"],"graph_disjoint":True}
    if not all(result["checks"].values()):
        raise AssertionError("stale or modified checkpoint")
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
    r=run(a.bpd_checkout,a.seed)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    print("CSM11_SUMMARY="+json.dumps(r,allow_nan=False),flush=True)


if __name__=="__main__":
    main()
