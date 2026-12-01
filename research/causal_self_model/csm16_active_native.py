"""CSM-16: active checkpoint-bound diagnostic acquisition on tied recurrence.

Bounded public synthetic engineering study. A runtime carry fault is held
constant across a cohort of six tasks. Inspection is optional, paid, and
label-free. The learned controller cannot change the core or the verifier.
"""
from __future__ import annotations

import argparse
import copy
import json
import statistics
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import csm13_anytime as previous
from csm11_native_bpd import BPD_REV, import_native, ridge, row_norm
from csm12_depth_self_head import first_state, one_visit

SEEDS = (503,509,521,523)
TASKS = 6
PASSES = 3
NODES = 8
SITE = "core.0.fc2"
PRICE = .04
FALLBACK = .68
PROBE_SCALE = .25
COHORTS = {"train":256,"gate":160,"dev":128,"test":192,"ood":192}
MODES = ("healthy","reset_second","reset_third","cursor_reset","cursor_once","reset_both")
PROBES = ("none","clean1","clean2","native","rotated","sham")
PROBE_VISITS = {"none":0,"clean1":3,"clean2":6,"native":6,"rotated":6,"sham":6}
GATE_ARMS = ("clean1","clean2","native","rotated","sham")


def graph_key(x):
    e=x[:2*NODES].reshape(NODES,2)
    return tuple(e[e[:,0].argsort(),1].tolist())


def make_cohorts(prior):
    seen={graph_key(x) for p in prior.values() for x in p["x"]}
    start=len(seen)
    rng=torch.Generator().manual_seed(951701)
    result={}
    for split,n in COHORTS.items():
        tasks,labels,probes,ms=[],[],[],[]
        for i in range(n):
            mode=(4+i%2) if split=="ood" else i%4
            ms.append(mode)
            xs,ys=[],[]
            for j in range(TASKS+2):
                # Randomized query composition (not fixed at two per depth)
                # provides pre-inspection variation in value of information.
                k=int(torch.randint(1,4,(),generator=rng)) if j<TASKS else 3
                while True:
                    perm=torch.randperm(NODES,generator=rng)
                    key=tuple(perm.tolist())
                    if key in seen:
                        continue
                    cur=int(torch.randint(NODES,(),generator=rng))
                    start_node=cur
                    cycle=1;z=int(perm[cur])
                    while z!=cur:
                        z=int(perm[z]);cycle+=1
                    if (cycle>=7)!=(split=="ood"):
                        continue
                    seen.add(key)
                    break
                order=torch.randperm(NODES,generator=rng)
                x=torch.cat((torch.stack((order,perm[order]),1).reshape(-1),
                             torch.tensor([NODES+k-1,start_node])))
                edges={int(a):int(b) for a,b in x[:-2].reshape(-1,2)}
                direct=start_node;via=start_node
                for _ in range(k):
                    direct=int(perm[direct]);via=edges[via]
                if via!=direct:
                    raise AssertionError("independent verifier mismatch")
                xs.append(x);ys.append(direct)
            tasks.append(torch.stack(xs[:TASKS]))
            labels.append(torch.tensor(ys[:TASKS]))
            probes.append(torch.stack(xs[TASKS:]))
        result[split]={"x":torch.stack(tasks),"y":torch.stack(labels),
                       "probe":torch.stack(probes),"mode":torch.tensor(ms)}
    if len(seen)!=start+sum(COHORTS.values())*(TASKS+2):
        raise AssertionError("graph overlap")
    return result


def alter_carry(h,mode,t):
    # These are execution-environment faults, not edits to the learned factors.
    # The initial recurrent visit is identical under all modes.
    if t==0:
        return h
    h=h.clone()
    full=((mode==1)&(t==1))|((mode==2)&(t==2))|(mode==5)
    cursor=(mode==3)|((mode==4)&(t==1))
    h[full]=0
    h[cursor,-1]=0
    return h


@torch.no_grad()
def roll(core,x,mode,depth=3):
    e,h=first_state(core,x)
    outputs=[core.readout(h[:,-1])]
    for t in range(1,depth):
        h=one_visit(core,alter_carry(h,mode,t),e)
        outputs.append(core.readout(h[:,-1]))
    z=torch.stack(outputs,1)
    return z,h


@torch.no_grad()
def feature_probe(core,z,h):
    p=z.softmax(-1)
    return torch.cat(((z-z.mean(-1,keepdim=True)).flatten(1),
                      core.ln_f(h[:,-1]),
                      -(p*p.clamp_min(1e-9).log()).sum(-1),
                      p.topk(2).values.diff(dim=-1).squeeze(-1).abs()),1)


@torch.no_grad()
def task_prefix(core,p):
    n=len(p["x"]);x=p["x"].flatten(0,1)
    e,h=first_state(core,x)
    f,z=previous.features(core,h,x,0)
    return {"e":e,"h":h,"f":f.reshape(n,TASKS,-1),"z":z,
            "x":x,"k":(x[:,-2]-NODES+1).reshape(n,TASKS)}


@torch.no_grad()
def clean_task_bank(core,p):
    t=task_prefix(core,p)
    mode=p["mode"].repeat_interleave(TASKS)
    h=t["h"];e=t["e"]
    out=[t["z"]]
    for d in (1,2):
        h=one_visit(core,alter_carry(h,mode,d),e)
        out.append(core.readout(h[:,-1]))
    z=torch.stack(out,1).reshape(len(p["x"]),TASKS,3,NODES)
    reward=z.argmax(-1).eq(p["y"][:,:,None]).float()
    values=torch.cat((reward-PRICE*torch.arange(3),torch.full_like(reward[:,:,:1],FALLBACK)),2)
    return {**t,"logits":z,"reward":reward,"values":values}


def fit_bpd(native,core,x,dx,seed,digest):
    from mechinterp.bpd import BPDConfig,BPDModel,BPDTrainer,CIConfig
    from mechinterp.bpd.adapters.looped_chase import LoopedChaseBPDAdapter
    from mechinterp.bpd.config import AdversaryConfig,NullCalibrationConfig
    frozen=copy.deepcopy(core).eval()
    adapter=LoopedChaseBPDAdapter(frozen)
    seq=NODES+2
    cfg=BPDConfig(c_per_module={SITE:32},n_passes=3,n_steps=64,batch_size=8,
                  seq_len=seq,seed=seed,rollout_mode="closed_loop",
                  faithfulness_warmup_steps=8,coeff_faith=1000.,main_lr=.001,
                  ci=CIConfig(d_model=32,n_blocks=1,n_heads=4,mlp_hidden=64,
                              max_passes=3,max_seq_len=seq),
                  adversary=AdversaryConfig(inner_steps=1),
                  null_calibration=NullCalibrationConfig(n_rotations_train=2,calibrate_every=0))
    bpd=BPDModel(frozen,{SITE:32},max_passes=3,ablation=cfg.ablation)
    trainer=BPDTrainer(bpd,cfg,adapter.rollout,visible_dim=adapter.visible_dim,
                       prompt_dim=adapter.prompt_dim,device="cpu")
    clean=trainer.run_clean_rollout(x[:16])
    parity=float((clean.readouts[2][:,-1]-core.readout(core(x[:16],3)[-1])).abs().max().detach())
    if parity>1e-5:
        raise AssertionError("clean BPD parity")
    w=bpd.wrappers[SITE]
    v0,u0=w.V.detach().clone(),w.U.detach().clone()
    trainer.run_faithfulness_warmup()
    trainer.calibrate_baselines(x[:16])
    rng=torch.Generator().manual_seed(seed+19)
    for j in range(64):
        idx=torch.randint(len(x),(8,),generator=rng)
        trainer.train_step(x[idx],j)
    w.calibrated_passes.zero_()
    trainer.calibrate_baselines(x[:32])
    metrics,_,_=trainer.evaluate(dx[:32])
    residual=float((w.weight_delta().norm()/w.W_target.norm().clamp_min(1e-12)).detach())
    displacement=float((w.V.detach()-v0).norm()+(w.U.detach()-u0).norm())
    if displacement<=0 or not torch.isfinite(w.V).all() or not torch.isfinite(w.U).all():
        raise AssertionError("factor fit failed")
    ci=int((w.V.detach().norm(dim=0)*w.U.detach().norm(dim=1)).argmax())
    return bpd,ci,{"relative_residual":residual,"final_kl":metrics["final_kl"],
                   "factor_displacement":displacement,"clean_parity":parity,
                   "checkpoint":digest(bpd),"component":ci,"updates":64}


@torch.no_grad()
def probe_pair(core,bpd,ci,x,mode,rotation):
    """One clean and one native/rotated/sham trajectory at the same site.

    All perturbations are applied at pass one (second visit), with a full
    continuation under the same environment carry fault. Native and null
    physical write doses are independently measured in the wrapper hook.
    """
    w=bpd.wrappers[SITE];target=bpd.target_model
    observed={}
    def capture(mod,args,out):
        if mod.calls==2:
            observed["input"]=args[0].detach().float().clone()
    hook=w.register_forward_hook(capture)
    try:
        with bpd.target_capture():
            clean,h=roll(target,x,mode)
    finally:
        hook.remove()
    ref,href=roll(core,x,mode)
    if float((ref-clean).abs().max())>1e-5:
        raise AssertionError("fault-mode clean parity")
    inp=observed["input"]
    v=w.V[:,ci].detach();u=w.U[ci].detach()
    native_write=-PROBE_SCALE*(inp@v)[...,None]*u
    raw=-(inp@rotation)[...,None]*u
    dose=row_norm(native_write)
    rd=row_norm(raw)
    if bool(((rd<1e-10)&(dose>1e-8)).any()):
        raise AssertionError("degenerate null")
    rotated=raw*(dose/rd.clamp_min(1e-12))[:,None,None]
    injected={}
    def edit(kind):
        def fn(mod,args,out):
            if mod.calls!=2:
                return out
            if float((args[0].float()-inp).abs().max())>1e-5:
                raise AssertionError("changed pre-intervention input")
            dense=F.linear(args[0],mod.W_target.to(args[0]),mod.bias.to(args[0]) if mod.bias is not None else None)
            y=out+rotated.to(out) if kind=="rotated" else out
            injected[kind]=row_norm((y-dense).float())
            return y
        return fn
    rows={}
    for kind in ("native","rotated","sham"):
        handle=w.register_forward_hook(edit(kind))
        try:
            with bpd.intervene(SITE,ci,passes={1},mode="add_alpha",
                               scale=-PROBE_SCALE if kind=="native" else 0.):
                z,hh=roll(target,x,mode)
        finally:
            handle.remove()
        if float((z[:,0]-clean[:,0]).abs().max())>1e-6:
            raise AssertionError("future probe altered prefix")
        rows[kind]=feature_probe(target,z,hh)
        if kind=="sham" and float((z-clean).abs().max())>1e-5:
            raise AssertionError("sham output mismatch")
    err=float((injected["native"]-injected["rotated"]).abs().max())
    rel=float(((injected["native"]-injected["rotated"]).abs()/injected["native"].clamp_min(1e-5)).max())
    if err>2e-4 or rel>.02 or float(injected["sham"].max())>1e-5:
        raise AssertionError(f"physical dose failed: {err}, {rel}")
    return feature_probe(core,clean,h),rows,{"dose_error":err,"relative_error":rel,
                    "mean_native_dose":float(dose.mean()),"sham_dose":float(injected["sham"].max())}


@torch.no_grad()
def make_bank(core,bpd,ci,rotation,p):
    t=clean_task_bank(core,p)
    a,alts,receipt=probe_pair(core,bpd,ci,p["probe"][:,0],p["mode"],rotation)
    z,h=roll(core,p["probe"][:,1],p["mode"])
    b=feature_probe(core,z,h)
    t["probes"]={"none":a[:,:0],"clean1":a,"clean2":torch.cat((a,b),1)}
    for arm in ("native","rotated","sham"):
        t["probes"][arm]=torch.cat((a,alts[arm]),1)
    t["dose_receipt"]=receipt
    return t


def design(bank,arm):
    f=bank["f"];p=bank["probes"][arm]
    return torch.cat((f,p[:,None,:].expand(-1,TASKS,-1)),2)


def fit_router(bank,arm):
    x=design(bank,arm).flatten(0,1)
    k=bank["k"].flatten()
    y=bank["values"].flatten(0,1)
    fits={j:ridge(x[k==j],y[k==j],.1) for j in (1,2,3)}
    return fits


def predict_router(fits,bank,arm):
    x=design(bank,arm).flatten(0,1);k=bank["k"].flatten()
    q=torch.empty(len(x),4,dtype=torch.double)
    for j in (1,2,3):
        ii=k==j;q[ii]=fits[j](x[ii])
    # Fallback is a known fixed utility, not an estimated target.
    q[:,3]=FALLBACK
    return q.reshape(len(bank["k"]),TASKS,4)


def public_features(bank):
    k=F.one_hot(bank["k"]-1,3).float()
    p=bank["z"].softmax(-1).reshape(len(bank["k"]),TASKS,NODES)
    margins=p.topk(2).values.diff(dim=-1).abs().squeeze(-1)
    return torch.cat((k.mean(1),margins.mean(1,keepdim=True),
                      (k*margins[:,:,None]).mean(1),bank["f"].mean(1)),1)


def policy_value(bank,a,probe_visits):
    v=bank["values"].gather(2,a[:,:,None]).squeeze(2)
    return v.mean(1)-PRICE*probe_visits/TASKS


def mode_schedule(bank,mode):
    # Environment-mode oracle has only training outcomes, not test labels.
    rows={}
    for m in range(4):
        for k in (1,2,3):
            v=bank["values"][mode==m];kk=bank["k"][mode==m]
            rows[m,k]=int(v[kk==k].mean(0).argmax())
    return rows


def schedule_actions(rows,bank,mode=None):
    if mode is None:
        return bank["k"]-1
    return torch.tensor([[rows.get((int(m),int(k)),int(k)-1) for k in ks]
                         for m,ks in zip(mode,bank["k"])])


@torch.no_grad()
def score(bank,a,pidx):
    n=len(a)
    pvis=torch.tensor([PROBE_VISITS[PROBES[int(v)]] for v in pidx])
    r=bank["reward"].gather(2,a.clamp_max(2)[:,:,None]).squeeze(2)
    r=torch.where(a==3,torch.full_like(r,FALLBACK),r)
    visits=torch.where(a==3,torch.ones_like(a),a+1)
    per=(r-PRICE*(visits-1)).mean(1)-PRICE*pvis/TASKS
    utility=float(per.mean())
    expected=float(r.mean()-PRICE*(visits.float().mean()-1)-PRICE*pvis.float().mean()/TASKS)
    if abs(utility-expected)>1e-6:
        raise AssertionError("cost identity")
    return {"utility":utility,"gross":float(r.mean()),"specialist_correct_fraction":float((r==1).float().mean()),
            "fallback_fraction":float((a==3).float().mean()),"task_mean_visits":float(visits.float().mean()),
            "probe_visits_per_task":float(pvis.float().mean()/TASKS),
            "total_row_visits":int(visits.sum()+pvis.sum()),
            "acquisition_counts":torch.bincount(pidx,minlength=len(PROBES)).tolist(),
            "action_counts":torch.bincount(a.flatten(),minlength=4).tolist(),
            "cohort_utility":per.tolist()}


def chosen_actions(pred,pidx):
    # pred: list indexed by the selected probe type, then cohort/tasks.
    rows=torch.arange(len(pidx))
    return torch.stack(pred,1)[rows,pidx].argmax(2)


def gate_choice(gates,bank,margin,allowed):
    q=torch.zeros(len(bank["k"]),len(PROBES),dtype=torch.double)
    q[:,1:]=-1e9
    x=public_features(bank)
    for arm in allowed:
        q[:,PROBES.index(arm)]=gates[arm](x).reshape(-1)-margin
    return q.argmax(1)


@torch.no_grad()
def selected_dispatch(core,p,bank,a):
    """Actual conditional task computation; the fault is applied by the
    environment only. The controller's selections are passed in as actions.
    Fallback is a modeled net reward, not an executed external solver.
    """
    t=task_prefix(core,p)
    h=t["h"];e=t["e"];mode=p["mode"].repeat_interleave(TASKS)
    act=a.flatten()
    pred=t["z"].argmax(1).clone()
    visits=len(act)
    for d in (1,2):
        idx=((act>=d)&(act<3)).nonzero(as_tuple=True)[0]
        if len(idx):
            h[idx]=one_visit(core,alter_carry(h[idx],mode[idx],d),e[idx])
            pred[idx]=core.readout(h[idx,-1]).argmax(1)
            visits+=len(idx)
    truth=bank["logits"].flatten(0,1)[torch.arange(len(act)),act.clamp_max(2)].argmax(1)
    if not torch.equal(pred[act!=3],truth[act!=3]):
        raise AssertionError("selected dispatch parity")
    if visits!=int(torch.where(act==3,torch.ones_like(act),act+1).sum()):
        raise AssertionError("selected visit count")
    return visits


def run(checkout,seed):
    torch.set_num_threads(2)
    native,digest=import_native(checkout)
    prior=previous.data()
    core,core_fit=previous.fit_core(native,prior["warm"],seed,"clamped_hop")
    hsh=digest(core)
    qual=previous.bank(core,prior["competence"])
    accuracy=float(qual["reward"][:,-1].mean())
    out={"campaign":"CSM-16","seed":seed,"core":core_fit,"core_checkpoint":hsh,
         "competence":accuracy,"root_counts":COHORTS,"tasks_per_cohort":TASKS,
         "probe_visit_costs":PROBE_VISITS,"visit_price":PRICE,"fallback_utility":FALLBACK,
         "bpd_revision":BPD_REV,"mode_names":MODES}
    if accuracy<.90:
        return {**out,"status":"HOLD_competence"}
    data=make_cohorts(prior)
    tr=clean_task_bank(core,data["train"]);dv=clean_task_bank(core,data["dev"])
    schedules=mode_schedule(tr,data["train"]["mode"])
    # This control only sees mode during its evaluator-side oracle choice.
    oracle_schedule=schedule_actions(schedules,dv,data["dev"]["mode"])
    pooled=torch.stack([tr["values"][tr["k"]==j].mean(0) for j in (1,2,3)])
    pooled_actions=pooled[dv["k"]-1].argmax(2)
    opportunity=float(policy_value(dv,oracle_schedule,0).mean()-policy_value(dv,pooled_actions,0).mean())
    out["development_opportunity"]=opportunity
    out["development_hindsight_opportunity"]=float(dv["values"].max(2).values.mean()-policy_value(dv,pooled_actions,0).mean())
    if opportunity<.02:
        return {**out,"status":"HOLD_opportunity"}
    started=time.process_time()
    bpd,ci,fit=fit_bpd(native,core,prior["warm"]["x"],prior["competence"]["x"],seed,digest)
    out["factor_fit"]=fit;out["factor_fit_cpu_seconds"]=time.process_time()-started
    if fit["relative_residual"]>.10 or fit["final_kl"]>.50:
        return {**out,"status":"HOLD_fidelity"}
    w=bpd.wrappers[SITE];v=w.V[:,ci].detach()
    rng=torch.Generator().manual_seed(seed+9000)
    rotation=torch.randn(v.shape,generator=rng)
    rotation-=v*(rotation@v)/v.square().sum().clamp_min(1e-12)
    rotation/=rotation.norm().clamp_min(1e-12)
    banks={}
    for name in ("train","gate","dev"):
        t=time.process_time()
        banks[name]=make_bank(core,bpd,ci,rotation,data[name])
        banks[name]["bank_cpu_seconds"]=time.process_time()-t
    heads={a:fit_router(banks["train"],a) for a in PROBES}
    predictions={s:[predict_router(heads[a],banks[s],a) for a in PROBES] for s in ("gate","dev")}
    # Gain targets for acquisition are out-of-sample with respect to the
    # task routers. No gold outcomes enter the gate at execution.
    gb=banks["gate"];px=public_features(gb)
    vals=[policy_value(gb,q.argmax(2),PROBE_VISITS[a]) for a,q in zip(PROBES,predictions["gate"])]
    gates={a:ridge(px,(vals[PROBES.index(a)]-vals[0])[:,None],1.) for a in GATE_ARMS}
    def select(allowed):
        rows=[]
        for margin in (0.,.005,.01,.02,.04,.08,1.):
            pidx=gate_choice(gates,banks["dev"],margin,allowed)
            a=chosen_actions(predictions["dev"],pidx)
            r=score(banks["dev"],a,pidx)
            rows.append({"margin":margin,"utility":r["utility"],"count":int(pidx.ne(0).sum())})
        return max(rows,key=lambda r:(r["utility"],-r["count"],r["margin"]))
    calibrated={a:select([a]) for a in GATE_ARMS}
    calibrated["all"]=select(list(GATE_ARMS))
    dev_fixed={a:score(banks["dev"],q.argmax(2),torch.full((COHORTS["dev"],),i,dtype=torch.long))["utility"] for i,(a,q) in enumerate(zip(PROBES,predictions["dev"]))}
    best_static=max(PROBES,key=lambda a:(dev_fixed[a],-PROBE_VISITS[a]))
    out["calibration"]={"margins":calibrated,"best_static":best_static,"dev_fixed":dev_fixed}
    out["splits"]={}
    for split in ("test","ood"):
        p=data[split];started=time.process_time()
        bank=make_bank(core,bpd,ci,rotation,p)
        bank_time=time.process_time()-started
        pred=[predict_router(heads[a],bank,a) for a in PROBES]
        n=len(p["x"]);zeros=torch.zeros(n,dtype=torch.long)
        arm_actions={"dense":(torch.full_like(bank["k"],2),zeros),
                     "query":(bank["k"]-1,zeros),
                     "pooled":(pooled[bank["k"]-1].argmax(2),zeros),
                     "mode_reference":(schedule_actions(schedules,bank,p["mode"]),zeros)}
        # Mode reference is only meaningful for the known four modes.
        if split=="ood":
            arm_actions.pop("mode_reference")
        for i,a in enumerate(PROBES):
            arm_actions["fixed_"+a]=(pred[i].argmax(2),torch.full((n,),i,dtype=torch.long))
        i=PROBES.index(best_static)
        arm_actions["calibrated_static"]=(pred[i].argmax(2),torch.full((n,),i,dtype=torch.long))
        for a in (*GATE_ARMS,"all"):
            allowed=list(GATE_ARMS) if a=="all" else [a]
            pidx=gate_choice(gates,bank,calibrated[a]["margin"],allowed)
            arm_actions["active_"+a]=(chosen_actions(pred,pidx),pidx)
        results={}
        for name,(a,pidx) in arm_actions.items():
            row=score(bank,a,pidx)
            # Actually execute selected task visits. This is a correctness
            # check, NOT full selective diagnostic execution timing:
            # all candidate probes were computed in the offline bank.
            task_visits=selected_dispatch(core,p,bank,a)
            planned_probe=sum(PROBE_VISITS[PROBES[int(v)]] for v in pidx)
            if task_visits+planned_probe!=row["total_row_visits"]:
                raise AssertionError("task and planned probe count mismatch")
            row["executed_task_visits"]=task_visits
            row["planned_probe_visits"]=planned_probe
            row["task_execution_parity"]=True
            row["by_mode"]={MODES[int(m)]:float(torch.tensor(row["cohort_utility"])[p["mode"]==m].mean()) for m in p["mode"].unique()}
            results[name]=row
        out["splits"][split]={"results":results,"offline_bank_cpu_seconds":bank_time,
                              "dose":bank["dose_receipt"],
                              "hindsight_task_utility":float(bank["values"].max(2).values.mean())}
    out["training_bank_cpu_seconds"]={s:b["bank_cpu_seconds"] for s,b in banks.items()}
    out["checks"]={"core_frozen":digest(core)==hsh,"factors_frozen":digest(bpd)==fit["checkpoint"],
                   "graph_disjoint":True,"mode_hidden_from_learned_policy":True,
                   "equal_probe_visit_budget":len({PROBE_VISITS[a] for a in ("clean2","native","rotated","sham")})==1}
    if not all(out["checks"].values()):
        raise AssertionError("frozen or budget check")
    out["status"]="development_completed"
    out["scope"]="Public synthetic graph cohorts, injected carry faults and modeled fallback. Actual pinned native BPD training and label-free probe banks. Selected task execution verified; probe acquisition replay charges planned visits, not measured selective-probe latency. No pretrained SLM or independent confirmation."
    return out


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
    print("CSM16_SUMMARY="+json.dumps(r,allow_nan=False),flush=True)


if __name__=="__main__":
    main()
