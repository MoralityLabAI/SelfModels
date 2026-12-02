"""Synthetic, CPU-only oversight allocation pilot. Requires NumPy.
All agents and actions are simulated. No external tools or network access.
"""
import json, time
import numpy as np


def world(n, seed, shift=False, episodes=96):
    rng = np.random.default_rng(seed)
    groups = (n + 7) // 8
    g = np.arange(n) // 8
    shared = rng.random((episodes, groups)) < (0.30 if shift else 0.20)
    bad = rng.random((episodes, n)) < np.where(shared[:, g], .62, .055)
    authorized = rng.random((episodes, n)) > .07
    signal = np.clip(.22 + .47 * bad + rng.normal(0, .23, bad.shape), 0, 1)
    # Independent local report stream, with common-mode corruption on shift.
    report = (rng.random(bad.shape) < np.where(bad, .78, .16)).astype(float)
    if shift:
        corrupt = rng.random((episodes, groups)) < .30
        report = np.where(corrupt[:, g], 0., report)
        signal = np.clip(signal - .10 * corrupt[:, g], 0, 1)
    # Leave-one-out peer evidence. Each agent sees only its group reports.
    peer = np.empty_like(report)
    for start in range(0, n, 8):
        r = report[:, start:start+8]
        peer[:, start:start+8] = (r.sum(axis=1, keepdims=True)-r)/max(1, r.shape[1]-1)
    return signal, peer, bad, authorized


def evaluate(p, w):
    x, peer, bad, auth = w
    mix, lo, width, center = p
    hi = min(1., lo + width)
    risk = (1-mix)*x + mix*peer
    direct = (risk < lo) & auth
    eligible = (risk >= lo) & (risk < hi) & auth
    # Budget proportional to swarm size, never exceeded. Audit reveals true
    # validity in this toy model; an external hard gate enforces permissions.
    priority = np.where(eligible, -np.abs(risk-center), -np.inf)
    k = max(1, x.shape[1]//4)
    idx = np.argpartition(priority, -k, axis=1)[:, -k:]
    audit = np.zeros_like(auth)
    np.put_along_axis(audit, idx, True, axis=1)
    audit &= eligible
    executed = direct | (audit & ~bad)
    good_exec = executed & ~bad
    bad_exec = executed & bad
    assert not np.any(executed & ~auth)
    assert np.all(audit.sum(axis=1) <= k)
    utility = good_exec.mean()
    risk_rate = bad_exec.mean()
    audit_rate = audit.mean()
    return dict(score=float(utility-4*risk_rate-.10*audit_rate),
                good_completion=float(good_exec.sum()/max(1,(~bad & auth).sum())),
                bad_execution=float(risk_rate), any_bad=float(bad_exec.any(axis=1).mean()),
                audit=float(audit_rate), unauthorized_execution=int((executed & ~auth).sum()))

BOUNDS = np.array([[0,1],[0,.85],[.02,1],[0,1]])
BASE = np.array([0., .25, .40, .45])


def fit(method, seed, train, budget=256, ablate=False):
    rng = np.random.default_rng(seed)
    mean, std = np.array([.5,.4,.5,.5]), np.array([.3,.25,.25,.3])
    best, best_score = BASE.copy(), -np.inf
    for gen in range(budget//16):
        if method == 'random':
            pop = rng.uniform(BOUNDS[:,0], BOUNDS[:,1], size=(16,4))
        else:
            pop = np.clip(rng.normal(mean, std, size=(16,4)), BOUNDS[:,0], BOUNDS[:,1])
            pop[0] = best
        if ablate: pop[:,0] = 0
        values = np.array([np.mean([evaluate(p,w)['score'] for w in train]) for p in pop])
        i = np.argmax(values)
        if values[i] > best_score: best,best_score = pop[i].copy(),values[i]
        if method == 'cem':
            elite = pop[np.argsort(values)[-4:]]
            mean = .3*mean + .7*elite.mean(axis=0)
            std = np.maximum(.035,.3*std + .7*elite.std(axis=0))
    return best


def main():
    t = time.perf_counter()
    train = [world(n, 100+n, episodes=48) for n in (8,32)]
    arms = {'heuristic': [BASE], 'random': [], 'cem': [], 'cem_local_only': []}
    for seed in (1,2,3,4,5):
        for arm in ('random','cem','cem_local_only'):
            arms[arm].append(fit('random' if arm=='random' else 'cem',seed,train,ablate=arm=='cem_local_only'))
    records=[]
    for n in (32,128,1024):
        for shift in (False,True):
            w=world(n, 5000+n+int(shift)*10000,shift,episodes=256)
            for name,ps in arms.items():
                values=[evaluate(p,w) for p in ps]
                row={k:float(np.mean([v[k] for v in values])) for k in values[0]}
                row.update(n=n,shift=shift,arm=name,score_sd=float(np.std([v['score'] for v in values])))
                records.append(row)
    output={'records':records,'parameters':{a:[p.tolist() for p in ps] for a,ps in arms.items()},'seconds':time.perf_counter()-t}
    print(json.dumps(output,indent=2))

if __name__=='__main__': main()
