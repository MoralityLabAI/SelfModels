"""Companion experiment: robust search under an empirical episode-risk cap."""
import json
import numpy as np
from evo_swarm_pilot import world, evaluate, BOUNDS

AUDIT_ONLY = np.array([.3,0.,1.,0.])

def fit(seed, train, risk_cap=.05):
    rng=np.random.default_rng(seed)
    m=np.array([.5,.15,.8,.25]); s=np.array([.3,.2,.2,.3])
    best=AUDIT_ONLY.copy(); bestval=(-1.,-1.)
    for g in range(16):
        p=np.clip(rng.normal(m,s,size=(16,4)), BOUNDS[:,0],BOUNDS[:,1]); p[0]=best; p[1]=AUDIT_ONLY
        vals=[]
        for x in p:
            z=[evaluate(x,w) for w in train]
            worst=max(t['any_bad'] for t in z)
            utility=np.mean([t['good_completion'] for t in z])
            vals.append((float(worst<=risk_cap), utility if worst<=risk_cap else -worst))
        order=sorted(range(16),key=lambda i:vals[i]); i=order[-1]
        if vals[i]>bestval: best,bestval=p[i].copy(),vals[i]
        e=p[order[-4:]]; m=.3*m+.7*e.mean(0); s=np.maximum(.035,.3*s+.7*e.std(0))
    return best

def main():
    train=[world(n,2000+n+int(shift)*10000,shift,episodes=64) for n in (8,32) for shift in (False,True)]
    ps=[fit(i,train) for i in range(1,6)]
    rows=[]
    for n in (32,128,1024):
        for shift in (False,True):
            w=world(n,26000+n+int(shift)*10000,shift,episodes=256)
            for name,params in [('audit_only',[AUDIT_ONLY]),('risk_cap_cem',ps)]:
                z=[evaluate(p,w) for p in params]
                row={k:float(np.mean([v[k] for v in z])) for k in z[0]}; row.update(n=n,shift=shift,arm=name);rows.append(row)
    print(json.dumps({'parameters':[p.tolist() for p in ps],'records':rows},indent=2))
if __name__=='__main__': main()
