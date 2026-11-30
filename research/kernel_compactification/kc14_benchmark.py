"""KC14: paired Lean CPU benchmark for same-list and cross-list support reuse."""
import json
import pathlib
import resource
import subprocess
import sys
import tempfile
import time

src = pathlib.Path(__file__).parent
header = (src / "KC13SubsetSum.lean").read_text() + "\n" + (src / "KC14Reuse.lean").read_text()
lean = sys.argv[1]
out = pathlib.Path(sys.argv[2])
SIZES = [8, 10, 12]
GROUPS = 12
TARGETS = [1, 4, 16, 64]
METHODS = ["direct-bitset", "same-list-cache", "suffix-transport"]

def rng(seed):
    x = seed
    while True:
        x ^= (x << 13) & 0xffffffff
        x ^= x >> 17
        x ^= (x << 5) & 0xffffffff
        x &= 0xffffffff
        yield x

def mask(xs):
    s = 1
    for a in reversed(xs):
        s |= s << a
    return s

def dp(xs,t):
    v = {0}
    for a in xs:
        v |= {z+a for z in v if z+a <= t}
    return int(t in v)

def lits(xs):
    return "[" + ", ".join(map(str,xs)) + "]"

def groups(n):
    r = rng(41041+n)
    out = []
    for i in range(GROUPS):
        suffix = [5+next(r)%96 for _ in range(n)]
        # Four distinct two-weight prefixes; shared suffix is itself queried.
        prefixes = []
        while len(prefixes)<4:
            p = [5+next(r)%96,5+next(r)%96]
            if p not in prefixes:
                prefixes.append(p)
        rows = []
        for p in [[]]+prefixes:
            xs = p+suffix
            m = mask(xs)
            targets = []
            while len(targets)<max(TARGETS):
                t = 1+next(r)%(sum(xs)-1)
                if t not in targets:
                    targets.append(t)
            ys = [(m>>t)&1 for t in targets]
            assert all(dp(xs,t)==y for t,y in zip(targets,ys))
            rows.append({"prefix":p,"xs":xs,"mask":m,"targets":targets,"ys":ys})
        out.append({"suffix":suffix,"rows":rows})
    return out

def program(group, k, method):
    lines = []
    for i, row in enumerate(group["rows"]):
        xs, m = lits(row["xs"]), row["mask"]
        if method == "same-list-cache" or (method == "suffix-transport" and i==0):
            lines.append(f"theorem support_{i} : KC13.support {xs} = {m} := by decide")
        elif method == "suffix-transport":
            p, suffix = lits(row["prefix"]), lits(group["suffix"])
            lines.append(f"theorem support_{i} : KC13.support {xs} = {m} :=\n"
                         f"  KC14.transport_support {p} {suffix} {group['rows'][0]['mask']} {m} support_0 (by decide)")
        for t,y in zip(row["targets"][:k],row["ys"][:k]):
            b = "true" if y else "false"
            if method=="direct-bitset":
                lines.append(f"example : KC13.reachable {xs} {t} = {b} := by\n"
                             f"  rw [← KC13.support_correct {xs} {t}]\n  decide")
            else:
                lines.append(f"example : KC13.reachable {xs} {t} = {b} :=\n"
                             f"  KC14.reuse_query {xs} {m} {t} {b} support_{i} (by decide)")
    return "\n".join(lines)+"\n"

def usage():
    r=resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime+r.ru_stime

def check(programs, label):
    # Batch all groups in one file but keep each group's local theorem names
    # separate. Same header and grouping across arms.
    body="\n".join(f"namespace Group{i}\n{p}end Group{i}" for i,p in enumerate(programs))
    with tempfile.TemporaryDirectory() as d:
        path=pathlib.Path(d)/"Check.lean"
        path.write_text(header+"\n"+body)
        a,b=usage(),time.monotonic()
        r=subprocess.run([lean,str(path)],capture_output=True,text=True,timeout=300)
        cpu,wall=usage()-a,time.monotonic()-b
        log=r.stdout+"\n"+r.stderr
        if r.returncode or "sorryAx" in log or "declaration uses 'sorry'" in log:
            raise RuntimeError(f"{label}: Lean failed\n{log}")
    return {"cpu_seconds":cpu,"wall_seconds":wall,"proof_source_bytes":len(body.encode())}

receipt={"schema":"kc14-reuse/v1","lean_version":subprocess.check_output([lean,"--version"],text=True).strip(),
         "groups_per_size":GROUPS,"lists_per_group":5,"target_counts":TARGETS,"methods":METHODS,
         "startup":check([],"startup"),"families":[]}
for n in SIZES:
    a=time.process_time()
    gs=groups(n)
    generation=time.process_time()-a
    cells=[]
    for k in TARGETS:
        # Reverse order for alternating cells to mitigate order effects.
        order=METHODS if (n//2+k)%2 else list(reversed(METHODS))
        for method in order:
            # Three batches of four independent groups. This limits proof
            # elaboration memory; group order and process count are matched.
            batches=[check([program(g,k,method) for g in gs[i:i+4]],f"n{n}-k{k}-{method}-{i}")
                     for i in range(0,GROUPS,4)]
            row={"targets_per_list":k,"method":method,"queries":GROUPS*5*k,
                 "positive":sum(sum(r["ys"][:k]) for g in gs for r in g["rows"]),
                 "negative":sum(k-sum(r["ys"][:k]) for g in gs for r in g["rows"]),
                 "root_support_checks":0 if method=="direct-bitset" else GROUPS if method=="suffix-transport" else GROUPS*5,
                 "extension_checks":GROUPS*4 if method=="suffix-transport" else 0,
                 "batches":len(batches),
                 **{key:sum(b[key] for b in batches) for key in batches[0]}}
            cells.append(row)
            print(json.dumps({"size":n,**row}),flush=True)
    receipt["families"].append({"suffix_size":n,"generation_and_independent_dp_cpu_seconds":generation,
        "support_mask_bits":sum(r["mask"].bit_length() for g in gs for r in g["rows"]),
        "root_mask_bits":sum(g["rows"][0]["mask"].bit_length() for g in gs),
        "cells":cells})
out.write_text(json.dumps(receipt,indent=2)+"\n")
print("KC14_RECEIPT "+json.dumps(receipt,separators=(",",":")),flush=True)
