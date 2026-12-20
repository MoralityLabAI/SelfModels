"""KC22 CPU benchmark; same source pairs and Lean header for each arm."""
import json
import pathlib
import resource
import subprocess
import sys
import tempfile
import time

data=json.loads(pathlib.Path(sys.argv[1]).read_text())
lean=sys.argv[2]
out=pathlib.Path(sys.argv[3])
src=pathlib.Path(__file__).parent
header="\n".join((src/p).read_text() for p in ["KC20Finite.lean","KC21Polynomial.lean","KC22Structural.lean"])
def ls(xs):
    return "["+", ".join(map(str,xs))+"]"
def prog(xs):
    return ls(["KC20.Instr."+x for x in xs])
def spec(s):
    witness="["+", ".join("("+str(m)+", "+ls(rs)+")" for m,rs in s["witnesses"])+"]"
    return "({ dict := "+ls(s["dict"])+", witnesses := "+witness+", leftDeps := "+str(s["leftDeps"])+", leftDegree := "+str(s["leftDegree"])+", rightDeps := "+str(s["rightDeps"])+", rightDegree := "+str(s["rightDegree"])+" } : KC22.Spec)"
def gen(w,c,arm):
    p,q=prog(c["l"]),prog(c["r"])
    if arm=="exhaustive":
        return f"example : KC20.checkFinite {w} (KC20.execute {w} {p}) (KC20.execute {w} {q}) = true := by decide\n"
    if arm=="normalize":
        return f"example : KC21.programCheck {w} {p} {q} = true := by decide\n"
    # Split per-output proof checking, avoiding huge conjunctions.
    parts=[]
    for j,s in enumerate(c["specs"]):
        a=f"KC21.normalize (KC21.programExpr {w} {p} {j})"
        b=f"KC21.normalize (KC21.programExpr {w} {q} {j})"
        parts.append(f"example : KC22.bitCheck {w} ({a}) ({b}) {spec(s)} {ls(c['probes'])} = true := by decide\n")
    return "".join(parts)
def usage():
    r=resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime+r.ru_stime
def replay(body,label):
    with tempfile.TemporaryDirectory() as td:
        f=pathlib.Path(td)/"Check.lean"
        f.write_text(header+"\n"+body)
        a,b=usage(),time.monotonic()
        p=subprocess.run([lean,str(f)],capture_output=True,text=True,timeout=300)
        cpu,wall=usage()-a,time.monotonic()-b
        log=p.stdout+"\n"+p.stderr
        if p.returncode or "sorryAx" in log or "declaration uses 'sorry'" in log:
            raise RuntimeError(label+"\n"+log)
    return {"cpu_seconds":cpu,"wall_seconds":wall,"body_bytes":len(body.encode())}
receipt={"schema":"kc22-cpu/v1","lean_version":subprocess.check_output([lean,"--version"],text=True).strip(),
         "startup":replay("","startup"),"cells":[]}
for d in data["domains"]:
    w=d["width"]
    cases=[c for c in d["cases"] if c["equal"] and c["name"] in ["rotation-square","union-shift-commute","three-composition"]]
    arms=["exhaustive","normalize","rank-probe"] if w<=12 else ["normalize","rank-probe"]
    if w%4==0: arms=list(reversed(arms))
    for arm in arms:
        body="".join(gen(w,c,arm) for c in cases)
        r={"width":w,"arm":arm,"pairs":[c["name"] for c in cases],"source_pairs":len(cases),
           "individual_obligations":w*len(cases) if arm=="rank-probe" else len(cases),
           "logical_probes":sum(c.get("color_probe_count",c["rank_probes"]) for c in cases) if arm=="rank-probe" else len(cases)*(2**w) if arm=="exhaustive" else 0,
           **replay(body,f"w{w}-{arm}")}
        receipt["cells"].append(r)
        print(json.dumps(r),flush=True)
# All positive cases and negative witnesses also replay outside timing cells.
for d in data["domains"]:
    w=d["width"]
    for c in d["cases"]:
        if c["equal"]:
            replay(gen(w,c,"rank-probe"),f"qualify-{w}-{c['name']}")
        else:
            p,q=prog(c["l"]),prog(c["r"])
            x=c.get("colored_counterexample",c["counterexample"])
            replay(f"example : KC20.execute {w} {p} {x} ≠ KC20.execute {w} {q} {x} := by decide\n",f"negative-{w}-{c['name']}")
out.write_text(json.dumps(receipt,indent=2)+"\n")
print("KC22_RECEIPT "+json.dumps(receipt,separators=(",",":")),flush=True)
