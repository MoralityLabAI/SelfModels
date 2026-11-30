"""KC23 matched Lean CPU benchmark of recurrent certificate transport."""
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
header="\n".join((src/p).read_text() for p in ["KC20Finite.lean","KC21Polynomial.lean","KC23Recurrent.lean"])

def prog(xs):
    return "["+", ".join("KC20.Instr."+x for x in xs)+"]"

def claim(w,f,d,arm,i):
    p,q=prog(f["l"]),prog(f["r"])
    lhs=f"KC23.repeated {p} {d}"
    rhs=f"KC23.repeated {q} {d}"
    if arm=="exhaustive":
        proof=(f"KC20.finite_check_sound {w} (KC20.execute {w} ({lhs})) "
               f"(KC20.execute {w} ({rhs})) (by decide) x hx")
    elif arm=="flat-normalize":
        proof=f"KC21.program_check_sound {w} ({lhs}) ({rhs}) (by decide) x hx"
    else:
        proof=f"KC23.repeat_checked {w} {p} {q} (by decide) {d} x hx"
    return (f"theorem test_{i} (x : Nat) (hx : x < 2^{w}) :\n"
            f"    KC20.execute {w} ({lhs}) x = KC20.execute {w} ({rhs}) x :=\n  {proof}\n")

def usage():
    r=resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime+r.ru_stime

def replay(body,label):
    with tempfile.TemporaryDirectory() as td:
        p=pathlib.Path(td)/"Check.lean"
        p.write_text(header+"\n"+body)
        a,b=usage(),time.monotonic()
        try:
            result=subprocess.run([lean,str(p)],capture_output=True,text=True,timeout=180)
        except subprocess.TimeoutExpired:
            return {"status":"timeout","timeout_seconds":180,"cpu_seconds":usage()-a,"wall_seconds":time.monotonic()-b,"body_bytes":len(body.encode())}
        cpu,wall=usage()-a,time.monotonic()-b
        log=result.stdout+"\n"+result.stderr
        if result.returncode or "sorryAx" in log or "declaration uses 'sorry'" in log:
            raise RuntimeError(label+"\n"+log)
    return {"status":"completed","cpu_seconds":cpu,"wall_seconds":wall,"body_bytes":len(body.encode())}

receipt={"schema":"kc23-cpu/v1","lean_version":subprocess.check_output([lean,"--version"],text=True).strip(),
         "startup":replay("","startup"),"cells":[]}
# Predeclared matched cases; keep exhaustive and flattened proof workload bounded.
# Every timed claim has the same universally quantified conclusion.
for domain in data["domains"]:
    w=domain["width"]
    cases=[f for f in domain["families"] if f["name"] in ["union-commutation","affine-xor","mixed-nonlinear"]]
    for d in [1,2,4,16,32]:
        arms=["compositional"]
        if d<=2: arms.append("flat-normalize")
        if w==8 and d in [1,4,16]: arms.append("exhaustive")
        if d==4 and w==8: arms.append("flat-normalize")
        if (w+d)%2==0: arms.reverse()
        for arm in arms:
            body="".join(claim(w,f,d,arm,i) for i,f in enumerate(cases))
            r={"width":w,"depth":d,"arm":arm,"pairs":[f["name"] for f in cases],
               "source_pairs":len(cases),**replay(body,f"w{w}-d{d}-{arm}")}
            receipt["cells"].append(r)
            print(json.dumps(r),flush=True)
out.write_text(json.dumps(receipt,indent=2)+"\n")
print("KC23_RECEIPT "+json.dumps(receipt,separators=(",",":")),flush=True)
