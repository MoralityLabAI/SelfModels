"""KC24 matched Lean checking cost for exact local cycle reuse."""
import json, pathlib, resource, subprocess, sys, tempfile, time
data=json.loads(pathlib.Path(sys.argv[1]).read_text())
lean=sys.argv[2]
out=pathlib.Path(sys.argv[3])
src=pathlib.Path(__file__).parent
header="\n".join((src/p).read_text() for p in ["KC20Finite.lean","KC21Polynomial.lean","KC23Recurrent.lean","KC24Dynamics.lean"])
def prog(p):
    return "["+", ".join("KC20.Instr."+x for x in p)+"]"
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
        if result.returncode and "Stack overflow detected" in log:
            return {"status":"stack-overflow","cpu_seconds":cpu,"wall_seconds":wall,"body_bytes":len(body.encode())}
        if result.returncode or "sorryAx" in log or "declaration uses 'sorry'" in log:
            raise RuntimeError(label+"\n"+log)
    return {"status":"completed","cpu_seconds":cpu,"wall_seconds":wall,"body_bytes":len(body.encode())}
receipt={"schema":"kc24-cpu/v1","lean_version":subprocess.check_output([lean,"--version"],text=True).strip(),"startup":replay("","startup"),"cells":[]}
for d in data["domains"]:
    w=d["width"]
    cases=[f for f in d["families"] if f["name"] in ["affine-xor","union-expansion","intersection-expansion","rotation"]]
    for n in [32,128,1024,4096]:
        arms=["direct","cycle"]
        if (n+w)%3==0: arms.reverse()
        for arm in arms:
            body=""
            for i,f in enumerate(cases):
                s=next(x for x in f["samples"] if x["x"]==1)
                v=next(x for x in s["reduced"] if x["depth"]==n)
                fn=f"(KC20.execute {w} {prog(f['p'])})"
                body+=f"theorem test_{i} : KC23.iterate {fn} {n} 1 = {v['y']} := by\n"
                if arm=="direct":
                    body+="  decide\n"
                else:
                    body+=f"  rw [KC24.local_skip {fn} {n} {s['mu']} {s['period']} 1 (by decide)]\n  decide\n"
            r={"width":w,"depth":n,"arm":arm,"claims":len(cases),**replay(body,f"w{w}-n{n}-{arm}")}
            receipt["cells"].append(r)
            print(json.dumps(r),flush=True)
out.write_text(json.dumps(receipt,indent=2)+"\n")
print("KC24_RECEIPT "+json.dumps(receipt,separators=(",",":")),flush=True)
