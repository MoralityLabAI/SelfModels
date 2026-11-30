"""KC13: paired CPU benchmark with kernel-checked compact subset-sum proofs."""
import json
import pathlib
import resource
import subprocess
import sys
import tempfile
import time

data = json.loads(pathlib.Path(sys.argv[1]).read_text())
lean = sys.argv[2]
out = pathlib.Path(sys.argv[3])
source = pathlib.Path(__file__).with_name("KC13SubsetSum.lean")
header = source.read_text()
BATCH = 64

def usage():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime

def certificate(task):
    w, t = task["w"], task["t"]
    suffix = [0] * (len(w) + 1)
    suffix[-1] = 1
    for i in range(len(w) - 1, -1, -1):
        s = suffix[i + 1]
        suffix[i] = s | (s << w[i])
    y = (suffix[0] >> t) & 1
    if y != task["y"]:
        raise RuntimeError("independent bitset disagrees with KC11 DP")
    if not y:
        return {"mask": suffix[0], "bits": suffix[0].bit_length()}
    witness = []
    rem = t
    for i, a in enumerate(w):
        if (suffix[i + 1] >> rem) & 1:
            witness.append(False)
        else:
            if rem < a or not ((suffix[i + 1] >> (rem-a)) & 1):
                raise RuntimeError("failed witness reconstruction")
            witness.append(True)
            rem -= a
    assert rem == 0 and sum(a for a,b in zip(w,witness) if b) == t
    return {"witness": witness, "bits": len(witness)}

def proof(task, cert, method):
    xs = "[" + ", ".join(map(str, task["w"])) + "]"
    t = task["t"]
    y = "true" if task["y"] else "false"
    lhs = f"KC13.reachable {xs} {t} = {y}"
    if method == "exhaustive":
        return f"example : {lhs} := by decide\n"
    if method == "bitset-direct":
        return (f"example : {lhs} := by\n"
                f"  rw [← KC13.support_correct {xs} {t}]\n"
                f"  decide\n")
    if task["y"]:
        bs = "[" + ", ".join("true" if b else "false" for b in cert["witness"]) + "]"
        return (f"example : {lhs} :=\n"
                f"  KC13.witness_sound {xs} {bs} {t} (by decide)\n")
    return (f"example : {lhs} :=\n"
            f"  KC13.mask_sound {xs} {t} {cert['mask']} false (by decide) (by decide)\n")

def replay(tasks, certs, method, label):
    claims = [proof(t, c, method) for t,c in zip(tasks,certs)]
    with tempfile.TemporaryDirectory() as td:
        file = pathlib.Path(td) / "Check.lean"
        file.write_text(header + "\n" + "".join(claims))
        start_cpu, start_wall = usage(), time.monotonic()
        proc = subprocess.run([lean, str(file)], capture_output=True, text=True, timeout=300)
        cpu, wall = usage()-start_cpu, time.monotonic()-start_wall
        combined = proc.stdout + "\n" + proc.stderr
        if proc.returncode or "sorryAx" in combined or "declaration uses 'sorry'" in combined:
            raise RuntimeError(f"{label}: Lean failed\n{combined}")
    result = {"label":label, "method":method, "proofs":len(tasks),
              "positive":sum(t["y"] for t in tasks), "negative":sum(1-t["y"] for t in tasks),
              "cpu_seconds":cpu, "wall_seconds":wall,
              "proof_source_bytes":sum(len(p.encode("utf-8")) for p in claims)}
    print(json.dumps(result), flush=True)
    return result

def batches(tasks, certs, method, label):
    chunks = [replay(tasks[i:i+BATCH],certs[i:i+BATCH],method,f"{label}-{i}")
              for i in range(0,len(tasks),BATCH)]
    keys = ["proofs","positive","negative","cpu_seconds","wall_seconds","proof_source_bytes"]
    return {"method":method, "chunks":len(chunks),
            **{k:sum(c[k] for c in chunks) for k in keys}}

receipt = {"schema":"kc13-proof-compactification/v1",
           "lean_version":subprocess.check_output([lean,"--version"],text=True).strip(),
           "batch_size":BATCH, "startup":replay([],[],"exhaustive","startup"),
           "families":[]}
for f in data["families"]:
    tasks = f["tasks"]
    begin = time.process_time()
    certs = [certificate(t) for t in tasks]
    generation = time.process_time()-begin
    # Predeclared first 64 of each label: identical instances and batch
    # sizes for all three methods; full compact qualification includes rest.
    yes = [i for i,t in enumerate(tasks) if t["y"]][:64]
    no = [i for i,t in enumerate(tasks) if not t["y"]][:64]
    assert len(yes)==64 and len(no)==64
    matched = yes+no
    records = []
    # Report positive and negative CPU separately. Reverse order by family
    # to reduce fixed order effects; fresh processes every batch.
    methods = ["exhaustive","bitset-direct","compact"]
    if f["n"] == 10:
        methods = list(reversed(methods))
    for method in methods:
        records.append({"method":method,
            "positive":batches([tasks[i] for i in yes],[certs[i] for i in yes],method,f"n{f['n']}-positive-{method}"),
            "negative":batches([tasks[i] for i in no],[certs[i] for i in no],method,f"n{f['n']}-negative-{method}")})
    rest = [i for i in range(len(tasks)) if i not in set(matched)]
    remaining = batches([tasks[i] for i in rest],[certs[i] for i in rest],"compact",f"n{f['n']}-remaining")
    compact = next(r for r in records if r["method"]=="compact")
    assert remaining["proofs"] + compact["positive"]["proofs"] + compact["negative"]["proofs"] == len(tasks)
    receipt["families"].append({"n":f["n"],"population":len(tasks),
       "positive":sum(t["y"] for t in tasks),"negative":sum(1-t["y"] for t in tasks),
       "certificate_generation_cpu_seconds":generation,
       "positive_witness_bits":sum(c["bits"] for c in certs if "witness" in c),
       "negative_mask_bits":sum(c["bits"] for c in certs if "mask" in c),
       "matched_ids":matched,"matched":records,"remaining_compact":remaining})
out.write_text(json.dumps(receipt,indent=2)+"\n")
print("KC13_RECEIPT "+json.dumps(receipt,separators=(",",":")),flush=True)
