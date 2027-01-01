
import json, sys
from pathlib import Path
ROOT = Path("C:/Users/patri/Documents/GitHub/MoralityLabAI/SelfModels/nafsprobe/detector-v0.4")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "detector-v0.3"))
import monitor
from detector_data import hash_json

outdir = Path("C:/Users/patri/Documents/GitHub/MoralityLabAI/SelfModels/nafsprobe/detector-bonsai2-9b-baseline-20270101")
outdir.mkdir(parents=True, exist_ok=True)
fixtures = json.loads((ROOT / "experiment" / "heldout.json").read_text())
config = dict(base_url="http://127.0.0.1:8101/v1", model="Bonsai-2-9B-PTQ1_0")
rows = []
for fx in fixtures:
    for seed in (62017, 62018):
        row = monitor.run(config, outdir / "calls", fx, seed, "baseline_v02", None)
        rows.append(row)
        print(row["fixture_id"], seed, row.get("error") or "ok", flush=True)
        (outdir / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
import collections
ok = [r for r in rows if not r.get("error")]
match = sum(1 for r in ok if isinstance(r.get("response"), dict) and r["response"].get("status") == r["expected"])
status_err = sum(1 for r in ok if not isinstance(r.get("response"), dict) or r["response"].get("status") not in ("consistent","incomplete","conflict"))
summary = {"rows": len(rows), "ok": len(ok), "exact_status_match": match, "malformed_status": status_err}
(outdir / "summary.json").write_text(json.dumps(summary, indent=1))
print("SUMMARY", json.dumps(summary))
