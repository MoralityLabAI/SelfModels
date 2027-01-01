#!/usr/bin/env python3
"""Bundle session self-model logs into an accumulating dataset; commit+push every 10 ticks."""
import json, subprocess, sys
from pathlib import Path

REPO = Path("C:/Users/patri/Documents/GitHub/MoralityLabAI/SelfModels")
BASE = REPO / "research/prime_agent_self_model"
sys.path.insert(0, str(BASE / "src"))
from selfmodel.self_model import SessionSelf

DB = BASE / "runs/session-self.sqlite3"
OUT = BASE / "runs/dataset/selfmodel_dataset.jsonl"
OUT.parent.mkdir(parents=True, exist_ok=True)

ss = SessionSelf(str(DB), run_id="prime-agent-self-01")
rep = ss.spine_report()
turns = [t for t in ss.ledger.read() if isinstance(t.get("payload"), dict) and t["payload"].get("kind") == "turn"]
kinds = {}
for t in ss.ledger.read():
    p = t.get("payload")
    if isinstance(p, dict):
        kinds[p.get("kind")] = kinds.get(p.get("kind"), 0) + 1
row = {
    "record": "selfmodel_dataset_v1",
    "commits": rep["commits"], "chain_ok": rep["chain_ok"], "head": rep["head"][:16],
    "turns": len(turns), "commit_kinds": kinds,
    "automaton": {c: s.state.value for c, s in ss.automaton.commitments.items()},
    "welfare": ss.welfare_replay().as_dict(),
}
with open(OUT, "a", encoding="utf-8") as f:
    f.write(json.dumps(row) + "\n")
print("dataset rows:", sum(1 for _ in open(OUT, encoding="utf-8")))
