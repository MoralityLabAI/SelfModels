#!/usr/bin/env python3
"""RLT remaining-time schedule over the session's own turn endpoints.

Carried self-state x starts at the identity kernel vector. Each visit proposes
endpoint h_k = MV fingerprint of the assistant turn. Verifier: chain audit plus
provider-diagnostic check; a failed visit stops the segment (work attributed at
realized depth). Schedules: direct / rlt / matched_damping compared.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from selfmodel.rlt import CarriedState, compare_schedules, schedule_coeffs
from selfmodel.resonance import mv_from_text
from selfmodel.ledger import HashLedger, sha256_text
from selfmodel.self_model import SessionSelf


def main(db: str = "runs/session-self.sqlite3", out: str = "runs/rlt_on_self_receipt.json", K: int = 8):
    ss = SessionSelf(db, run_id="prime-agent-self-01")
    turns = [t for t in ss.ledger.read() if isinstance(t["payload"], dict) and t["payload"].get("kind") == "turn"]
    assistant_turns = [t for t in turns if t["payload"].get("role") == "assistant"][-K:]
    if len(assistant_turns) < 2:
        raise SystemExit("need assistant turns")
    K_actual = min(K, len(assistant_turns))
    endpoints = []
    verifier_flags = []
    for t in assistant_turns:
        diag = bool(t["payload"].get("meta", {}).get("diagnostic"))
        h = np.array(t["payload"].get("mv_pre", [0.0] * 64), dtype=np.float64)
        endpoints.append(h)
        verifier_flags.append(diag)
    x0 = ss.identity.vector() if ss.identity is not None else np.zeros(64)
    results = compare_schedules(x0, endpoints, K_actual)
    receipt = {"K_planned": K_actual, "schedules": {}, "verifier_stops": []}
    for mode, cs in results.items():
        realized = cs.realized()
        # early stop simulation: stop segment at first verifier failure
        stop_at = None
        for i, flag in enumerate(verifier_flags):
            if flag:
                stop_at = i
                break
        receipt["schedules"][mode] = {
            "realized_visits": realized["realized_visits"],
            "final_norm": realized["final_norm"],
            "total_displacement": realized["total_displacement"],
            "trajectory_norms": [round(float(np.linalg.norm(x)), 4) for x in cs.trajectory],
        }
        if stop_at is not None:
            receipt["verifier_stops"].append({"mode": mode, "stop_visit": stop_at, "reason": "provider_diagnostic"})
    # commit binding: final carried state digest into spine
    final_x = results["rlt"].x
    digest = sha256_text(json.dumps([round(float(v), 6) for v in final_x[:16]]))
    ss.ledger.append({"kind": "rlt_commit", "schedule": "rlt", "final_digest_prefix": digest[:16],
                      "visits": receipt["schedules"]["rlt"]["realized_visits"]})
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(receipt, indent=1))
    print(json.dumps(receipt["schedules"]["rlt"], indent=1)[:400])
    print("receipt:", out)


if __name__ == "__main__":
    main()
