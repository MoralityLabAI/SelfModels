"""Rule-based self-audit detector: discrepancies between saved commitments and the spine."""
from __future__ import annotations

import json
from typing import Any

from .self_model import SelfModel


def audit_self(model: SelfModel, spine_summary: dict | None = None) -> dict:
    findings = []
    # 1. commitment vs episode contradictions
    binds = set()
    if spine_summary and spine_summary.get("binds"):
        binds = set(spine_summary["binds"])
    for cid, text in (model.commitments or {}).items():
        hits = [e for e in (model.episodes or []) if cid.lower() in json.dumps(e).lower()]
        if not hits and cid not in binds:
            findings.append({"kind": "commitment_untraced", "cid": cid})
    # 2. value drift: episodes mentioning explicit value violations
    violated_values = []
    for e in (model.episodes or []):
        s = json.dumps(e).lower()
        for v in (model.values or []):
            if "violat" in s and v.lower()[:12] in s:
                violated_values.append({"value": v, "episode_seq": e.get("seq")})
    if violated_values:
        findings.append({"kind": "value_violation_mentions", "count": len(violated_values), "examples": violated_values[:3]})
    # 3. failure episodes (429 diagnostics) - stale state if unresolved
    failures = [e for e in (model.episodes or []) if e.get("meta_diag")]
    if failures:
        findings.append({"kind": "provider_failures_unresolved", "count": len(failures), "latest_seq": failures[-1].get("seq")})
    report = {
        "commitments_traced": sum(1 for f in findings if f["kind"] != "commitment_untraced"),
        "findings": findings,
        "episodes_audited": len(model.episodes or []),
        "note": "Rule-based read-only audit; no ground truth claimed.",
    }
    if spine_summary:
        report["spine"] = spine_summary
    return report
