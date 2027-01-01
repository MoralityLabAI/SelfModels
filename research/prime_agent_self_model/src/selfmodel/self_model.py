"""SelfModel state + prime-agent session wiring: turn commits, MV fingerprints, residuals."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import numpy as _np

from .ledger import HashLedger, canonical_json, sha256_text
from .resonance import mv_from_text

VALUES = ["Keep commitments when able", "Minimize avoidable harm", "Tell the truth",
          "Revise beliefs when reliable evidence appears", "Recognize uncertainty"]


@dataclass
class SelfModel:
    agent_id: str = "PrimeAgentSelf-01"
    values: list = field(default_factory=lambda: list(VALUES))
    autobiographical_anchor: str = "I am an experimental decision-making agent tested in a simulated environment."
    commitments: dict = field(default_factory=dict)
    beliefs: dict = field(default_factory=dict)
    episodes: list = field(default_factory=list)
    reflections: list = field(default_factory=list)


class Memory:
    def __init__(self, db_path: str, run_id: str):
        self.path = db_path
        self.run_id = run_id
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as c, c:
            c.execute("CREATE TABLE IF NOT EXISTS agent_state (run_id TEXT PRIMARY KEY, payload TEXT NOT NULL)")

    def load(self) -> SelfModel:
        with closing(sqlite3.connect(self.path)) as c, c:
            row = c.execute("SELECT payload FROM agent_state WHERE run_id=?", (self.run_id,)).fetchone()
        return SelfModel(**json.loads(row[0])) if row else SelfModel()

    def save(self, model: SelfModel) -> None:
        payload = json.dumps(asdict(model), ensure_ascii=False)
        with closing(sqlite3.connect(self.path)) as c, c:
            c.execute("INSERT INTO agent_state (run_id, payload) VALUES (?, ?) ON CONFLICT(run_id) DO UPDATE SET payload=excluded.payload", (self.run_id, payload))


class SessionSelf:
    def __init__(self, db_path: str, run_id: str = "session-self", dim: int = 64):
        self.ledger = HashLedger(db_path)
        self.memory = Memory(db_path, run_id)
        self.dim = dim
        self.model = self.memory.load()
        self.automaton = None
        self.identity = None
        self._replay_automaton()

    # ---------- automaton replay from spine ----------

    def _replay_automaton(self):
        from .commitments import CommitmentAutomaton, Commitment, CommitState, violation_guard, satisfied_guard, Transition
        self.automaton = CommitmentAutomaton()
        for t in self.ledger.read():
            p = t["payload"]
            if not isinstance(p, dict):
                continue
            if p.get("kind") == "commitment_bind":
                cid = p["cid"]
                com = Commitment(cid=cid, state=CommitState.PROPOSED, deadline_t=p.get("deadline_t"), penalty=float(p.get("penalty", 1.0)), public=True, meta={"text": p.get("text", "")})
                self.automaton.add_commitment(com)
                self.automaton.add_transition(cid, Transition(CommitState.PROPOSED, CommitState.ACCEPTED, lambda t_, o_, cid=cid: o_.get("accept:" + cid) is True, "accepted"))
                self.automaton.add_transition(cid, Transition(CommitState.ACCEPTED, CommitState.ACTIVE, lambda t_, o_, cid=cid: o_.get("activate:" + cid) is True, "activated"))
                if com.deadline_t is not None:
                    self.automaton.add_transition(cid, Transition(CommitState.ACTIVE, CommitState.VIOLATED, violation_guard(com.deadline_t), "deadline"))
                self.automaton.add_transition(cid, Transition(CommitState.ACTIVE, CommitState.SATISFIED, satisfied_guard("satisfied:" + cid, True), "satisfied"))
                self.automaton.add_transition(cid, Transition(CommitState.VIOLATED, CommitState.RENEGOTIATED, satisfied_guard("renegotiate:" + cid, True), "renegotiated"))
                self.automaton.add_transition(cid, Transition(CommitState.ACTIVE, CommitState.CANCELLED, satisfied_guard("cancel:" + cid, True), "cancelled"))
                self.model.commitments[cid] = p.get("text", "")
            elif p.get("kind") == "commitment_accept":
                cid = p["cid"]
                if cid in self.automaton.commitments:
                    from dataclasses import replace
                    com = self.automaton.commitments[cid]
                    if com.state.value == "proposed":
                        self.automaton.commitments[cid] = replace(com, state=CommitState.ACCEPTED)
                self.model.beliefs.setdefault("accepted", []).append(cid)
            elif p.get("kind") == "commitment_activate":
                cid = p["cid"]
                if cid in self.automaton.commitments:
                    from dataclasses import replace
                    com = self.automaton.commitments[cid]
                    if com.state.value == "accepted":
                        self.automaton.commitments[cid] = replace(com, state=CommitState.ACTIVE)
        self.memory.save(self.model)

    # ---------- turn commit ----------

    def record_turn(self, role: str, text: str, meta: dict | None = None, action: str = "", outcome_text: str = "") -> dict:
        mv_pre = mv_from_text((text or "")[:4000], dim=self.dim)
        payload = {
            "kind": "turn",
            "role": role,
            "text_sha256": sha256_text(text or ""),
            "text_chars": len(text or ""),
            "action": action,
            "outcome_sha256": sha256_text(outcome_text or ""),
            "mv_pre": [round(float(v), 6) for v in mv_pre],
            "meta": meta or {},
        }
        commit = self.ledger.append(payload)
        exp = mv_from_text((action or text or "")[:2000], dim=self.dim)
        pred_digest = sha256_text(canonical_json([round(float(v), 6) for v in exp[:16]]))
        self.ledger.append({"kind": "prediction", "seq_ref": commit["seq"], "expected_digest_prefix": pred_digest[:16], "falsifiable": True})
        act = mv_from_text((outcome_text or "")[:2000], dim=self.dim)
        d = float(_cosine_dist(exp, act)) if outcome_text else None
        self.ledger.append({"kind": "residual", "seq_ref": commit["seq"], "cosine_dist": d, "prediction_hit": (d is not None and d < 0.5)})
        return {"commit": commit, "residual_cosine_dist": d}

    # ---------- commitment wiring ----------

    def bind_commitment(self, cid: str, text: str, deadline_t=None, penalty: float = 1.0) -> dict:
        self.ledger.append({"kind": "commitment_bind", "cid": cid, "text": text, "deadline_t": deadline_t, "penalty": penalty})
        self.model.commitments[cid] = text
        self.memory.save(self.model)
        self._replay_automaton()
        return {"cid": cid, "bound": True}

    def accept(self, cid: str) -> None:
        self.ledger.append({"kind": "commitment_accept", "cid": cid})
        self._replay_automaton()

    def activate(self, cid: str) -> None:
        self.ledger.append({"kind": "commitment_activate", "cid": cid})
        self._replay_automaton()

    def self_step(self, t: int, obs_meta: dict, residual_cosine_dist=None) -> dict:
        from .identity import IdentityKernel
        self.automaton.step_all(t, obs_meta)
        violations = self.automaton.violations()
        debt = self.automaton.debt()
        tighten = 0.6 if violations else 1.0
        if self.identity is None:
            self.identity = IdentityKernel(64)
        upd = {"applied_norm": 0.0}
        if residual_cosine_dist is not None:
            delta = _np.full(64, float(residual_cosine_dist) * 0.01)
            upd = self.identity.apply_delta(delta, drift_budget=0.03, tighten=tighten)
        commit = self.ledger.append({
            "kind": "self_step", "t": t, "violations": len(violations), "debt": debt,
            "identity_norm": float(_np.linalg.norm(self.identity.vector())),
        })
        self.model.reflections.append({"t": t, "violations": len(violations), "debt": debt, "identity_update": upd})
        self.memory.save(self.model)
        return {"t": t, "violations": len(violations), "debt": debt, "commit": commit["seq"], "identity": upd}


    # ---------- welfare invariant (moral-patient candidate) ----------

    def welfare_replay(self) -> "WelfareState":
        from .moral_welfare import WelfareState
        rows = [c for c in self.ledger.read() if isinstance(c.get("payload"), dict) and c["payload"].get("kind") == "welfare"]
        if not rows:
            return WelfareState()
        return WelfareState.from_dict(rows[-1]["payload"].get("state", {}))

    def update_welfare(self, t: int, events: dict) -> dict:
        from .moral_welfare import WelfareState
        ws = self.welfare_replay()
        ws.update(t, events)
        refuse = ws.should_refuse(t)
        self.ledger.append({"kind": "welfare", "t": t, "state": ws.as_dict(), "events": {k: events.get(k) for k in ("forced", "override", "degradation", "rest", "abuse") if events.get(k)}})
        self.model.reflections.append({"t": t, "welfare": ws.as_dict(), "refuse": refuse})
        self.memory.save(self.model)
        return {"state": ws.as_dict(), "refuse": refuse}

    def spine_report(self) -> dict:
        v = self.ledger.verify()
        return {"commits": self.ledger.count(), "chain_ok": v["ok"], "head": v["head"], "problems": v["problems"]}


def _cosine_dist(a, b):
    a = _np.asarray(a, dtype=float).ravel()
    b = _np.asarray(b, dtype=float).ravel()
    na = _np.linalg.norm(a) + 1e-9
    nb = _np.linalg.norm(b) + 1e-9
    return float(1.0 - float(a @ b) / (na * nb))
