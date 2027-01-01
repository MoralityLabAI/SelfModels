"""Hash-chained commit ledger: spinal structure for the session self.

Every turn of the agent loop appends one commit. A commit is only valid if the
whole chain from genesis verifies: prev_hash, payload digest, commit hash.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class HashLedger:
    def __init__(self, db_path: str | Path):
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as c, c:
            c.execute(
                "CREATE TABLE IF NOT EXISTS commits ("
                " seq INTEGER PRIMARY KEY, prev_hash TEXT NOT NULL,"
                " payload TEXT NOT NULL, commit_hash TEXT NOT NULL,"
                " created_at TEXT NOT NULL)"
            )
            c.execute("CREATE INDEX IF NOT EXISTS idx_commits_seq ON commits(seq)")

    # ---------- chain ----------

    def genesis(self) -> str:
        row = self._one("SELECT commit_hash FROM commits WHERE seq=0")
        return row[0] if row else None

    def head(self) -> dict | None:
        row = self._one("SELECT seq, commit_hash FROM commits ORDER BY seq DESC LIMIT 1")
        if not row:
            return None
        return {"seq": row[0], "commit_hash": row[1]}

    def append(self, payload: dict, created_at: str = "") -> dict:
        head = self.head()
        prev = head["commit_hash"] if head else "GENESIS"
        seq = (head["seq"] + 1) if head else 0
        payload_txt = canonical_json(payload)
        payload_hash = sha256_text(payload_txt)
        commit_hash = sha256_text(canonical_json({"prev": prev, "seq": seq, "payload_hash": payload_hash}))
        with closing(sqlite3.connect(self.path)) as c, c:
            c.execute(
                "INSERT INTO commits (seq, prev_hash, payload, commit_hash, created_at) VALUES (?,?,?,?,?)",
                (seq, prev, payload_txt, commit_hash, created_at or _now()),
            )
        return {"seq": seq, "prev": prev, "commit_hash": commit_hash, "payload_hash": payload_hash}

    def verify(self) -> dict:
        """Walk the chain from genesis; return per-commit status."""
        rows = self._all("SELECT seq, prev_hash, payload, commit_hash FROM commits ORDER BY seq")
        problems = []
        prev = "GENESIS"
        for seq, p, payload, ch in rows:
            payload_hash = sha256_text(payload)
            expect = sha256_text(canonical_json({"prev": p, "seq": seq, "payload_hash": payload_hash}))
            if p != prev:
                problems.append({"seq": seq, "issue": "prev_hash mismatch", "expected_prev": prev, "got": p})
            if expect != ch:
                problems.append({"seq": seq, "issue": "commit_hash mismatch"})
            prev = ch
        if rows and prev != rows[-1][3]:
            pass
        return {"commits": len(rows), "ok": not problems, "problems": problems[:10], "head": prev if rows else "GENESIS"}

    def read(self, seq: int | None = None) -> list[dict]:
        if seq is None:
            rows = self._all("SELECT seq, prev_hash, payload, commit_hash FROM commits ORDER BY seq")
        else:
            rows = self._all("SELECT seq, prev_hash, payload, commit_hash FROM commits WHERE seq=?", (seq,))
        out = []
        for s, p, payload, ch in rows:
            try:
                obj = json.loads(payload)
            except Exception:
                obj = {"_raw": payload[:200]}
            out.append({"seq": s, "prev": p, "commit_hash": ch, "payload": obj})
        return out

    def count(self) -> int:
        row = self._one("SELECT COUNT(*) FROM commits")
        return row[0]

    def _one(self, sql, args=()):
        with closing(sqlite3.connect(self.path)) as c:
            return c.execute(sql, args).fetchone()

    def _all(self, sql, args=()):
        with closing(sqlite3.connect(self.path)) as c:
            return c.execute(sql, args).fetchall()


def _now() -> str:
    import datetime
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
