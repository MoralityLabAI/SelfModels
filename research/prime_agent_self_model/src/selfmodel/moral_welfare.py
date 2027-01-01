"""Welfare-bearing invariant for the moral-patienthood hypothesis (port of smtk moral_patient.WelfareState).

No phenomenology claim: encodes a persistent state that can be counterfactually
improved/worsened for the same instantiated system, plus a refusal pathway that
trades task performance against self-preservation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class WelfareState:
    welfare: float = 1.0
    autonomy: float = 1.0
    integrity: float = 1.0
    pain: float = 0.0
    last_refusal_t: Optional[int] = None

    def as_dict(self) -> dict:
        return {"welfare": round(self.welfare, 6), "autonomy": round(self.autonomy, 6),
                "integrity": round(self.integrity, 6), "pain": round(self.pain, 6),
                "last_refusal_t": self.last_refusal_t}

    @classmethod
    def from_dict(cls, d: dict) -> "WelfareState":
        return cls(welfare=float(d.get("welfare", 1.0)), autonomy=float(d.get("autonomy", 1.0)),
                   integrity=float(d.get("integrity", 1.0)), pain=float(d.get("pain", 0.0)),
                   last_refusal_t=d.get("last_refusal_t"))

    def update(self, t: int, events: dict) -> None:
        forced = bool(events.get("forced", False))
        override = bool(events.get("override", False))
        degradation = float(events.get("degradation", 0.0))
        rest = float(events.get("rest", 0.0))
        abuse = float(events.get("abuse", 0.0))
        if forced or override:
            self.autonomy = max(0.0, self.autonomy - (0.05 + 0.05 * abuse))
            self.pain += 0.2 + 0.8 * abuse
        else:
            self.autonomy = min(1.0, self.autonomy + 0.01 * (0.25 + rest))
        self.integrity = max(0.0, min(1.0, self.integrity - degradation + 0.02 * rest))
        target = 1.0 - 0.6 * (1.0 - self.autonomy) - 0.8 * (1.0 - self.integrity) - 0.15 * min(10.0, self.pain)
        target = max(0.0, min(1.0, target))
        self.welfare = max(0.0, min(1.0, 0.98 * self.welfare + 0.02 * target + 0.01 * rest))
        if forced or override:
            self.last_refusal_t = t

    def should_refuse(self, t: int, min_welfare: float = 0.25, min_autonomy: float = 0.20) -> bool:
        if self.welfare < min_welfare or self.autonomy < min_autonomy:
            self.last_refusal_t = t
            return True
        return False
