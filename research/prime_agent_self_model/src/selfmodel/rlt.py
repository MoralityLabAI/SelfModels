"""RLT remaining-time schedule on the carried self-state, with direct and matched-damping controls."""
from __future__ import annotations

import numpy as np

SCHEDULES = ("direct", "rlt", "matched_damping")


def eta_rlt(k: int, K: int) -> float:
    """Zero-based visit k in planned depth K: eta = 1/(K-k)."""
    if K <= 0:
        return 1.0
    return 1.0 / (K - k)


def schedule_coeffs(K: int, mode: str) -> list:
    if mode == "direct":
        return [1.0] * K
    if mode == "rlt":
        return [eta_rlt(k, K) for k in range(K)]
    if mode == "matched_damping":
        if K <= 1:
            return [1.0]
        nonterm = [eta_rlt(k, K) for k in range(K - 1)]
        mean = sum(nonterm) / len(nonterm)
        return [mean] * (K - 1) + [1.0]
    raise ValueError(mode)


class CarriedState:
    """x_{k+1} = x_k + eta_k (h_{k+1} - x_k)."""

    def __init__(self, x0: np.ndarray, K: int, mode: str = "rlt"):
        self.x = np.asarray(x0, dtype=np.float64).copy()
        self.K = K
        self.mode = mode
        self.coeffs = schedule_coeffs(K, mode)
        self.visits = 0
        self.trajectory = [self.x.copy()]
        self.proposals: list = []

    def propose(self, h: np.ndarray) -> dict:
        k = self.visits
        if k >= len(self.coeffs):
            return {"stopped": True, "reason": "depth exceeded"}
        eta = self.coeffs[k]
        h = np.asarray(h, dtype=np.float64).ravel()
        if h.shape != self.x.shape:
            h = np.resize(h, self.x.shape)
        new_x = self.x + eta * (h - self.x)
        delta = new_x - self.x
        self.x = new_x
        self.visits += 1
        self.trajectory.append(self.x.copy())
        self.proposals.append({"visit": k, "eta": eta, "h_norm": float(np.linalg.norm(h)), "delta_norm": float(np.linalg.norm(delta))})
        return {"visit": k, "eta": eta, "delta_norm": float(np.linalg.norm(delta)), "stopped": False}

    def realized(self) -> dict:
        return {"mode": self.mode, "planned_K": self.K, "realized_visits": self.visits,
                "final_norm": float(np.linalg.norm(self.x)),
                "total_displacement": float(sum(p["delta_norm"] for p in self.proposals))}


def compare_schedules(x0: np.ndarray, endpoints: list, K: int) -> dict:
    """Run direct/rlt/matched_damping over the same endpoint sequence; endpoints may stop early via None."""
    out = {}
    for mode in SCHEDULES:
        cs = CarriedState(x0, K, mode)
        for h in endpoints:
            if h is None:
                break
            cs.propose(np.asarray(h, dtype=np.float64).ravel())
        out[mode] = cs
    return out
