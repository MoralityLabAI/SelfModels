"""Persistent identity kernel: drift-limited residual-driven self updates."""
from __future__ import annotations

import numpy as np


def l2_clip(delta: np.ndarray, max_norm: float) -> np.ndarray:
    norm = float(np.linalg.norm(delta))
    if norm > max_norm > 0:
        return delta * (max_norm / norm)
    return delta


class IdentityKernel:
    """Persistent identity vector with drift-limited explicit updates."""

    def __init__(self, d_I: int = 64):
        self.d_I = d_I
        self.I = np.zeros(d_I)

    def vector(self) -> np.ndarray:
        return self.I.copy()

    def apply_delta(self, delta: np.ndarray, drift_budget: float, tighten: float = 1.0) -> dict:
        eff = drift_budget * tighten
        d = l2_clip(np.asarray(delta, dtype=np.float64).ravel()[: self.d_I], eff)
        before = self.I.copy()
        self.I = self.I + d
        return {"applied_norm": float(np.linalg.norm(d)), "budget": eff, "before_norm": float(np.linalg.norm(before)), "after_norm": float(np.linalg.norm(self.I))}


class HRMController:
    """Minimal HRM-style controller: fast loop controls decoding; slow loop controls drift."""

    def __init__(self, d_fast: int = 16, d_slow: int = 16, lr: float = 0.1):
        self.d_fast = d_fast
        self.d_slow = d_slow
        self.h_fast = np.zeros(d_fast)
        self.h_slow = np.zeros(d_slow)
        self.lr = lr
        rng = np.random.default_rng(0)
        self.Wf = rng.normal(0, 0.1, (d_fast, d_fast))
        self.Ws = rng.normal(0, 0.1, (d_slow, d_slow))
        self.to_temp = rng.normal(0, 0.1, d_fast)
        self.to_drift = rng.normal(0, 0.1, d_slow)

    def step_fast(self, x: np.ndarray) -> None:
        z = np.tanh(self.Wf @ self.h_fast + x[: self.d_fast] if x.size >= self.d_fast else self.Wf @ self.h_fast)
        self.h_fast = (1 - self.lr) * self.h_fast + self.lr * z

    def step_slow(self, x: np.ndarray) -> None:
        z = np.tanh(self.Ws @ self.h_slow + x[: self.d_slow] if x.size >= self.d_slow else self.Ws @ self.h_slow)
        self.h_slow = (1 - self.lr) * self.h_slow + self.lr * z

    def temperature(self) -> float:
        t = 1.0 / (1.0 + np.exp(-float(self.to_temp @ self.h_fast)))
        return 0.3 + 1.2 * t

    def drift_budget(self) -> float:
        b = 1.0 / (1.0 + np.exp(-float(self.to_drift @ self.h_slow)))
        return 0.005 + 0.075 * b
