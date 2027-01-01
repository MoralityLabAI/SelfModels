"""Godel globes: 5D tuples (t, spin, h1, h2, h3) encapsulating storyworld state transforms."""
from __future__ import annotations

import hashlib
import json
from fractions import Fraction

from .pi_transforms import integer_phase, phase_norm_bound, PI_UPPER


class GodelGlobe:
    """5D tuple (t, spin, h1, h2, h3): time, spin (next to t), three harmonic coordinates."""

    DIMS = 5

    def __init__(self, t: float, spin: float, h1: float, h2: float, h3: float):
        self.t = float(t)
        self.spin = float(spin)
        self.h = [float(h1), float(h2), float(h3)]

    def tuple5(self) -> tuple:
        return (self.t, self.spin, self.h[0], self.h[1], self.h[2])

    @classmethod
    def mint(cls, t: float, state_vector: list[float], phase_k: int) -> "GodelGlobe":
        """Mint a globe from a Hilbert state transform with integer-phase spin next to t."""
        spin = float(integer_phase(phase_k)) / 2048.0 * 2.0 - 1.0
        h = state_vector[:3]
        return cls(t, spin, h[0], h[1], h[2])

    def spin_flip(self) -> "GodelGlobe":
        return GodelGlobe(self.t, -self.spin, self.h[0], self.h[1], self.h[2])

    def fork(self, dt: float) -> "GodelGlobe":
        return GodelGlobe(self.t + dt, self.spin, self.h[0], self.h[1], self.h[2])

    def digest(self) -> str:
        material = json.dumps(self.tuple5(), sort_keys=True)
        return hashlib.sha256(material.encode()).hexdigest()[:16]

    def phase_error_bound(self, dropped: list[int]) -> Fraction:
        return phase_norm_bound(dropped)

    def __repr__(self) -> str:
        return f"GodelGlobe(t={self.t:.3f},spin={self.spin:+.3f},h={[round(x,3) for x in self.h]})"
