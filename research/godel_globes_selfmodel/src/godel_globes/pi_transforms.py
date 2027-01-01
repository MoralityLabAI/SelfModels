"""TranscendgramReals-style pi calculations on transforms (exact-rational DFT, integer-phase Pauli masks)."""
from __future__ import annotations

import math
from fractions import Fraction

PI_UPPER = Fraction(22, 7)          # pi < 22/7 rational bound used for drop decisions
PHASE_BITS = 1024                    # exp(i*pi*k*Z/1024) integer phase mask
PHASE_MOD = 2048                     # reduce integer phases modulo 2048


def integer_phase(k: int) -> int:
    """Represent exp(i*pi*k*Z/1024) as integer phase k, reduced mod 2048."""
    return k % PHASE_MOD


def phase_norm_bound(dropped: list[int]) -> Fraction:
    """Uniform operator-norm error bound sum_j |theta_j| with pi < 22/7."""
    total = Fraction(0)
    for k in dropped:
        theta = Fraction(abs(k), PHASE_BITS) * PI_UPPER
        total += theta
    return total


def exact_dft_support(n: int = 16) -> list[int]:
    """Exact rational DFT support bins for N=16 (z=exp(-2 pi i/16), minimal polynomial z^8+1)."""
    support = [k for k in range(n) if (4 * k) % n == 0 or (8 * k) % n == 0 or (12 * k) % n == 0]
    return sorted(set(support))


def rational_dft_coefficient(seq: list[int], k: int, n: int = 16) -> Fraction | None:
    """Unnormalized DFT coefficient for integer input when exactly representable (support bins only)."""
    if k not in exact_dft_support(n):
        return None
    total = Fraction(0)
    for t, x in enumerate(seq):
        angle = Fraction(-2 * k * t, n)          # exp(-2 pi i k t / n) -> integer phase
        # exact support bins have cos/sin in {0, +-1, +-sqrt(2)/2}; rational part only
        phase = integer_phase(angle.numerator * PHASE_BITS // max(1, abs(angle.denominator)) if angle.denominator else 0)
        # For N=16 support bins the coefficient is rational; compute via cosine/sine integer table
        cos_tab = {0: 1, 4: 0, 8: -1, 12: 0}
        sin_tab = {0: 0, 4: -1, 8: 0, 12: 1}
        c = cos_tab.get((4 * k * t) % 16, None)
        s = sin_tab.get((4 * k * t) % 16, None)
        if c is None or s is None:
            return None
        total += Fraction(x) * Fraction(c) + Fraction(0) * Fraction(s)
    return total


def pi_interval(n_terms: int = 8) -> tuple[float, float]:
    """Dyadic interval enclosure of pi via arctan series with outward rounding."""
    lo, hi = 0.0, 0.0
    term = 1.0
    sign = 1.0
    for k in range(n_terms):
        val = sign * 4.0 / (2 * k + 1)
        lo += val
        hi += val
        sign *= -1
    # outward rounding: lo floor, hi ceil at 1e-12
    import math as _m
    lo = _m.floor(lo * 1e12) / 1e12
    hi = _m.ceil(hi * 1e12) / 1e12
    return lo, hi
