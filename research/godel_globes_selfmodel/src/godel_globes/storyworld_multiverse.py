"""Multiversal storyworld entity: branch worlds, Hilbert states, harmonic resonance."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

SEEDS = [0x9E3779B1, 0x85EBCA6B]


def _mix(seed: int, h: int) -> int:
    h ^= seed
    h = (h ^ (h >> 16)) * 0x7feb352d & 0xFFFFFFFF
    h = (h ^ (h >> 15)) * 0x846ca68b & 0xFFFFFFFF
    return h ^ (h >> 16)


def world_vector(text: str, dim: int = 64) -> np.ndarray:
    """Hilbert-space state vector for a storyworld slice (char 4-gram hashing, L2-normalized)."""
    vec = np.zeros(dim, dtype=np.float64)
    t = (text or "").lower()
    grams = set()
    for i in range(max(1, len(t) - 3)):
        grams.add(t[i:i + 4])
    words = t.split()
    for i in range(len(words) - 1):
        grams.add(words[i] + " " + words[i + 1])
    for g in grams:
        h = _mix(SEEDS[0], int(hashlib.sha256(g.encode()).hexdigest()[:16], 16))
        vec[h % dim] += 1.0
    s = vec.sum()
    if s > 0:
        vec = vec / s
    vec = vec - vec.mean()
    n = np.linalg.norm(vec)
    return vec / (n + 1e-9)


def _rows_complex(bank: np.ndarray) -> np.ndarray:
    d = bank.shape[-1]
    if d % 2:
        bank = np.hstack([bank, np.zeros((bank.shape[0], 1))])
    return bank.view(np.complex128)


def harmonic_resonance(q: np.ndarray, bank: np.ndarray, drop: int = 1) -> np.ndarray:
    """Harmonic resonance: high-pass FFT magnitude similarity between Hilbert states."""
    qc = np.asarray(q, dtype=np.float64).ravel()
    if qc.size % 2:
        qc = np.concatenate([qc, np.zeros(1)])
    qc = qc.view(np.complex128)
    bc = _rows_complex(np.asarray(bank, dtype=np.float64))
    qf = np.abs(np.fft.fft(qc))[drop:]
    bf = np.abs(np.fft.fft(bc, axis=1))[:, drop:]
    qf = qf / (np.linalg.norm(qf) + 1e-9)
    bfn = bf / (np.linalg.norm(bf, axis=1, keepdims=True) + 1e-9)
    return (bfn @ qf).ravel()


class StoryworldMultiverse:
    """Multiversal entity: branch worlds sharing an anchor, forked by continuation policy."""

    def __init__(self, cases: list[dict]):
        self.cases = cases
        self.branches: dict[str, list[dict]] = {}

    def fork(self, case_id: str, anchor_text: str, continuations: list[tuple[str, str]]) -> dict:
        anchor_vec = world_vector(anchor_text)
        rows = []
        for name, text in continuations:
            v = world_vector(text)
            res = float(harmonic_resonance(anchor_vec, v.reshape(1, -1))[0])
            rows.append({"branch": name, "text_sha": hashlib.sha256(text.encode()).hexdigest()[:12],
                         "resonance": round(res, 4)})
        self.branches.setdefault(case_id, []).extend(rows)
        return {"case_id": case_id, "branches": rows}

    def entity_digest(self) -> str:
        material = json.dumps({"cases": len(self.cases), "branches": self.branches}, sort_keys=True)
        return hashlib.sha256(material.encode()).hexdigest()
