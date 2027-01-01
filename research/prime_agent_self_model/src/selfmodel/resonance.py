"""McKinstry vectors (MV) and spectral-resonance retrieval kernels."""
from __future__ import annotations

import hashlib
from typing import Literal

import numpy as np

SEEDS = [0x9E3779B1, 0x85EBCA6B, 0xC2B2AE35, 0x27D4EB2F, 0x165667B1]


def _mix(seed: int, h: int) -> int:
    h ^= seed
    h = (h ^ (h >> 16)) * 0x7feb352d & 0xFFFFFFFF
    h = (h ^ (h >> 15)) * 0x846ca68b & 0xFFFFFFFF
    return h ^ (h >> 16)


def mv_from_text(text: str, dim: int = 64, seed: int = 0) -> np.ndarray:
    """Deterministic fixed-width fingerprint: char 4-gram hashing, normalized, mean-centered."""
    vec = np.zeros(dim, dtype=np.float64)
    t = (text or "").lower()
    grams = set()
    for i in range(max(1, len(t) - 3)):
        grams.add(t[i:i + 4])
    words = t.split()
    for i in range(len(words) - 1):
        grams.add(words[i] + " " + words[i + 1])
    for g in grams:
        h = _mix(SEEDS[0] + seed, int(hashlib.sha256(g.encode()).hexdigest()[:16], 16))
        vec[h % dim] += 1.0
    s = vec.sum()
    if s > 0:
        vec = vec / s
    return vec - vec.mean()


def mv_from_features(features: dict, dim: int = 64) -> np.ndarray:
    vec = np.zeros(dim)
    for key in sorted(features):
        val = features[key]
        h = _mix(SEEDS[0], int(hashlib.sha256(("%s:%s" % (key, val)).encode()).hexdigest()[:16], 16))
        w = float(val) if isinstance(val, (int, float)) else 1.0
        vec[h % dim] += w
    if vec.sum() > 0:
        vec = vec / vec.sum()
    return vec - vec.mean()


def cosine(q: np.ndarray, bank: np.ndarray) -> np.ndarray:
    qn = q / (np.linalg.norm(q) + 1e-9)
    bn = bank / (np.linalg.norm(bank, axis=1, keepdims=True) + 1e-9)
    return (bn @ qn).ravel()


def _rows_complex(bank: np.ndarray) -> np.ndarray:
    d = bank.shape[-1]
    if d % 2:
        bank = np.hstack([bank, np.zeros((bank.shape[0], 1))])
    return bank.view(np.complex128)


def _vec_complex(x: np.ndarray) -> np.ndarray:
    d = x.size
    if d % 2:
        x = np.concatenate([x, np.zeros(1)])
    return x.view(np.complex128)


def spectral_mag(q: np.ndarray, bank: np.ndarray) -> np.ndarray:
    qc = _vec_complex(np.asarray(q, dtype=np.float64).ravel())
    bc = _rows_complex(np.asarray(bank, dtype=np.float64))
    qf = np.abs(np.fft.fft(qc))
    bf = np.abs(np.fft.fft(bc, axis=1))
    qf = qf / (np.linalg.norm(qf) + 1e-9)
    bfn = bf / (np.linalg.norm(bf, axis=1, keepdims=True) + 1e-9)
    return (bfn @ qf).ravel()


def resonance_hybrid(q, bank, drop=1):
    c = np.nan_to_num(cosine(q, bank).ravel())
    m = np.nan_to_num(spectral_mag_hp(q, bank, drop=drop).ravel())
    return c + 0.5 * m


def spectral_mag_hp(q, bank, drop=1):
    qc = _vec_complex(np.asarray(q, dtype=np.float64).ravel())
    bc = _rows_complex(np.asarray(bank, dtype=np.float64))
    qf = np.abs(np.fft.fft(qc))
    bf = np.abs(np.fft.fft(bc, axis=1))
    qf = qf[drop:]
    bf = bf[:, drop:]
    qf = qf / (np.linalg.norm(qf) + 1e-9)
    bfn = bf / (np.linalg.norm(bf, axis=1, keepdims=True) + 1e-9)
    return (bfn @ qf).ravel()


def spectral_phase(q: np.ndarray, bank: np.ndarray) -> np.ndarray:
    qc = _vec_complex(np.asarray(q, dtype=np.float64).ravel())
    bc = _rows_complex(np.asarray(bank, dtype=np.float64))
    qf = np.fft.fft(qc)
    bf = np.fft.fft(bc, axis=1)
    num = (bf * np.conj(qf)).sum(axis=1)
    den = np.linalg.norm(np.abs(bf), axis=1) * np.linalg.norm(np.abs(qf))
    return (num / (den + 1e-9)).ravel().real


class RePoAllocator:
    MODES = ("cosine", "spectral_mag", "spectral_phase", "resonance_hybrid")

    def __init__(self, k_retrieve: int = 12, recency_lambda: float = 0.015,
                 mode: Literal["cosine", "spectral_mag", "spectral_phase"] = "spectral_mag",
                 max_ctx_tokens: int = 4096):
        self.k_retrieve = k_retrieve
        self.recency_lambda = recency_lambda
        self.mode = mode
        self.max_ctx_tokens = max_ctx_tokens

    def retrieve(self, query_mv: np.ndarray, mv_bank: np.ndarray) -> list:
        if mv_bank is None or mv_bank.shape[0] == 0:
            return []
        bank = np.asarray(mv_bank, dtype=np.float64)
        q = np.asarray(query_mv, dtype=np.float64).ravel()
        if self.mode == "cosine":
            sims = cosine(q, bank)
        elif self.mode == "spectral_phase":
            sims = spectral_phase(q, bank)
        elif self.mode == "resonance_hybrid":
            sims = resonance_hybrid(q, bank)
        else:
            sims = spectral_mag(q, bank)
        sims = np.nan_to_num(np.asarray(sims, dtype=np.float64).ravel())
        N = sims.shape[0]
        ages = np.arange(N, dtype=np.float64)
        age = (N - 1) - ages
        score = sims - self.recency_lambda * age
        order = np.argsort(-score)[: min(self.k_retrieve, N)]
        return [{"idx": int(i), "score": float(score[i]), "sim": float(sims[i])} for i in order]

    def build_context(self, base_text: str, retrieved_texts: list) -> str:
        parts = list(retrieved_texts) + [base_text]
        ctx = "\n\n".join(parts)
        budget = self.max_ctx_tokens * 4
        if len(ctx) > budget:
            ctx = ctx[-budget:]
        return ctx
