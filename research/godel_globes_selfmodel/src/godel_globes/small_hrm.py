"""Small HRM with RLT feedback component and Caterpillar Coda setup (CPU torch).

No consciousness claim: a toy recurrent student for mechinterp instrument work on
benign storyworld state-machine transitions.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn


def eta_rlt(k: int, K: int) -> float:
    return 1.0 / (K - k) if K > 0 else 1.0


class CaterpillarCoda(nn.Module):
    """Coda GRU reused per caterpillar segment with segment-local carried state."""

    def __init__(self, d_in: int, d_hidden: int):
        super().__init__()
        self.gru = nn.GRUCell(d_in, d_hidden)
        self.out = nn.Linear(d_hidden, d_in)

    def forward(self, x: torch.Tensor, seg_state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.gru(x, seg_state)
        return self.out(h), h


class SmallHRM(nn.Module):
    def __init__(self, vocab: int, d_model: int = 32, d_hidden: int = 64, n_coda_segments: int = 3):
        super().__init__()
        self.emb = nn.Embedding(vocab, d_model)
        self.hrm = nn.GRUCell(d_model, d_hidden)
        self.coda = CaterpillarCoda(d_model, d_hidden)
        self.head = nn.Linear(d_hidden, vocab)
        self.n_coda_segments = n_coda_segments
        self.rlt_carried = None

    def forward(self, seq: torch.Tensor, K: int = 4, mode: str = "rlt") -> torch.Tensor:
        x = self.emb(seq)
        h = torch.zeros(x.size(1), self.hrm.hidden_size)
        outs = []
        seg_len = max(1, x.size(0) // self.n_coda_segments)
        for s in range(self.n_coda_segments):
            chunk = x[s * seg_len:(s + 1) * seg_len]
            seg_state = torch.zeros(x.size(1), self.coda.gru.hidden_size)
            for t in range(chunk.size(0)):
                h = self.hrm(chunk[t], h)
                c_out, seg_state = self.coda(chunk[t], seg_state)
            outs.append(self.head(h))
        logits = torch.stack(outs, dim=0).mean(0)
        # RLT component: carried answer state interpolation toward the block proposal
        prop = logits.detach().mean(0)
        if self.rlt_carried is None or self.rlt_carried.size(0) != prop.size(0):
            self.rlt_carried = torch.zeros_like(prop)
        for k in range(K):
            eta = eta_rlt(k, K) if mode == "rlt" else (1.0 if mode == "direct" else 0.5)
            self.rlt_carried = self.rlt_carried + eta * (prop - self.rlt_carried)
        return logits + 0.01 * self.rlt_carried.unsqueeze(0)
