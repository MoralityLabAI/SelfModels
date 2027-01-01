"""Top-k SAE on small-HRM activations + mechinterp feature report (CPU torch)."""
from __future__ import annotations

import torch
import torch.nn as nn


class TopKSAE(nn.Module):
    def __init__(self, d_in: int, d_sae: int = 64, k: int = 8):
        super().__init__()
        self.encoder = nn.Linear(d_in, d_sae)
        self.decoder = nn.Linear(d_sae, d_in)
        self.k = k
        self.d_sae = d_sae

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        topk = torch.topk(z, k=self.k, dim=-1)
        mask = torch.zeros_like(z)
        mask.scatter_(-1, topk.indices, 1.0)
        z = z * mask
        return self.decoder(z), z


def train_sae(activations: torch.Tensor, steps: int = 300, lr: float = 1e-3) -> TopKSAE:
    d_in = activations.size(-1)
    sae = TopKSAE(d_in, d_sae=min(64, 4 * d_in), k=8)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    for _ in range(steps):
        x = activations[torch.randint(0, activations.size(0), (64,))]
        recon, z = sae(x)
        loss = ((recon - x) ** 2).mean() + 1e-3 * (z ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return sae


def feature_report(sae: TopKSAE, activations: torch.Tensor, labels: torch.Tensor) -> dict:
    with torch.no_grad():
        _, z = sae(activations)
        feats = z.abs().mean(0)
        top = torch.topk(feats, k=5).indices.tolist()
        corr = {}
        for f in top:
            fv = z[:, f]
            c = float(torch.corrcoef(torch.stack([fv, labels.float()]))[0, 1]) if fv.std() > 0 else 0.0
            corr[int(f)] = round(c, 3)
    return {"top_features": top, "label_corr": corr}
