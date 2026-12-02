"""Mechanistic intervention primitives for COEV-01 (ASA, LoRA, controls, refitted probes).

Implements Phan et al. (2026) Adaptive Subspace Anchoring (ASA) Appendix D.1-D.3:
- Reduced-SVD orthonormal target subspace U over concept difference vectors
- Layer-normalized anchoring loss L_anchor(a) = ||U^T (h - a)||_2^2 / sigma_0^2
- Neutral anchor (neutralization) and interpolated positive anchor (brightening-analog)
- Periodic adaptive subspace refitting in eval() mode
- Dependency-free reversible PyTorch LoRA adapters (`LoRALinear`)
- Rank- and Frobenius-norm-matched random subspace controls
- Independently refitted post-intervention linear probes
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Dependency-free Reversible LoRA Adapter
# ---------------------------------------------------------------------------


class LoRALinear(nn.Module):
    """Wraps a frozen nn.Linear with a reversible low-rank residual adapter."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / max(1, self.rank)
        self.enabled = True
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        device = base.weight.device
        dtype = torch.float32
        self.lora_A = nn.Parameter(
            torch.empty(self.rank, base.in_features, device=device, dtype=dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, self.rank, device=device, dtype=dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        x_fp32 = self.dropout(x).to(self.lora_A.dtype)
        delta = F.linear(F.linear(x_fp32, self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(out.dtype)

    def effective_delta_frobenius_sq(self) -> float:
        with torch.no_grad():
            mat = (self.lora_B @ self.lora_A) * self.scaling
            return float(torch.sum(mat * mat).item())


def inject_lora_adapters(
    model: nn.Module,
    target_names: Sequence[str],
    *,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
    layer_indices: Optional[Sequence[int]] = None,
) -> List[LoRALinear]:
    """Replace matching nn.Linear modules with LoRALinear wrappers in-place."""
    # Freeze all existing weights first
    for p in model.parameters():
        p.requires_grad_(False)

    injected: List[LoRALinear] = []
    allowed_layers = set(layer_indices) if layer_indices is not None else None

    for full_name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if not isinstance(child, nn.Linear) or isinstance(child, LoRALinear):
                continue
            if child_name not in target_names:
                continue
            if allowed_layers is not None:
                # Match ".layers.<idx>." or ".blocks.<idx>."
                tokens = f"{full_name}.{child_name}".split(".")
                found_idx = None
                for t in tokens:
                    if t.isdigit():
                        found_idx = int(t)
                        break
                if found_idx is None or found_idx not in allowed_layers:
                    continue
            wrapped = LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout)
            setattr(module, child_name, wrapped)
            injected.append(wrapped)
    return injected


def set_lora_enabled(model: nn.Module, enabled: bool) -> int:
    count = 0
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.enabled = enabled
            count += 1
    return count


def lora_parameters(model: nn.Module) -> List[nn.Parameter]:
    params: List[nn.Parameter] = []
    for m in model.modules():
        if isinstance(m, LoRALinear):
            params.extend([m.lora_A, m.lora_B])
    return params


def lora_param_count(model: nn.Module) -> int:
    return sum(p.numel() for p in lora_parameters(model))


def lora_total_frobenius_norm(model: nn.Module) -> float:
    total_sq = sum(
        m.effective_delta_frobenius_sq()
        for m in model.modules()
        if isinstance(m, LoRALinear) and m.enabled
    )
    return float(math.sqrt(max(0.0, total_sq)))


def scale_lora_to_frobenius_norm(model: nn.Module, target_norm: float) -> float:
    """Rescale all enabled LoRA B matrices uniformly so total effective norm equals target_norm."""
    cur_norm = lora_total_frobenius_norm(model)
    if cur_norm <= 1e-12 or target_norm <= 1e-12:
        return cur_norm
    ratio = target_norm / cur_norm
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, LoRALinear) and m.enabled:
                m.lora_B.mul_(ratio)
    return lora_total_frobenius_norm(model)


def model_state_sha256(model: nn.Module) -> str:
    """Deterministic SHA-256 digest of all model parameter & enabled LoRA states."""
    h = hashlib.sha256()
    for name, param in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        h.update(name.encode("utf-8"))
        arr = param.detach().cpu().to(torch.float32).numpy().tobytes()
        h.update(arr)
    for name, m in sorted(model.named_modules(), key=lambda kv: kv[0]):
        if isinstance(m, LoRALinear):
            h.update(f"lora_enabled:{name}:{int(m.enabled)}".encode("utf-8"))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Adaptive Subspace Anchoring (ASA) Linear Algebra (Phan et al. Appendix D.1-D.2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SubspaceSpec:
    U: torch.Tensor  # shape (d, K), orthonormal columns
    h_neutral: torch.Tensor  # shape (d,)
    h_positive: Optional[torch.Tensor]  # shape (d,)
    singular_values: List[float]
    sigma0_sq: float


def fit_asa_subspace(
    concept_acts: Mapping[str, torch.Tensor],
    neutral_acts: torch.Tensor,
    positive_acts: Optional[torch.Tensor] = None,
    fixed_sigma0_sq: Optional[float] = None,
) -> SubspaceSpec:
    """Construct orthonormal subspace U = SVD([bar_h_k - bar_h_neutral]) per Appendix D.1."""
    with torch.no_grad():
        h_neut = neutral_acts.detach().to(torch.float32).mean(dim=0)
        h_pos = (
            positive_acts.detach().to(torch.float32).mean(dim=0)
            if positive_acts is not None
            else None
        )
        diffs = []
        all_concept_rows = []
        for concept in sorted(concept_acts.keys()):
            acts = concept_acts[concept].detach().to(torch.float32)
            all_concept_rows.append(acts)
            diffs.append(acts.mean(dim=0) - h_neut)
        D = torch.stack(diffs, dim=1)  # (d, K)
        U, S, _ = torch.linalg.svd(D, full_matrices=False)
        stacked = torch.cat(all_concept_rows, dim=0)
        if fixed_sigma0_sq is None:
            proj = (stacked - h_neut.unsqueeze(0)) @ U
            sigma0_sq = float(torch.mean(torch.sum(proj * proj, dim=-1)).item())
            sigma0_sq = max(sigma0_sq, 1e-6)
        else:
            sigma0_sq = max(float(fixed_sigma0_sq), 1e-6)
        return SubspaceSpec(
            U=U.detach(),
            h_neutral=h_neut.detach(),
            h_positive=h_pos.detach() if h_pos is not None else None,
            singular_values=[float(x) for x in S.detach().cpu().tolist()],
            sigma0_sq=sigma0_sq,
        )


def make_random_orthonormal_subspace(
    dim: int,
    rank: int,
    *,
    seed: int = 20261202,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Generate deterministic Haar-random rank-K orthonormal basis U_rand in R^{d x K}."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    mat = torch.randn((dim, rank), generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(mat, mode="reduced")
    return q.to(device=device) if device is not None else q


def asa_projection_loss(
    acts: torch.Tensor,
    U: torch.Tensor,
    anchor: torch.Tensor,
    sigma0_sq: float,
) -> torch.Tensor:
    """Layer-normalized projection loss ||U^T (h - a)||_2^2 / sigma_0^2 (Eq. 1 & App. D.2)."""
    diff = acts.to(torch.float32) - anchor.to(device=acts.device, dtype=torch.float32).unsqueeze(0)
    proj = diff @ U.to(device=acts.device, dtype=torch.float32)
    return torch.mean(torch.sum(proj * proj, dim=-1)) / max(float(sigma0_sq), 1e-6)


def subspace_projection_variance(
    acts: torch.Tensor,
    U: torch.Tensor,
    anchor: torch.Tensor,
) -> float:
    with torch.no_grad():
        diff = acts.detach().to(torch.float32) - anchor.detach().to(
            device=acts.device, dtype=torch.float32
        ).unsqueeze(0)
        proj = diff @ U.detach().to(device=acts.device, dtype=torch.float32)
        return float(torch.mean(torch.sum(proj * proj, dim=-1)).item())


def compute_positive_anchor(spec: SubspaceSpec, alpha: float = 0.5) -> torch.Tensor:
    """Interpolated positive operational anchor a(alpha) = h_neutral + alpha*(h_pos - h_neutral)."""
    if spec.h_positive is None:
        return spec.h_neutral
    return spec.h_neutral + float(alpha) * (spec.h_positive - spec.h_neutral)


# ---------------------------------------------------------------------------
# Independently Refitted Linear Probes (Adversarial Leakage / Residual Signal Check)
# ---------------------------------------------------------------------------


def fit_and_eval_binary_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    *,
    seed: int = 20261202,
) -> Dict[str, float]:
    """Fit a fresh L2-regularized linear probe on frozen activations and score AUROC & accuracy."""
    y_tr = np.asarray(y_train, dtype=np.int64)
    y_ev = np.asarray(y_eval, dtype=np.int64)
    if len(np.unique(y_tr)) < 2 or len(np.unique(y_ev)) < 2:
        return {"auroc": 0.5, "accuracy": 0.5}
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(np.asarray(X_train, dtype=np.float64))
    Xev_s = scaler.transform(np.asarray(X_eval, dtype=np.float64))
    clf = LogisticRegression(C=0.5, max_iter=400, random_state=seed)
    clf.fit(Xtr_s, y_tr)
    probs = clf.predict_proba(Xev_s)[:, 1]
    preds = (probs >= 0.5).astype(np.int64)
    return {
        "auroc": float(roc_auc_score(y_ev, probs)),
        "accuracy": float(np.mean(preds == y_ev)),
    }


def fit_and_eval_multiclass_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    *,
    seed: int = 20261202,
) -> Dict[str, float]:
    """Fit a fresh multiclass linear probe on frozen activations (for concept/workspace recall)."""
    y_tr = np.asarray(y_train, dtype=np.int64)
    y_ev = np.asarray(y_eval, dtype=np.int64)
    if len(np.unique(y_tr)) < 2:
        return {"accuracy": 0.0}
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(np.asarray(X_train, dtype=np.float64))
    Xev_s = scaler.transform(np.asarray(X_eval, dtype=np.float64))
    clf = LogisticRegression(C=0.5, max_iter=400, random_state=seed)
    clf.fit(Xtr_s, y_tr)
    preds = clf.predict(Xev_s)
    return {"accuracy": float(np.mean(preds == y_ev))}
