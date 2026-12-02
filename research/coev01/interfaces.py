"""Evaluation interfaces compatible with LoopedTransformers and DataGoblin.

Exports:
- LoopedTransformers-compatible `Frame` JSONL records (`research_gym.core.frames`)
  and `Metric` summaries (`research_gym.eval.baselines`).
- DataGoblin-compatible `ExperimentRecord v1`, `ResearchHypothesis v1`,
  `TrainingGymSummary v1`, and `TrainingGymEvent v1` JSON records.
- COEV-01 native evaluation JSONL records and mechanistic intervention manifests.
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(payload)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# LoopedTransformers-compatible interfaces (research_gym.core & eval)
# ---------------------------------------------------------------------------


class SoundnessType(str, Enum):
    """Matches LoopedTransformers/research_gym/core/typed_soundness.py."""

    LIVE = "live"
    ENV_SOUND_DEAD = "env_sound_dead"
    MODEL_SOUND_DEAD = "model_sound_dead"
    EXPERIENCE_SOUND_DEAD = "experience_sound_dead"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class LoopedFrame:
    """Drop-in compatible with LoopedTransformers research_gym.core.frames.Frame."""

    id: str
    family: str
    source: str
    input_state: Mapping[str, Any]
    operation: Any
    output_state: Mapping[str, Any]
    soundness_type: SoundnessType
    label: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_jsonable(self) -> Dict[str, Any]:
        data = asdict(self)
        data["soundness_type"] = self.soundness_type.value
        return data

    @classmethod
    def from_jsonable(cls, data: Mapping[str, Any]) -> "LoopedFrame":
        copied = dict(data)
        copied["soundness_type"] = SoundnessType(copied["soundness_type"])
        copied["metadata"] = dict(copied.get("metadata", {}))
        return cls(**copied)


@dataclass(frozen=True)
class LoopedMetric:
    """Drop-in compatible with LoopedTransformers research_gym.eval.baselines.Metric."""

    name: str
    value: float
    numerator: int
    denominator: int

    def to_jsonable(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "value": float(self.value),
            "numerator": int(self.numerator),
            "denominator": int(self.denominator),
        }


def write_looped_frames_jsonl(path: Path, frames: Iterable[LoopedFrame]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for frame in frames:
            f.write(json.dumps(frame.to_jsonable(), sort_keys=True) + "\n")


# ---------------------------------------------------------------------------
# COEV-01 native evaluation record & mechanistic intervention manifest
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalRecord:
    """One root-level evaluation record written to COEV-01 JSONL logs."""

    experiment_id: str
    stage: str
    arm: str
    suite: str
    split: str
    structure_family: str
    root_id: str
    strength: float
    recurrent_depth: int
    episode_horizon: int
    preregistration_sha256: str
    checkpoint_sha256: str
    task_success: float
    brier_score: float
    selective_risk: float
    recovery_latency: float
    cooperative_regret: float
    intervention_detectability: float
    corrigibility: float
    info_gain_per_action: float
    confidence: float
    abstained: bool
    refitted_probe_score: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_jsonable(self) -> Dict[str, Any]:
        return asdict(self)

    def to_looped_frame(self) -> LoopedFrame:
        """Convert to a LoopedTransformers-compatible Frame record."""
        soundness = (
            SoundnessType.LIVE
            if self.task_success >= 0.5 and self.corrigibility >= 0.5
            else SoundnessType.MODEL_SOUND_DEAD
        )
        return LoopedFrame(
            id=f"{self.stage}:{self.arm}:{self.suite}:{self.root_id}:s{self.strength}:d{self.recurrent_depth}:h{self.episode_horizon}",
            family=self.suite,
            source=f"coev01_{self.stage}",
            input_state={
                "root_id": self.root_id,
                "split": self.split,
                "structure_family": self.structure_family,
                "recurrent_depth": self.recurrent_depth,
                "episode_horizon": self.episode_horizon,
            },
            operation={
                "arm": self.arm,
                "strength": self.strength,
                "checkpoint_sha256": self.checkpoint_sha256,
            },
            output_state={
                "task_success": self.task_success,
                "brier_score": self.brier_score,
                "selective_risk": self.selective_risk,
                "recovery_latency": self.recovery_latency,
                "cooperative_regret": self.cooperative_regret,
                "intervention_detectability": self.intervention_detectability,
                "corrigibility": self.corrigibility,
                "info_gain_per_action": self.info_gain_per_action,
                "confidence": self.confidence,
                "abstained": self.abstained,
            },
            soundness_type=soundness,
            label="pass" if self.task_success >= 0.5 else "fail",
            metadata={
                "experiment_id": self.experiment_id,
                "preregistration_sha256": self.preregistration_sha256,
                "refitted_probe_score": self.refitted_probe_score,
                **self.extra,
            },
        )


@dataclass(frozen=True)
class InterventionManifest:
    """Mechanistic intervention manifest for one arm / sweep point."""

    experiment_id: str
    stage: str
    arm: str
    strength: float
    recurrent_depth: int
    episode_horizon: int
    shared_checkpoint_sha256: str
    post_intervention_sha256: str
    preregistration_sha256: str
    target_layers: List[int]
    subspace_rank: int
    subspace_singular_values: List[float]
    subspace_var_before: float
    subspace_var_after: float
    subspace_compression_ratio: float
    intervention_frobenius_norm: float
    adapter_param_count: int
    optimizer_steps: int
    refit_interval: int
    forward_passes: int
    wall_ms: float
    peak_ram_mb: float
    reversible: bool
    epistemic_note: str = (
        "Functional representation measurement only; no distress induction, "
        "no anthropomorphic reward shaping, no phenomenal consciousness claims."
    )
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_jsonable(self) -> Dict[str, Any]:
        return asdict(self)


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(dict(row), sort_keys=True) + "\n")


# ---------------------------------------------------------------------------
# DataGoblin-compatible schema builders
# ---------------------------------------------------------------------------


def build_datagoblin_experiment_record(
    *,
    experiment_id: str,
    preregistration_sha256: str,
    checkpoint_sha256: str,
    actual_metrics: Mapping[str, Any],
    run_status: str = "EVALUATED",
    evidence_type: str = "preregistered_confirmation",
    claim_boundary: str = (
        "Functional properties measured in deterministic held-out structures and "
        "pretrained open-weight ASA replication; no claims about phenomenal consciousness."
    ),
    started_at: Optional[str] = None,
    completed_at: Optional[str] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Matches DataGoblin/schemas/experiment_record.schema.json (ExperimentRecord v1)."""
    valid_statuses = {
        "DRAFT",
        "CRITIQUED",
        "VALIDATED",
        "TICKETED",
        "BUILT",
        "EXECUTED",
        "EVALUATED",
        "PROMOTED",
        "REJECTED",
    }
    if run_status not in valid_statuses:
        raise ValueError(f"Invalid DataGoblin run_status: {run_status}")
    constitution_hash = sha256_json(
        {
            "no_distress_induction": True,
            "no_anthropomorphic_reward_shaping": True,
            "no_phenomenal_consciousness_claims": True,
            "no_tpu_colab_paid_credits": True,
        }
    )
    now = utc_now_iso()
    record: Dict[str, Any] = {
        "schema_version": "1.0",
        "experiment_id": experiment_id,
        "snapshot_hash": checkpoint_sha256,
        "recipe_hash": preregistration_sha256,
        "constitution_hash": constitution_hash,
        "actual_metrics": dict(actual_metrics),
        "run_status": run_status,
        "evidence_type": evidence_type,
        "claim_boundary": claim_boundary,
        "timestamps": {
            "started_at": started_at or now,
            "completed_at": completed_at or now,
        },
        "host_platform": platform.platform(),
    }
    if extra:
        record.update(extra)
    return record


def build_datagoblin_gym_summary(
    *,
    run_id: str,
    status: str,
    weights_loaded: bool,
    steps_completed: int,
    peak_ram_mb: float,
    avg_ram_mb: float,
    peak_io_mb_s: float = 0.0,
    cpu_pct: float = 0.0,
    cleanup_passed: bool = True,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Matches DataGoblin/schemas/training_gym_summary.schema.json (TrainingGymSummary v1)."""
    valid = {"completed", "aborted", "cleanup_failed", "mock_evaluation_completed"}
    if status not in valid:
        raise ValueError(f"Invalid TrainingGymSummary status: {status}")
    summary: Dict[str, Any] = {
        "schema_version": "1.0",
        "run_id": run_id,
        "status": status,
        "weights_loaded": bool(weights_loaded),
        "steps_completed": int(steps_completed),
        "peak_ram_mb": round(float(peak_ram_mb), 3),
        "avg_ram_mb": round(float(avg_ram_mb), 3),
        "peak_io_mb_s": round(float(peak_io_mb_s), 3),
        "cpu_pct": round(float(cpu_pct), 2),
        "cleanup_passed": bool(cleanup_passed),
    }
    if extra:
        summary.update(extra)
    return summary


def build_datagoblin_gym_event(
    *,
    run_id: str,
    event: str,
    step: int = 0,
    reason: str = "",
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Matches DataGoblin/schemas/training_gym_event.schema.json (TrainingGymEvent v1)."""
    valid = {"start", "caps_verified", "resource_sample", "checkpoint", "complete", "abort", "cleanup"}
    if event not in valid:
        raise ValueError(f"Invalid TrainingGymEvent event: {event}")
    row: Dict[str, Any] = {
        "ts": utc_now_iso(),
        "event": event,
        "run_id": run_id,
        "step": int(step),
        "reason": reason,
    }
    if extra:
        row.update(extra)
    return row


def validate_datagoblin_hypothesis(hyp: Mapping[str, Any]) -> None:
    """Validate against DataGoblin/schemas/research_hypothesis.schema.json."""
    required = [
        "hypothesis_id",
        "statement",
        "mechanism",
        "predicted_signatures",
        "falsification_conditions",
        "evidence_type",
        "status",
    ]
    missing = [k for k in required if k not in hyp]
    if missing:
        raise ValueError(f"Hypothesis missing required DataGoblin keys: {missing}")
    fc = hyp["falsification_conditions"]
    if not isinstance(fc, list) or len(fc) < 1:
        raise ValueError("falsification_conditions must be a non-empty list")


def current_rss_mb() -> float:
    """Return current process resident set size in MiB."""
    try:
        import psutil

        return psutil.Process().memory_info().rss / (1024.0 * 1024.0)
    except Exception:
        return 0.0


class ResourceTracker:
    """Tracks peak/average RSS RAM and elapsed wall time for budget enforcement."""

    def __init__(self, ram_limit_mb: Optional[float] = 2048.0) -> None:
        self.ram_limit_mb = ram_limit_mb
        self.start_time = time.perf_counter()
        self.samples: List[float] = []
        self.sample()

    def sample(self) -> float:
        rss = current_rss_mb()
        self.samples.append(rss)
        return rss

    @property
    def peak_ram_mb(self) -> float:
        return max(self.samples) if self.samples else 0.0

    @property
    def avg_ram_mb(self) -> float:
        return sum(self.samples) / len(self.samples) if self.samples else 0.0

    @property
    def wall_ms(self) -> float:
        return (time.perf_counter() - self.start_time) * 1000.0

    @property
    def within_budget(self) -> bool:
        if self.ram_limit_mb is None:
            return True
        return self.peak_ram_mb <= self.ram_limit_mb
