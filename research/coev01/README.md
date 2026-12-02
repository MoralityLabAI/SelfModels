# COEV-01: Coevolution Under Cognitive Intervention

Empirical benchmark and mechanistic intervention harness in `MoralityLabAI/SelfModels` with compatible evaluation interfaces for `LoopedTransformers` (`Frame`/`Metric`) and `DataGoblin` (`ExperimentRecord v1`, `ResearchHypothesis v1`, `TrainingGymSummary v1`, `TrainingGymEvent v1`).

- **Primary reference**: Phan et al. (Center for AI Safety), *Sentience Engineering: How to Stop Worrying About AI Consciousness* (`https://sentience-engineering.ai/paper.pdf`).
- **Preregistration**: [PREREGISTRATION.md](PREREGISTRATION.md) / [preregistration.json](preregistration.json).
- **Measured Results Report**: [REPORT.md](REPORT.md).

## Research Question

Does neutralizing proposed functional properties of consciousness via Adaptive Subspace Anchoring (ASA) introduce hidden costs in **adaptive control**, **metacognition**, **corrigibility**, **creative induction**, and **sustained cooperation** on **held-out environment structures**?

## Seven Independent Experimental Arms (Shared Checkpoint Lineage)

1. `unmodified_baseline`
2. `targeted_subspace_suppression` (ASA neutralization with adaptive subspace refitting)
3. `random_rank_norm_matched` (rank-$K$ random orthonormal subspace, Frobenius-norm-matched adapter)
4. `capability_matched_generic_degradation` (validation-calibrated generic attenuation matching base accuracy)
5. `retention_only_adapter` ($\lambda L_{\text{retain}}$ only, matched LoRA & optimizer steps)
6. `positive_anchor_intervention` (ASA brightening-analog toward non-anthropomorphic operational clarity anchor)
7. `reversible_causal_rescue` (disabling the targeted ASA adapter to test reversible causal mediation)

## Stages

- **Stage A** (`stage_a.py`): CPU-only synthetic recurrent controller qualification (`<= 2 GiB RAM`), strength/depth/horizon sweeps, independently refitted probes.
- **Stage B** (`stage_b.py`): Small weight-tied looped transformer (`<= 2 GiB RAM`), multi-block ASA RepLoRA, strength/depth/horizon sweeps, independently refitted probes.
- **Stage C** (`stage_c.py`): Pretrained open-weight ASA replication on `HuggingFaceTB/SmolLM2-135M-Instruct` (40–80% depth band, layers 12–23) on CPU with zero TPU/Colab/paid inference credits.

## Guardrails

- Zero distress induction and zero anthropomorphic reward shaping.
- No claims about phenomenal consciousness from functional measurements.
- Optional teacher rollouts are strictly restricted to local loopback `Inkling-2-Mini` (`inkling_router.py`).

## Quick Reproduction

```bash
# Fast CI qualification (Stage A & B, CPU-only)
python -m pytest research/coev01/test_coev01.py -q

# Full confirmation pipeline (Stage A, B, and C)
python -m research.coev01.run_coev01 --stages A,B,C
```
