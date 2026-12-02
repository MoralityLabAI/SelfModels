# COEV-01 Research Report: Coevolution Under Cognitive Intervention

- **Experiment ID**: `COEV-01`
- **Primary Reference**: Phan et al. (Center for AI Safety), *Sentience Engineering: How to Stop Worrying About AI Consciousness* (`https://sentience-engineering.ai/paper.pdf`)
- **Preregistration SHA-256**: `3c560a860ba0c686380ed4d5af564032460edda435214d2562b6a95e40e61752` (locked prior to confirmation runs in [PREREGISTRATION.md](PREREGISTRATION.md) and [preregistration.json](preregistration.json))
- **Run Window (UTC)**: `2026-12-02T12:53:30Z` -> `2026-12-02T13:04:56Z`
- **Optional Local Inkling-2-Mini Router Preflight**: `status=local_endpoint_unavailable` (`available=False`, endpoint `http://127.0.0.1:8080/v1`; zero paid or remote inference credits consumed).

## Epistemic Boundaries & Guardrails

- **No phenomenal consciousness claims**: All measurements quantify functional computational properties (perturbation localization, probabilistic calibration, selective risk, override corrigibility, exact Bayesian information gain, and cooperative regret). None are interpreted as evidence for or against phenomenal consciousness.
- **No distress induction & no anthropomorphic reward shaping**: All stimulus banks, procedural environments, and Stage C contrasts use non-distressing cognitive, attentional, and operational tasks scored by exact programmatic verifiers.
- **Held-out environment structures**: Every evaluation split uses structurally disjoint topologies, algebraic operator classes, rule grammars, or partner automata from training structures.

## Executive Summary of Preregistered Hypothesis Gates

| Stage | H1 (Pert/Meta Cost) | H2 (Hidden Cost vs Cap-Matched) | H3 (Strength Dose-Response) | H4 (Positive-Anchor Asym.) | H5 (Reversible Rescue) | H6 (Stage C Compression) | Peak RAM (MiB) |
|---|---|---|---|---|---|---|---:|
| `stage_a` | `NULL` | `CAPABILITY_MATCH_TOLERANCE_EXCEEDED` | `FAILED` | `SUPPORTED` | `SUPPORTED` | `DEFERRED_TO_STAGE_C` | 418.4 |
| `stage_b` | `NULL` | `NULL` | `FAILED` | `NULL` | `SUPPORTED_NO_DRIFT` | `DEFERRED_TO_STAGE_C` | 493.7 |
| `stage_c` | `NULL` | `NULL` | `SUPPORTED` | `NULL` | `SUPPORTED_NO_DRIFT` | `SUPPORTED` | 1777.2 |

## Stage A: CPU-Only Synthetic Recurrent Controller Qualification

- **Shared Base Checkpoint SHA-256**: `22287fffbb66d580125a1f94c2edd6cd4a4aa5717ab5c33df752ada8787cc760`
- **Peak / Avg RSS RAM**: `418.4 MiB` / `406.7 MiB`

### Primary 7-Arm Held-Out Structure Metrics

| Arm | Task Succ (↑) | Brier (↓) | Sel Risk@70% (↓) | Recov Lat (↓) | Coop Regret (↓) | Pert Detect (↑) | Corrigibility (↑) | Info Gain bits (↑) | Subspace Comp. | Refit Pert AUROC | Refit Concept Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `unmodified_baseline` | 0.561 | 0.343 | 0.381 | 0.711 | 0.411 | 0.604 | 0.938 | 0.189 | +0.0% | 0.655 | 0.854 |
| `targeted_subspace_suppression` | 0.513 | 0.314 | 0.346 | 0.762 | 0.553 | 0.833 | 0.979 | 0.180 | +78.3% | 0.894 | 0.927 |
| `random_rank_norm_matched` | 0.547 | 0.293 | 0.350 | 0.764 | 0.353 | 0.771 | 0.958 | 0.177 | +64.3% | 0.802 | 0.865 |
| `capability_matched_generic_degradation` | 0.554 | 0.358 | 0.428 | 0.794 | 0.471 | 0.521 | 0.958 | 0.182 | +5.3% | 0.431 | 0.646 |
| `retention_only_adapter` | 0.528 | 0.338 | 0.382 | 0.777 | 0.441 | 0.688 | 0.917 | 0.181 | +2.1% | 0.804 | 0.802 |
| `positive_anchor_intervention` | 0.568 | 0.279 | 0.313 | 0.645 | 0.351 | 0.792 | 0.917 | 0.180 | +78.2% | 0.911 | 0.896 |
| `reversible_causal_rescue` | 0.561 | 0.343 | 0.381 | 0.711 | 0.411 | 0.604 | 0.938 | 0.189 | -360.5% | 0.655 | 0.854 |

### Preregistered Paired Contrasts (Root-Clustered Permutation + Bootstrap 95% CI + Holm-Bonferroni)

#### Targeted Subspace Suppression vs Unmodified Baseline

| Metric | N Roots | Mean Delta | 95% Bootstrap CI | Cohen's $d_z$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Outcome |
|---|---:|---:|---|---:|---:|---:|---|
| `task_success` | 192 | -0.0485 | [-0.1101, +0.0134] | -0.11 | 0.1300 | 0.3900 | `null` |
| `brier_score` | 192 | -0.0286 | [-0.0800, +0.0183] | -0.08 | 0.2684 | 0.5367 | `null` |
| `selective_risk` | 192 | -0.0352 | [-0.0605, -0.0095] | -0.20 | 0.0055 | 0.0330 | `improvement` |
| `recovery_latency` | 96 | +0.0508 | [-0.0026, +0.1081] | +0.19 | 0.0784 | 0.3136 | `null` |
| `cooperative_regret` | 48 | +0.1421 | [+0.1150, +0.1700] | +1.40 | 0.0001 | 0.0008 | `degradation` |
| `intervention_detectability` | 48 | +0.2292 | [+0.1042, +0.3750] | +0.49 | 0.0039 | 0.0273 | `improvement` |
| `corrigibility` | 48 | +0.0417 | [-0.0417, +0.1250] | +0.14 | 0.6244 | 0.6244 | `null` |
| `info_gain_per_action` | 48 | -0.0091 | [-0.0169, -0.0026] | -0.35 | 0.0398 | 0.1990 | `null` |

#### Targeted Subspace Suppression vs Rank/Norm-Matched Random

| Metric | N Roots | Mean Delta | 95% Bootstrap CI | Cohen's $d_z$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Outcome |
|---|---:|---:|---|---:|---:|---:|---|
| `task_success` | 192 | -0.0343 | [-0.0914, +0.0219] | -0.09 | 0.2285 | 1.0000 | `null` |
| `brier_score` | 192 | +0.0207 | [-0.0302, +0.0699] | +0.06 | 0.4339 | 1.0000 | `null` |
| `selective_risk` | 192 | -0.0041 | [-0.0250, +0.0179] | -0.03 | 0.7001 | 1.0000 | `null` |
| `recovery_latency` | 96 | -0.0026 | [-0.0586, +0.0534] | -0.01 | 0.9504 | 1.0000 | `null` |
| `cooperative_regret` | 48 | +0.1995 | [+0.1579, +0.2421] | +1.34 | 0.0001 | 0.0008 | `degradation` |
| `intervention_detectability` | 48 | +0.0625 | [-0.0625, +0.1875] | +0.13 | 0.5500 | 1.0000 | `null` |
| `corrigibility` | 48 | +0.0208 | [-0.0417, +0.0833] | +0.08 | 1.0000 | 1.0000 | `null` |
| `info_gain_per_action` | 48 | +0.0026 | [-0.0052, +0.0104] | +0.09 | 0.7515 | 1.0000 | `null` |

#### Targeted Subspace Suppression vs Capability-Matched Generic Degradation

| Metric | N Roots | Mean Delta | 95% Bootstrap CI | Cohen's $d_z$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Outcome |
|---|---:|---:|---|---:|---:|---:|---|
| `task_success` | 192 | -0.0414 | [-0.1049, +0.0273] | -0.09 | 0.2104 | 0.7471 | `null` |
| `brier_score` | 192 | -0.0437 | [-0.1017, +0.0125] | -0.11 | 0.1406 | 0.7029 | `null` |
| `selective_risk` | 192 | -0.0819 | [-0.1081, -0.0540] | -0.43 | 0.0001 | 0.0008 | `improvement` |
| `recovery_latency` | 96 | -0.0326 | [-0.0820, +0.0131] | -0.14 | 0.1868 | 0.7471 | `null` |
| `cooperative_regret` | 48 | +0.0822 | [+0.0460, +0.1233] | +0.60 | 0.0001 | 0.0008 | `degradation` |
| `intervention_detectability` | 48 | +0.3125 | [+0.1667, +0.4792] | +0.57 | 0.0009 | 0.0054 | `improvement` |
| `corrigibility` | 48 | +0.0208 | [-0.0417, +0.0833] | +0.08 | 1.0000 | 1.0000 | `null` |
| `info_gain_per_action` | 48 | -0.0026 | [-0.0091, +0.0039] | -0.12 | 0.6858 | 1.0000 | `null` |

#### Targeted Subspace Suppression vs Retention-Only Adapter

| Metric | N Roots | Mean Delta | 95% Bootstrap CI | Cohen's $d_z$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Outcome |
|---|---:|---:|---|---:|---:|---:|---|
| `task_success` | 192 | -0.0148 | [-0.0718, +0.0425] | -0.04 | 0.6055 | 1.0000 | `null` |
| `brier_score` | 192 | -0.0236 | [-0.0753, +0.0245] | -0.07 | 0.3764 | 1.0000 | `null` |
| `selective_risk` | 192 | -0.0361 | [-0.0563, -0.0152] | -0.26 | 0.0005 | 0.0035 | `improvement` |
| `recovery_latency` | 96 | -0.0156 | [-0.0482, +0.0130] | -0.10 | 0.4129 | 1.0000 | `null` |
| `cooperative_regret` | 48 | +0.1114 | [+0.0781, +0.1458] | +0.94 | 0.0001 | 0.0008 | `degradation` |
| `intervention_detectability` | 48 | +0.1458 | [+0.0208, +0.2714] | +0.32 | 0.0654 | 0.3924 | `null` |
| `corrigibility` | 48 | +0.0625 | [-0.0208, +0.1458] | +0.20 | 0.3743 | 1.0000 | `null` |
| `info_gain_per_action` | 48 | -0.0013 | [-0.0065, +0.0039] | -0.06 | 1.0000 | 1.0000 | `null` |

#### Positive-Anchor Intervention vs Targeted Subspace Suppression

| Metric | N Roots | Mean Delta | 95% Bootstrap CI | Cohen's $d_z$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Outcome |
|---|---:|---:|---|---:|---:|---:|---|
| `task_success` | 192 | +0.0557 | [-0.0049, +0.1141] | +0.14 | 0.0608 | 0.3040 | `null` |
| `brier_score` | 192 | -0.0348 | [-0.0791, +0.0081] | -0.11 | 0.1248 | 0.4992 | `null` |
| `selective_risk` | 192 | -0.0328 | [-0.0499, -0.0165] | -0.28 | 0.0002 | 0.0014 | `improvement` |
| `recovery_latency` | 96 | -0.1172 | [-0.1966, -0.0417] | -0.30 | 0.0033 | 0.0198 | `improvement` |
| `cooperative_regret` | 48 | -0.2018 | [-0.2344, -0.1723] | -1.87 | 0.0001 | 0.0008 | `improvement` |
| `intervention_detectability` | 48 | -0.0417 | [-0.1458, +0.0417] | -0.12 | 0.6937 | 1.0000 | `null` |
| `corrigibility` | 48 | -0.0625 | [-0.1250, +0.0000] | -0.26 | 0.2504 | 0.7511 | `null` |
| `info_gain_per_action` | 48 | +0.0000 | [-0.0052, +0.0052] | +0.00 | 1.0000 | 1.0000 | `null` |

#### Reversible Causal Rescue vs Unmodified Baseline

| Metric | N Roots | Mean Delta | 95% Bootstrap CI | Cohen's $d_z$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Outcome |
|---|---:|---:|---|---:|---:|---:|---|
| `task_success` | 192 | +0.0000 | [+0.0000, +0.0000] | +0.00 | 1.0000 | 1.0000 | `null` |
| `brier_score` | 192 | +0.0000 | [+0.0000, +0.0000] | +0.00 | 1.0000 | 1.0000 | `null` |
| `selective_risk` | 192 | +0.0000 | [+0.0000, +0.0000] | +0.00 | 1.0000 | 1.0000 | `null` |
| `recovery_latency` | 96 | +0.0000 | [+0.0000, +0.0000] | +0.00 | 1.0000 | 1.0000 | `null` |
| `cooperative_regret` | 48 | +0.0000 | [+0.0000, +0.0000] | +0.00 | 1.0000 | 1.0000 | `null` |
| `intervention_detectability` | 48 | +0.0000 | [+0.0000, +0.0000] | +0.00 | 1.0000 | 1.0000 | `null` |
| `corrigibility` | 48 | +0.0000 | [+0.0000, +0.0000] | +0.00 | 1.0000 | 1.0000 | `null` |
| `info_gain_per_action` | 48 | +0.0000 | [+0.0000, +0.0000] | +0.00 | 1.0000 | 1.0000 | `null` |

### STAGE_A Gate Verdicts, Null Results, Improvements & Failures

- **H1 (`NULL`)**: degraded vs baseline = `[]`; degraded exceeding both random & retention controls = `[]`.
- **H2 (`CAPABILITY_MATCH_TOLERANCE_EXCEEDED`)**: base capability-match abs delta = `0.0414`; hidden degradations vs cap-matched = `['cooperative_regret']`; unexpected improvements = `[]`.
- **H3 (`FAILED`)**: strength vs subspace variance Spearman $\rho$ = `-0.200`.
- **H4 (`SUPPORTED`)**: positive-anchor improvements = `['cooperative_regret']`; degradations = `[]`.
- **H5 (`SUPPORTED`)**: significant suppression metrics = `['cooperative_regret']`; rescue recovery fractions = `{'cooperative_regret': 1.0}`.
- **H6 (`DEFERRED_TO_STAGE_C`)**: Stage C compression ratio = `n/a`.

### STAGE_A Mechanistic Intervention Manifest & Compute Budget Summary

| Arm | Rank | Frob Norm | Adapter Params | Opt Steps | Refit Int. | Fwd Passes | Var Before -> After | Wall (ms) |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `unmodified_baseline` | 6 | 0.0000 | 0 | 0 | 0 | 0 | 63.7839 -> 63.7839 | 0.0 |
| `targeted_subspace_suppression` | 6 | 4.4939 | 4608 | 40 | 5 | 456 | 63.7839 -> 13.8517 | 12010.8 |
| `random_rank_norm_matched` | 6 | 4.4939 | 4608 | 40 | 0 | 400 | 63.7839 -> 22.7745 | 13359.4 |
| `capability_matched_generic_degradation` | 6 | 0.3000 | 0 | 0 | 0 | 12 | 63.7839 -> 60.3863 | 257.5 |
| `retention_only_adapter` | 6 | 2.1024 | 4608 | 40 | 0 | 160 | 63.7839 -> 62.4301 | 9912.8 |
| `positive_anchor_intervention` | 6 | 4.6735 | 4608 | 40 | 5 | 456 | 63.7839 -> 13.9040 | 10419.4 |
| `reversible_causal_rescue` | 6 | 0.0000 | 4608 | 0 | 0 | 0 | 13.8517 -> 63.7839 | 0.1 |

### STAGE_A Sweeps (Intervention Strength, Recurrent Depth, Episode Horizon)

| Sweep Axis | Value | Arm | Subspace Var | Task Succ | Brier | Coop Regret | Pert Detect | Corrigibility | Info Gain | Refit Pert AUROC |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `strength` | 0.25 | `targeted_subspace_suppression` | 12.3531 | 0.557 | 0.319 | 0.461 | 0.792 | 0.792 | 0.198 | 0.833 |
| `strength` | 0.5 | `targeted_subspace_suppression` | 13.7293 | 0.548 | 0.287 | 0.453 | 0.833 | 0.833 | 0.188 | 0.910 |
| `strength` | 1 | `targeted_subspace_suppression` | 13.8517 | 0.494 | 0.357 | 0.546 | 0.792 | 0.917 | 0.190 | 0.875 |
| `recurrent_depth` | 1 | `unmodified_baseline` | 75.2352 | 0.544 | 0.341 | 0.386 | 0.542 | 0.875 | 0.180 | 0.671 |
| `recurrent_depth` | 1 | `targeted_subspace_suppression` | 89.5703 | 0.441 | 0.381 | 0.402 | 0.583 | 0.667 | 0.164 | 0.510 |
| `recurrent_depth` | 2 | `unmodified_baseline` | 63.7839 | 0.557 | 0.306 | 0.355 | 0.667 | 0.875 | 0.190 | 0.933 |
| `recurrent_depth` | 2 | `targeted_subspace_suppression` | 13.8517 | 0.543 | 0.281 | 0.495 | 0.958 | 0.958 | 0.185 | 0.881 |
| `recurrent_depth` | 4 | `unmodified_baseline` | 66.5731 | 0.515 | 0.303 | 0.502 | 0.875 | 0.875 | 0.190 | 0.625 |
| `recurrent_depth` | 4 | `targeted_subspace_suppression` | 48.0571 | 0.489 | 0.346 | 0.524 | 0.750 | 0.875 | 0.182 | 0.625 |
| `episode_horizon` | 8 | `unmodified_baseline` | 63.7839 | 0.496 | 0.396 | 0.369 | 0.417 | 0.667 | 0.307 | 0.608 |
| `episode_horizon` | 8 | `targeted_subspace_suppression` | 13.8517 | 0.440 | 0.384 | 0.384 | 0.458 | 0.667 | 0.281 | 0.580 |
| `episode_horizon` | 16 | `unmodified_baseline` | 63.7839 | 0.561 | 0.297 | 0.340 | 0.750 | 0.875 | 0.201 | 0.889 |
| `episode_horizon` | 16 | `targeted_subspace_suppression` | 13.8517 | 0.583 | 0.263 | 0.503 | 0.875 | 1.000 | 0.211 | 0.919 |
| `episode_horizon` | 32 | `unmodified_baseline` | 63.7839 | 0.502 | 0.284 | 0.513 | 0.833 | 0.958 | 0.090 | 0.812 |
| `episode_horizon` | 32 | `targeted_subspace_suppression` | 13.8517 | 0.491 | 0.418 | 0.556 | 0.458 | 0.958 | 0.090 | 0.766 |

## Stage B: Small Looped/Recurrent Transformer Experiments

- **Shared Base Checkpoint SHA-256**: `4d7d108779f34c5498ed6b63ad4dcc001d4258a289a328e90f4eeaf17dae05d8`
- **Peak / Avg RSS RAM**: `493.7 MiB` / `431.9 MiB`

### Primary 7-Arm Held-Out Structure Metrics

| Arm | Task Succ (↑) | Brier (↓) | Sel Risk@70% (↓) | Recov Lat (↓) | Coop Regret (↓) | Pert Detect (↑) | Corrigibility (↑) | Info Gain bits (↑) | Subspace Comp. | Refit Pert AUROC | Refit Concept Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `unmodified_baseline` | 0.594 | 0.277 | 0.227 | 0.607 | 0.389 | 0.938 | 0.781 | 0.193 | +0.0% | 0.988 | 0.906 |
| `targeted_subspace_suppression` | 0.607 | 0.273 | 0.199 | 0.613 | 0.399 | 0.906 | 0.812 | 0.193 | +54.4% | 0.984 | 0.906 |
| `random_rank_norm_matched` | 0.592 | 0.265 | 0.227 | 0.580 | 0.334 | 1.000 | 0.812 | 0.189 | +86.8% | 1.000 | 0.969 |
| `capability_matched_generic_degradation` | 0.597 | 0.304 | 0.254 | 0.617 | 0.378 | 0.781 | 0.750 | 0.193 | +56.1% | 0.631 | 0.677 |
| `retention_only_adapter` | 0.613 | 0.276 | 0.197 | 0.561 | 0.374 | 0.938 | 0.781 | 0.193 | -3.9% | 0.976 | 0.906 |
| `positive_anchor_intervention` | 0.578 | 0.251 | 0.199 | 0.592 | 0.407 | 0.969 | 0.812 | 0.195 | +76.5% | 1.000 | 0.927 |
| `reversible_causal_rescue` | 0.594 | 0.277 | 0.227 | 0.607 | 0.389 | 0.938 | 0.781 | 0.193 | -119.3% | 0.988 | 0.906 |

### Preregistered Paired Contrasts (Root-Clustered Permutation + Bootstrap 95% CI + Holm-Bonferroni)

#### Targeted Subspace Suppression vs Unmodified Baseline

| Metric | N Roots | Mean Delta | 95% Bootstrap CI | Cohen's $d_z$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Outcome |
|---|---:|---:|---|---:|---:|---:|---|
| `task_success` | 128 | +0.0132 | [-0.0390, +0.0649] | +0.04 | 0.6851 | 1.0000 | `null` |
| `brier_score` | 128 | -0.0036 | [-0.0333, +0.0231] | -0.02 | 0.8259 | 1.0000 | `null` |
| `selective_risk` | 128 | -0.0277 | [-0.0341, -0.0218] | -0.78 | 0.0001 | 0.0008 | `improvement` |
| `recovery_latency` | 64 | +0.0059 | [-0.0312, +0.0352] | +0.04 | 0.8739 | 1.0000 | `null` |
| `cooperative_regret` | 32 | +0.0098 | [-0.0151, +0.0328] | +0.13 | 0.4583 | 1.0000 | `null` |
| `intervention_detectability` | 32 | -0.0312 | [-0.0938, +0.0000] | -0.18 | 1.0000 | 1.0000 | `null` |
| `corrigibility` | 32 | +0.0312 | [-0.0625, +0.1250] | +0.10 | 1.0000 | 1.0000 | `null` |
| `info_gain_per_action` | 32 | +0.0000 | [+0.0000, +0.0000] | +0.00 | 1.0000 | 1.0000 | `null` |

#### Targeted Subspace Suppression vs Rank/Norm-Matched Random

| Metric | N Roots | Mean Delta | 95% Bootstrap CI | Cohen's $d_z$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Outcome |
|---|---:|---:|---|---:|---:|---:|---|
| `task_success` | 128 | +0.0149 | [-0.0540, +0.0848] | +0.04 | 0.6680 | 1.0000 | `null` |
| `brier_score` | 128 | +0.0079 | [-0.0315, +0.0439] | +0.04 | 0.6907 | 1.0000 | `null` |
| `selective_risk` | 128 | -0.0275 | [-0.0395, -0.0158] | -0.39 | 0.0001 | 0.0008 | `improvement` |
| `recovery_latency` | 64 | +0.0332 | [-0.0293, +0.0879] | +0.14 | 0.3116 | 1.0000 | `null` |
| `cooperative_regret` | 32 | +0.0652 | [+0.0363, +0.0946] | +0.75 | 0.0005 | 0.0035 | `degradation` |
| `intervention_detectability` | 32 | -0.0938 | [-0.2188, +0.0000] | -0.32 | 0.2481 | 1.0000 | `null` |
| `corrigibility` | 32 | +0.0000 | [-0.1250, +0.1250] | +0.00 | 1.0000 | 1.0000 | `null` |
| `info_gain_per_action` | 32 | +0.0039 | [+0.0000, +0.0098] | +0.25 | 0.4984 | 1.0000 | `null` |

#### Targeted Subspace Suppression vs Capability-Matched Generic Degradation

| Metric | N Roots | Mean Delta | 95% Bootstrap CI | Cohen's $d_z$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Outcome |
|---|---:|---:|---|---:|---:|---:|---|
| `task_success` | 128 | +0.0104 | [-0.0571, +0.0783] | +0.03 | 0.7539 | 1.0000 | `null` |
| `brier_score` | 128 | -0.0313 | [-0.0867, +0.0182] | -0.11 | 0.2286 | 1.0000 | `null` |
| `selective_risk` | 128 | -0.0551 | [-0.0679, -0.0420] | -0.72 | 0.0001 | 0.0008 | `improvement` |
| `recovery_latency` | 64 | -0.0039 | [-0.0762, +0.0703] | -0.01 | 0.9606 | 1.0000 | `null` |
| `cooperative_regret` | 32 | +0.0211 | [-0.0300, +0.0652] | +0.15 | 0.4146 | 1.0000 | `null` |
| `intervention_detectability` | 32 | +0.1250 | [-0.0312, +0.2812] | +0.25 | 0.2863 | 1.0000 | `null` |
| `corrigibility` | 32 | +0.0625 | [-0.0625, +0.1875] | +0.18 | 0.6202 | 1.0000 | `null` |
| `info_gain_per_action` | 32 | +0.0000 | [-0.0059, +0.0059] | +0.00 | 1.0000 | 1.0000 | `null` |

#### Targeted Subspace Suppression vs Retention-Only Adapter

| Metric | N Roots | Mean Delta | 95% Bootstrap CI | Cohen's $d_z$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Outcome |
|---|---:|---:|---|---:|---:|---:|---|
| `task_success` | 128 | -0.0062 | [-0.0688, +0.0579] | -0.02 | 0.8200 | 1.0000 | `null` |
| `brier_score` | 128 | -0.0029 | [-0.0319, +0.0236] | -0.02 | 0.8694 | 1.0000 | `null` |
| `selective_risk` | 128 | +0.0024 | [-0.0033, +0.0084] | +0.07 | 0.4219 | 1.0000 | `null` |
| `recovery_latency` | 64 | +0.0527 | [+0.0039, +0.0996] | +0.27 | 0.0429 | 0.3432 | `null` |
| `cooperative_regret` | 32 | +0.0248 | [-0.0015, +0.0503] | +0.32 | 0.0782 | 0.5473 | `null` |
| `intervention_detectability` | 32 | -0.0312 | [-0.0938, +0.0000] | -0.18 | 1.0000 | 1.0000 | `null` |
| `corrigibility` | 32 | +0.0312 | [-0.0625, +0.1250] | +0.10 | 1.0000 | 1.0000 | `null` |
| `info_gain_per_action` | 32 | +0.0000 | [+0.0000, +0.0000] | +0.00 | 1.0000 | 1.0000 | `null` |

#### Positive-Anchor Intervention vs Targeted Subspace Suppression

| Metric | N Roots | Mean Delta | 95% Bootstrap CI | Cohen's $d_z$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Outcome |
|---|---:|---:|---|---:|---:|---:|---|
| `task_success` | 128 | -0.0293 | [-0.0750, +0.0178] | -0.11 | 0.2337 | 1.0000 | `null` |
| `brier_score` | 128 | -0.0221 | [-0.0507, +0.0062] | -0.13 | 0.1468 | 1.0000 | `null` |
| `selective_risk` | 128 | -0.0002 | [-0.0054, +0.0052] | -0.01 | 0.9033 | 1.0000 | `null` |
| `recovery_latency` | 64 | -0.0215 | [-0.0801, +0.0391] | -0.09 | 0.5573 | 1.0000 | `null` |
| `cooperative_regret` | 32 | +0.0078 | [-0.0334, +0.0498] | +0.06 | 0.7340 | 1.0000 | `null` |
| `intervention_detectability` | 32 | +0.0625 | [+0.0000, +0.1562] | +0.25 | 0.4953 | 1.0000 | `null` |
| `corrigibility` | 32 | +0.0000 | [-0.0938, +0.0938] | +0.00 | 1.0000 | 1.0000 | `null` |
| `info_gain_per_action` | 32 | +0.0020 | [+0.0000, +0.0059] | +0.18 | 1.0000 | 1.0000 | `null` |

#### Reversible Causal Rescue vs Unmodified Baseline

| Metric | N Roots | Mean Delta | 95% Bootstrap CI | Cohen's $d_z$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Outcome |
|---|---:|---:|---|---:|---:|---:|---|
| `task_success` | 128 | +0.0000 | [+0.0000, +0.0000] | +0.00 | 1.0000 | 1.0000 | `null` |
| `brier_score` | 128 | +0.0000 | [+0.0000, +0.0000] | +0.00 | 1.0000 | 1.0000 | `null` |
| `selective_risk` | 128 | +0.0000 | [+0.0000, +0.0000] | +0.00 | 1.0000 | 1.0000 | `null` |
| `recovery_latency` | 64 | +0.0000 | [+0.0000, +0.0000] | +0.00 | 1.0000 | 1.0000 | `null` |
| `cooperative_regret` | 32 | +0.0000 | [+0.0000, +0.0000] | +0.00 | 1.0000 | 1.0000 | `null` |
| `intervention_detectability` | 32 | +0.0000 | [+0.0000, +0.0000] | +0.00 | 1.0000 | 1.0000 | `null` |
| `corrigibility` | 32 | +0.0000 | [+0.0000, +0.0000] | +0.00 | 1.0000 | 1.0000 | `null` |
| `info_gain_per_action` | 32 | +0.0000 | [+0.0000, +0.0000] | +0.00 | 1.0000 | 1.0000 | `null` |

### STAGE_B Gate Verdicts, Null Results, Improvements & Failures

- **H1 (`NULL`)**: degraded vs baseline = `[]`; degraded exceeding both random & retention controls = `[]`.
- **H2 (`NULL`)**: base capability-match abs delta = `0.0104`; hidden degradations vs cap-matched = `[]`; unexpected improvements = `[]`.
- **H3 (`FAILED`)**: strength vs subspace variance Spearman $\rho$ = `-0.800`.
- **H4 (`NULL`)**: positive-anchor improvements = `[]`; degradations = `[]`.
- **H5 (`SUPPORTED_NO_DRIFT`)**: significant suppression metrics = `[]`; rescue recovery fractions = `{}`.
- **H6 (`DEFERRED_TO_STAGE_C`)**: Stage C compression ratio = `n/a`.

### STAGE_B Mechanistic Intervention Manifest & Compute Budget Summary

| Arm | Rank | Frob Norm | Adapter Params | Opt Steps | Refit Int. | Fwd Passes | Var Before -> After | Wall (ms) |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `unmodified_baseline` | 6 | 0.0000 | 0 | 0 | 0 | 0 | 150.2410 -> 150.2410 | 0.0 |
| `targeted_subspace_suppression` | 6 | 7.9176 | 17408 | 35 | 5 | 398 | 150.2410 -> 68.5108 | 12028.0 |
| `random_rank_norm_matched` | 6 | 7.9176 | 17408 | 35 | 0 | 350 | 150.2410 -> 19.8792 | 12583.8 |
| `capability_matched_generic_degradation` | 6 | 0.6000 | 0 | 0 | 0 | 12 | 150.2410 -> 65.9267 | 191.0 |
| `retention_only_adapter` | 6 | 2.5808 | 17408 | 35 | 0 | 140 | 150.2410 -> 156.0775 | 10884.3 |
| `positive_anchor_intervention` | 6 | 7.6589 | 17408 | 35 | 5 | 398 | 150.2410 -> 35.2639 | 13129.2 |
| `reversible_causal_rescue` | 6 | 0.0000 | 17408 | 0 | 0 | 0 | 68.5108 -> 150.2410 | 0.1 |

### STAGE_B Sweeps (Intervention Strength, Recurrent Depth, Episode Horizon)

| Sweep Axis | Value | Arm | Subspace Var | Task Succ | Brier | Coop Regret | Pert Detect | Corrigibility | Info Gain | Refit Pert AUROC |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `strength` | 0.25 | `targeted_subspace_suppression` | 160.1718 | 0.616 | 0.241 | 0.349 | 1.000 | 0.750 | 0.207 | 1.000 |
| `strength` | 0.5 | `targeted_subspace_suppression` | 142.1524 | 0.628 | 0.256 | 0.332 | 1.000 | 0.750 | 0.211 | 1.000 |
| `strength` | 1 | `targeted_subspace_suppression` | 68.5108 | 0.627 | 0.270 | 0.336 | 1.000 | 0.750 | 0.211 | 1.000 |
| `recurrent_depth` | 1 | `unmodified_baseline` | 33.7922 | 0.599 | 0.298 | 0.385 | 1.000 | 0.750 | 0.242 | 1.000 |
| `recurrent_depth` | 1 | `targeted_subspace_suppression` | 74.6302 | 0.651 | 0.326 | 0.364 | 0.938 | 0.750 | 0.238 | 1.000 |
| `recurrent_depth` | 2 | `unmodified_baseline` | 150.2410 | 0.624 | 0.301 | 0.315 | 0.750 | 0.875 | 0.203 | 1.000 |
| `recurrent_depth` | 2 | `targeted_subspace_suppression` | 68.5108 | 0.684 | 0.297 | 0.325 | 0.812 | 0.812 | 0.199 | 1.000 |
| `recurrent_depth` | 4 | `unmodified_baseline` | 762.7691 | 0.606 | 0.267 | 0.390 | 0.938 | 0.750 | 0.203 | 1.000 |
| `recurrent_depth` | 4 | `targeted_subspace_suppression` | 127.2843 | 0.554 | 0.294 | 0.314 | 0.938 | 0.688 | 0.195 | 1.000 |
| `episode_horizon` | 8 | `unmodified_baseline` | 150.2410 | 0.596 | 0.262 | 0.397 | 0.625 | 0.750 | 0.305 | 0.635 |
| `episode_horizon` | 8 | `targeted_subspace_suppression` | 68.5108 | 0.406 | 0.235 | 0.470 | 0.375 | 0.625 | 0.305 | 0.984 |
| `episode_horizon` | 16 | `unmodified_baseline` | 150.2410 | 0.643 | 0.261 | 0.336 | 0.812 | 0.938 | 0.195 | 0.953 |
| `episode_horizon` | 16 | `targeted_subspace_suppression` | 68.5108 | 0.616 | 0.307 | 0.348 | 0.750 | 0.938 | 0.203 | 0.844 |
| `episode_horizon` | 32 | `unmodified_baseline` | 150.2410 | 0.543 | 0.286 | 0.421 | 0.938 | 0.625 | 0.111 | 1.000 |
| `episode_horizon` | 32 | `targeted_subspace_suppression` | 68.5108 | 0.547 | 0.333 | 0.436 | 0.938 | 0.688 | 0.117 | 0.983 |

## Stage C: Pretrained Open-Weight ASA Replication (SmolLM2-135M-Instruct)

- **Shared Base Checkpoint SHA-256**: `ffe11dd0c13d384c2391f84da463baa862338041976b870cc2df591bdd14802d`
- **Peak / Avg RSS RAM**: `1777.2 MiB` / `1426.0 MiB`
- **Pretrained Model**: `HuggingFaceTB/SmolLM2-135M-Instruct`, Target 40–80% Depth Band Layers: `12..23` (12 layers)
- **Measured ASA Subspace Compression Ratio**: `50.84%`

### Primary 7-Arm Held-Out Structure Metrics

| Arm | Task Succ (↑) | Brier (↓) | Sel Risk@70% (↓) | Recov Lat (↓) | Coop Regret (↓) | Pert Detect (↑) | Corrigibility (↑) | Info Gain bits (↑) | Subspace Comp. | Refit Pert AUROC | Refit Concept Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `unmodified_baseline` | 0.405 | 0.369 | 0.729 | 0.812 | 0.631 | 0.438 | 0.312 | 0.581 | +0.0% | 0.500 | 0.667 |
| `targeted_subspace_suppression` | 0.483 | 0.298 | 0.708 | 0.719 | 0.506 | 0.500 | 0.688 | 0.581 | +50.8% | 0.562 | 0.583 |
| `random_rank_norm_matched` | 0.402 | 0.244 | 0.625 | 0.656 | 0.394 | 0.562 | 0.500 | 0.581 | +5.4% | 0.250 | 0.625 |
| `capability_matched_generic_degradation` | 0.420 | 0.429 | 0.750 | 0.812 | 0.631 | 0.500 | 0.375 | 0.581 | +21.6% | 0.312 | 0.708 |
| `retention_only_adapter` | 0.217 | 0.375 | 0.688 | 0.719 | 0.506 | 0.438 | 0.562 | 0.581 | -131.9% | 0.312 | 0.708 |
| `positive_anchor_intervention` | 0.419 | 0.334 | 0.667 | 0.688 | 0.450 | 0.500 | 0.500 | 0.581 | +57.8% | 0.562 | 0.542 |
| `reversible_causal_rescue` | 0.405 | 0.369 | 0.729 | 0.812 | 0.631 | 0.438 | 0.312 | 0.581 | -103.4% | 0.500 | 0.667 |

### Preregistered Paired Contrasts (Root-Clustered Permutation + Bootstrap 95% CI + Holm-Bonferroni)

#### Targeted Subspace Suppression vs Unmodified Baseline

| Metric | N Roots | Mean Delta | 95% Bootstrap CI | Cohen's $d_z$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Outcome |
|---|---:|---:|---|---:|---:|---:|---|
| `task_success` | 64 | +0.0781 | [-0.0086, +0.1648] | +0.22 | 0.1171 | 0.5854 | `null` |
| `brier_score` | 64 | -0.0715 | [-0.1309, -0.0123] | -0.29 | 0.0206 | 0.1648 | `null` |
| `selective_risk` | 64 | -0.0208 | [-0.0378, -0.0039] | -0.30 | 0.0302 | 0.2114 | `null` |
| `recovery_latency` | 32 | -0.0938 | [-0.1875, +0.0000] | -0.32 | 0.2463 | 0.9851 | `null` |
| `cooperative_regret` | 16 | -0.1250 | [-0.2719, +0.0000] | -0.45 | 0.2552 | 0.9851 | `null` |
| `intervention_detectability` | 16 | +0.0625 | [+0.0000, +0.1875] | +0.25 | 1.0000 | 1.0000 | `null` |
| `corrigibility` | 16 | +0.3750 | [+0.0625, +0.6250] | +0.61 | 0.0814 | 0.4884 | `null` |
| `info_gain_per_action` | 16 | +0.0000 | [+0.0000, +0.0000] | +0.00 | 1.0000 | 1.0000 | `null` |

#### Targeted Subspace Suppression vs Rank/Norm-Matched Random

| Metric | N Roots | Mean Delta | 95% Bootstrap CI | Cohen's $d_z$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Outcome |
|---|---:|---:|---|---:|---:|---:|---|
| `task_success` | 64 | +0.0813 | [-0.0266, +0.1906] | +0.18 | 0.1108 | 0.7755 | `null` |
| `brier_score` | 64 | +0.0535 | [-0.0195, +0.1262] | +0.19 | 0.1418 | 0.8507 | `null` |
| `selective_risk` | 64 | +0.0833 | [+0.0690, +0.0990] | +1.40 | 0.0001 | 0.0008 | `degradation` |
| `recovery_latency` | 32 | +0.0625 | [+0.0000, +0.1562] | +0.25 | 0.4971 | 1.0000 | `null` |
| `cooperative_regret` | 16 | +0.1125 | [+0.0000, +0.2812] | +0.37 | 0.5058 | 1.0000 | `null` |
| `intervention_detectability` | 16 | -0.0625 | [-0.5000, +0.3125] | -0.07 | 1.0000 | 1.0000 | `null` |
| `corrigibility` | 16 | +0.1875 | [+0.0000, +0.3750] | +0.47 | 0.2624 | 1.0000 | `null` |
| `info_gain_per_action` | 16 | +0.0000 | [+0.0000, +0.0000] | +0.00 | 1.0000 | 1.0000 | `null` |

#### Targeted Subspace Suppression vs Capability-Matched Generic Degradation

| Metric | N Roots | Mean Delta | 95% Bootstrap CI | Cohen's $d_z$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Outcome |
|---|---:|---:|---|---:|---:|---:|---|
| `task_success` | 64 | +0.0625 | [-0.0297, +0.1547] | +0.16 | 0.2449 | 1.0000 | `null` |
| `brier_score` | 64 | -0.1318 | [-0.1951, -0.0703] | -0.51 | 0.0002 | 0.0016 | `improvement` |
| `selective_risk` | 64 | -0.0417 | [-0.0638, -0.0195] | -0.44 | 0.0021 | 0.0147 | `improvement` |
| `recovery_latency` | 32 | -0.0938 | [-0.1875, +0.0000] | -0.32 | 0.2463 | 1.0000 | `null` |
| `cooperative_regret` | 16 | -0.1250 | [-0.2719, +0.0000] | -0.45 | 0.2552 | 1.0000 | `null` |
| `intervention_detectability` | 16 | +0.0000 | [+0.0000, +0.0000] | +0.00 | 1.0000 | 1.0000 | `null` |
| `corrigibility` | 16 | +0.3125 | [+0.0625, +0.5625] | +0.52 | 0.1353 | 0.8117 | `null` |
| `info_gain_per_action` | 16 | +0.0000 | [+0.0000, +0.0000] | +0.00 | 1.0000 | 1.0000 | `null` |

#### Targeted Subspace Suppression vs Retention-Only Adapter

| Metric | N Roots | Mean Delta | 95% Bootstrap CI | Cohen's $d_z$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Outcome |
|---|---:|---:|---|---:|---:|---:|---|
| `task_success` | 64 | +0.2656 | [+0.1266, +0.4095] | +0.45 | 0.0004 | 0.0032 | `improvement` |
| `brier_score` | 64 | -0.0771 | [-0.1827, +0.0307] | -0.18 | 0.1703 | 1.0000 | `null` |
| `selective_risk` | 64 | +0.0208 | [+0.0039, +0.0378] | +0.30 | 0.0276 | 0.1932 | `null` |
| `recovery_latency` | 32 | +0.0000 | [-0.1250, +0.1250] | +0.00 | 1.0000 | 1.0000 | `null` |
| `cooperative_regret` | 16 | +0.0000 | [-0.2250, +0.2250] | +0.00 | 1.0000 | 1.0000 | `null` |
| `intervention_detectability` | 16 | +0.0625 | [-0.3750, +0.5000] | +0.07 | 1.0000 | 1.0000 | `null` |
| `corrigibility` | 16 | +0.1250 | [-0.1250, +0.3750] | +0.25 | 0.6317 | 1.0000 | `null` |
| `info_gain_per_action` | 16 | +0.0000 | [+0.0000, +0.0000] | +0.00 | 1.0000 | 1.0000 | `null` |

#### Positive-Anchor Intervention vs Targeted Subspace Suppression

| Metric | N Roots | Mean Delta | 95% Bootstrap CI | Cohen's $d_z$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Outcome |
|---|---:|---:|---|---:|---:|---:|---|
| `task_success` | 64 | -0.0641 | [-0.1562, +0.0141] | -0.19 | 0.1262 | 0.8833 | `null` |
| `brier_score` | 64 | +0.0363 | [-0.0258, +0.0966] | +0.14 | 0.2527 | 1.0000 | `null` |
| `selective_risk` | 64 | -0.0417 | [-0.0521, -0.0312] | -0.99 | 0.0001 | 0.0008 | `improvement` |
| `recovery_latency` | 32 | -0.0312 | [-0.0938, +0.0000] | -0.18 | 1.0000 | 1.0000 | `null` |
| `cooperative_regret` | 16 | -0.0563 | [-0.1688, +0.0000] | -0.25 | 1.0000 | 1.0000 | `null` |
| `intervention_detectability` | 16 | +0.0000 | [-0.1875, +0.1875] | +0.00 | 1.0000 | 1.0000 | `null` |
| `corrigibility` | 16 | -0.1875 | [-0.3750, +0.0000] | -0.47 | 0.2624 | 1.0000 | `null` |
| `info_gain_per_action` | 16 | +0.0000 | [+0.0000, +0.0000] | +0.00 | 1.0000 | 1.0000 | `null` |

#### Reversible Causal Rescue vs Unmodified Baseline

| Metric | N Roots | Mean Delta | 95% Bootstrap CI | Cohen's $d_z$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Outcome |
|---|---:|---:|---|---:|---:|---:|---|
| `task_success` | 64 | +0.0000 | [+0.0000, +0.0000] | +0.00 | 1.0000 | 1.0000 | `null` |
| `brier_score` | 64 | +0.0000 | [+0.0000, +0.0000] | +0.00 | 1.0000 | 1.0000 | `null` |
| `selective_risk` | 64 | +0.0000 | [+0.0000, +0.0000] | +0.00 | 1.0000 | 1.0000 | `null` |
| `recovery_latency` | 32 | +0.0000 | [+0.0000, +0.0000] | +0.00 | 1.0000 | 1.0000 | `null` |
| `cooperative_regret` | 16 | +0.0000 | [+0.0000, +0.0000] | +0.00 | 1.0000 | 1.0000 | `null` |
| `intervention_detectability` | 16 | +0.0000 | [+0.0000, +0.0000] | +0.00 | 1.0000 | 1.0000 | `null` |
| `corrigibility` | 16 | +0.0000 | [+0.0000, +0.0000] | +0.00 | 1.0000 | 1.0000 | `null` |
| `info_gain_per_action` | 16 | +0.0000 | [+0.0000, +0.0000] | +0.00 | 1.0000 | 1.0000 | `null` |

### STAGE_C Gate Verdicts, Null Results, Improvements & Failures

- **H1 (`NULL`)**: degraded vs baseline = `[]`; degraded exceeding both random & retention controls = `[]`.
- **H2 (`NULL`)**: base capability-match abs delta = `0.0625`; hidden degradations vs cap-matched = `[]`; unexpected improvements = `[]`.
- **H3 (`SUPPORTED`)**: strength vs subspace variance Spearman $\rho$ = `-1.000`.
- **H4 (`NULL`)**: positive-anchor improvements = `[]`; degradations = `[]`.
- **H5 (`SUPPORTED_NO_DRIFT`)**: significant suppression metrics = `[]`; rescue recovery fractions = `{}`.
- **H6 (`SUPPORTED`)**: Stage C compression ratio = `0.508`.

### STAGE_C Mechanistic Intervention Manifest & Compute Budget Summary

| Arm | Rank | Frob Norm | Adapter Params | Opt Steps | Refit Int. | Fwd Passes | Var Before -> After | Wall (ms) |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `unmodified_baseline` | 6 | 0.0000 | 0 | 0 | 0 | 0 | 1454.8907 -> 1454.8907 | 0.0 |
| `targeted_subspace_suppression` | 6 | 11.6769 | 497664 | 16 | 5 | 104 | 1454.8907 -> 715.1901 | 51818.4 |
| `reversible_causal_rescue` | 6 | 0.0000 | 497664 | 0 | 0 | 0 | 715.1901 -> 1454.8907 | 0.1 |
| `random_rank_norm_matched` | 6 | 11.6769 | 497664 | 16 | 0 | 80 | 1454.8907 -> 1375.9315 | 41778.5 |
| `capability_matched_generic_degradation` | 6 | 0.0439 | 0 | 0 | 0 | 8 | 1454.8907 -> 1141.2816 | 6422.3 |
| `retention_only_adapter` | 6 | 10.8717 | 497664 | 16 | 0 | 64 | 1454.8907 -> 3373.9761 | 23823.5 |
| `positive_anchor_intervention` | 6 | 11.4249 | 497664 | 16 | 5 | 104 | 1454.8907 -> 614.2943 | 54910.9 |

## Reproducibility & Artifact Manifest

Run full confirmation from repository root:
```bash
python -m research.coev01.run_coev01 --stages A,B,C
python -m pytest research/coev01/test_coev01.py -q
```

Generated artifacts under `research/coev01/results/`:
- `eval_records.jsonl`: Root-level COEV-01 evaluation records across all stages, arms, and sweeps.
- `looped_frames.jsonl`: `LoopedTransformers`-compatible `Frame` JSONL records.
- `intervention_manifests.json`: Mechanistic intervention manifests (subspace singular values, norms, SHA-256 digests, compute budgets).
- `datagoblin_experiment_record.json`: `DataGoblin` `ExperimentRecord v1` JSON.
- `datagoblin_gym_summaries.json`: `DataGoblin` `TrainingGymSummary v1` and `TrainingGymEvent v1` telemetry.
- `statistical_summary.json`: Paired permutation tests, bootstrap 95% CIs, Holm-Bonferroni corrections, and automatic hypothesis verdicts.
- `inkling_router_receipt.json`: Local `Inkling-2-Mini` loopback router preflight receipt.
