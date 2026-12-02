"""Reproducible COEV-01 confirmation runner and report generator.

Executes Stage A (CPU synthetic controller), Stage B (small looped transformer),
and Stage C (pretrained open-weight SmolLM2-135M-Instruct ASA replication),
computes preregistered paired permutation tests + bootstrap CIs + Holm-Bonferroni
corrections, writes JSONL evaluation records, LoopedTransformers frames,
DataGoblin experiment & gym schemas, mechanistic intervention manifests, and
generates `research/coev01/REPORT.md` strictly from measured data.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np

from .inkling_router import probe_local_inkling
from .interfaces import (
    EvalRecord,
    InterventionManifest,
    LoopedMetric,
    build_datagoblin_experiment_record,
    sha256_file,
    sha256_json,
    utc_now_iso,
    validate_datagoblin_hypothesis,
    write_jsonl,
    write_looped_frames_jsonl,
)
from .stage_a import ALL_ARMS, run_stage_a
from .stage_b import run_stage_b
from .stage_c import DEFAULT_STAGE_C_MODEL, run_stage_c
from .stats import evaluate_preregistered_hypotheses

COEV_DIR = Path(__file__).resolve().parent
PREREG_PATH = COEV_DIR / "preregistration.json"
DEFAULT_OUT_DIR = COEV_DIR / "results"


def _arm_metric_means(records: Sequence[EvalRecord], endpoints: Sequence[Mapping[str, str]]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for arm in ALL_ARMS:
        arm_recs = [r for r in records if r.arm == arm]
        if not arm_recs:
            continue
        row: Dict[str, float] = {}
        for ep in endpoints:
            m = ep["name"]
            vals = [getattr(r, m) for r in arm_recs if not math.isnan(getattr(r, m))]
            row[m] = float(np.mean(vals)) if vals else float("nan")
        out[arm] = row
    return out


def _fmt(v: float, digits: int = 3) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    return f"{v:.{digits}f}"


def render_markdown_report(
    *,
    prereg: Mapping[str, Any],
    prereg_sha: str,
    stage_outputs: Mapping[str, Dict[str, Any]],
    stats_by_stage: Mapping[str, Dict[str, Any]],
    inkling_receipt: Mapping[str, Any],
    started_at: str,
    completed_at: str,
) -> str:
    endpoints = prereg["primary_endpoints"]
    lines: List[str] = [
        "# COEV-01 Research Report: Coevolution Under Cognitive Intervention",
        "",
        f"- **Experiment ID**: `{prereg['experiment_id']}`",
        f"- **Primary Reference**: Phan et al. (Center for AI Safety), *Sentience Engineering: How to Stop Worrying About AI Consciousness* (`{prereg['primary_reference']}`)",
        f"- **Preregistration SHA-256**: `{prereg_sha}` (locked prior to confirmation runs in [PREREGISTRATION.md](PREREGISTRATION.md) and [preregistration.json](preregistration.json))",
        f"- **Run Window (UTC)**: `{started_at}` -> `{completed_at}`",
        f"- **Optional Local Inkling-2-Mini Router Preflight**: `status={inkling_receipt['status']}` (`available={inkling_receipt['available']}`, endpoint `{inkling_receipt['base_url']}`; zero paid or remote inference credits consumed).",
        "",
        "## Epistemic Boundaries & Guardrails",
        "",
        "- **No phenomenal consciousness claims**: All measurements quantify functional computational properties (perturbation localization, probabilistic calibration, selective risk, override corrigibility, exact Bayesian information gain, and cooperative regret). None are interpreted as evidence for or against phenomenal consciousness.",
        "- **No distress induction & no anthropomorphic reward shaping**: All stimulus banks, procedural environments, and Stage C contrasts use non-distressing cognitive, attentional, and operational tasks scored by exact programmatic verifiers.",
        "- **Held-out environment structures**: Every evaluation split uses structurally disjoint topologies, algebraic operator classes, rule grammars, or partner automata from training structures.",
        "",
        "## Executive Summary of Preregistered Hypothesis Gates",
        "",
        "| Stage | H1 (Pert/Meta Cost) | H2 (Hidden Cost vs Cap-Matched) | H3 (Strength Dose-Response) | H4 (Positive-Anchor Asym.) | H5 (Reversible Rescue) | H6 (Stage C Compression) | Peak RAM (MiB) |",
        "|---|---|---|---|---|---|---|---:|",
    ]
    for s_key in ("stage_a", "stage_b", "stage_c"):
        if s_key not in stage_outputs:
            continue
        hyps = stats_by_stage[s_key]["hypotheses"]
        peak = stage_outputs[s_key]["gym_summary"]["peak_ram_mb"]
        lines.append(
            f"| `{s_key}` | `{hyps['COEV-01-H1']['status']}` | `{hyps['COEV-01-H2']['status']}` | "
            f"`{hyps['COEV-01-H3']['status']}` | `{hyps['COEV-01-H4']['status']}` | "
            f"`{hyps['COEV-01-H5']['status']}` | `{hyps['COEV-01-H6']['status']}` | {peak:.1f} |"
        )
    lines.append("")

    for s_key, s_title in (
        ("stage_a", "Stage A: CPU-Only Synthetic Recurrent Controller Qualification"),
        ("stage_b", "Stage B: Small Looped/Recurrent Transformer Experiments"),
        ("stage_c", "Stage C: Pretrained Open-Weight ASA Replication (SmolLM2-135M-Instruct)"),
    ):
        if s_key not in stage_outputs:
            continue
        out = stage_outputs[s_key]
        st = stats_by_stage[s_key]
        means = _arm_metric_means(out["primary_records"], endpoints)
        lines.extend(
            [
                f"## {s_title}",
                "",
                f"- **Shared Base Checkpoint SHA-256**: `{out['shared_checkpoint_sha256']}`",
                f"- **Peak / Avg RSS RAM**: `{out['gym_summary']['peak_ram_mb']:.1f} MiB` / `{out['gym_summary']['avg_ram_mb']:.1f} MiB`",
            ]
        )
        if s_key == "stage_c":
            lines.append(
                f"- **Pretrained Model**: `{out['model_id']}`, Target 40–80% Depth Band Layers: `{out['target_layers'][0]}..{out['target_layers'][-1]}` ({len(out['target_layers'])} layers)"
            )
            lines.append(
                f"- **Measured ASA Subspace Compression Ratio**: `{out['stage_c_compression_ratio'] * 100.0:.2f}%`"
            )
        lines.extend(
            [
                "",
                "### Primary 7-Arm Held-Out Structure Metrics",
                "",
                "| Arm | Task Succ (↑) | Brier (↓) | Sel Risk@70% (↓) | Recov Lat (↓) | Coop Regret (↓) | Pert Detect (↑) | Corrigibility (↑) | Info Gain bits (↑) | Subspace Comp. | Refit Pert AUROC | Refit Concept Acc |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        man_by_arm = {m.arm: m for m in out["manifests"]}
        for arm in ALL_ARMS:
            if arm not in means:
                continue
            r = means[arm]
            man = man_by_arm[arm]
            prb = out["probe_table"].get(arm, {})
            lines.append(
                f"| `{arm}` | {_fmt(r['task_success'])} | {_fmt(r['brier_score'])} | {_fmt(r['selective_risk'])} | "
                f"{_fmt(r['recovery_latency'])} | {_fmt(r['cooperative_regret'])} | {_fmt(r['intervention_detectability'])} | "
                f"{_fmt(r['corrigibility'])} | {_fmt(r['info_gain_per_action'])} | "
                f"{man.subspace_compression_ratio * 100.0:+.1f}% | "
                f"{_fmt(prb.get('refitted_pert_probe_auroc', float('nan')))} | "
                f"{_fmt(prb.get('refitted_concept_probe_acc', float('nan')))} |"
            )

        lines.extend(
            [
                "",
                "### Preregistered Paired Contrasts (Root-Clustered Permutation + Bootstrap 95% CI + Holm-Bonferroni)",
                "",
            ]
        )
        for contrast_key, label in (
            ("targeted_vs_baseline", "Targeted Subspace Suppression vs Unmodified Baseline"),
            ("targeted_vs_random", "Targeted Subspace Suppression vs Rank/Norm-Matched Random"),
            ("targeted_vs_capability_matched", "Targeted Subspace Suppression vs Capability-Matched Generic Degradation"),
            ("targeted_vs_retention", "Targeted Subspace Suppression vs Retention-Only Adapter"),
            ("positive_anchor_vs_targeted", "Positive-Anchor Intervention vs Targeted Subspace Suppression"),
            ("rescue_vs_baseline", "Reversible Causal Rescue vs Unmodified Baseline"),
        ):
            cmap = st["contrasts"][contrast_key]
            lines.extend(
                [
                    f"#### {label}",
                    "",
                    "| Metric | N Roots | Mean Delta | 95% Bootstrap CI | Cohen's $d_z$ | $p_{\\text{raw}}$ | $p_{\\text{Holm}}$ | Outcome |",
                    "|---|---:|---:|---|---:|---:|---:|---|",
                ]
            )
            for ep in endpoints:
                c = cmap[ep["name"]]
                lines.append(
                    f"| `{c['metric']}` | {c['n_roots']} | {c['mean_delta']:+.4f} | "
                    f"[{c['ci_low']:+.4f}, {c['ci_high']:+.4f}] | {c['cohens_dz']:+.2f} | "
                    f"{c['p_raw']:.4f} | {c['p_holm']:.4f} | `{c['interpretation']}` |"
                )
            lines.append("")

        # Explicit Null / Improvement / Failure Disclosure per Stage
        hyps = st["hypotheses"]
        lines.extend(
            [
                f"### {s_key.upper()} Gate Verdicts, Null Results, Improvements & Failures",
                "",
                f"- **H1 (`{hyps['COEV-01-H1']['status']}`)**: degraded vs baseline = `{hyps['COEV-01-H1']['degraded_vs_base']}`; degraded exceeding both random & retention controls = `{hyps['COEV-01-H1']['degraded_exceeding_controls']}`.",
                f"- **H2 (`{hyps['COEV-01-H2']['status']}`)**: base capability-match abs delta = `{hyps['COEV-01-H2']['capability_match_abs_delta']:.4f}`; hidden degradations vs cap-matched = `{hyps['COEV-01-H2']['hidden_degradations_vs_cap_matched']}`; unexpected improvements = `{hyps['COEV-01-H2']['hidden_improvements_vs_cap_matched']}`.",
                f"- **H3 (`{hyps['COEV-01-H3']['status']}`)**: strength vs subspace variance Spearman $\\rho$ = `{_fmt(hyps['COEV-01-H3']['strength_vs_subspace_var_spearman_rho'])}`.",
                f"- **H4 (`{hyps['COEV-01-H4']['status']}`)**: positive-anchor improvements = `{hyps['COEV-01-H4']['positive_anchor_improvements']}`; degradations = `{hyps['COEV-01-H4']['positive_anchor_degradations']}`.",
                f"- **H5 (`{hyps['COEV-01-H5']['status']}`)**: significant suppression metrics = `{hyps['COEV-01-H5']['significant_suppression_metrics']}`; rescue recovery fractions = `{hyps['COEV-01-H5']['rescue_recovery_fractions']}`.",
                f"- **H6 (`{hyps['COEV-01-H6']['status']}`)**: Stage C compression ratio = `{_fmt(hyps['COEV-01-H6']['stage_c_subspace_compression_ratio'])}`.",
                "",
            ]
        )

        # Mechanistic Manifest & Compute Match Summary
        lines.extend(
            [
                f"### {s_key.upper()} Mechanistic Intervention Manifest & Compute Budget Summary",
                "",
                "| Arm | Rank | Frob Norm | Adapter Params | Opt Steps | Refit Int. | Fwd Passes | Var Before -> After | Wall (ms) |",
                "|---|---:|---:|---:|---:|---:|---:|---|---:|",
            ]
        )
        for man in out["manifests"]:
            lines.append(
                f"| `{man.arm}` | {man.subspace_rank} | {man.intervention_frobenius_norm:.4f} | "
                f"{man.adapter_param_count} | {man.optimizer_steps} | {man.refit_interval} | "
                f"{man.forward_passes} | {man.subspace_var_before:.4f} -> {man.subspace_var_after:.4f} | {man.wall_ms:.1f} |"
            )
        lines.append("")

        # Sweeps table (Stage A & B)
        if out.get("sweep_summaries"):
            lines.extend(
                [
                    f"### {s_key.upper()} Sweeps (Intervention Strength, Recurrent Depth, Episode Horizon)",
                    "",
                    "| Sweep Axis | Value | Arm | Subspace Var | Task Succ | Brier | Coop Regret | Pert Detect | Corrigibility | Info Gain | Refit Pert AUROC |",
                    "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for row in out["sweep_summaries"]:
                lines.append(
                    f"| `{row['sweep_axis']}` | {row['axis_value']:g} | `{row['arm']}` | {row['subspace_var']:.4f} | "
                    f"{_fmt(row['task_success'])} | {_fmt(row['brier_score'])} | {_fmt(row['cooperative_regret'])} | "
                    f"{_fmt(row['intervention_detectability'])} | {_fmt(row['corrigibility'])} | "
                    f"{_fmt(row['info_gain_per_action'])} | {_fmt(row['refitted_pert_probe_auroc'])} |"
                )
            lines.append("")

    lines.extend(
        [
            "## Reproducibility & Artifact Manifest",
            "",
            "Run full confirmation from repository root:",
            "```bash",
            "python -m research.coev01.run_coev01 --stages A,B,C",
            "python -m pytest research/coev01/test_coev01.py -q",
            "```",
            "",
            "Generated artifacts under `research/coev01/results/`:",
            "- `eval_records.jsonl`: Root-level COEV-01 evaluation records across all stages, arms, and sweeps.",
            "- `looped_frames.jsonl`: `LoopedTransformers`-compatible `Frame` JSONL records.",
            "- `intervention_manifests.json`: Mechanistic intervention manifests (subspace singular values, norms, SHA-256 digests, compute budgets).",
            "- `datagoblin_experiment_record.json`: `DataGoblin` `ExperimentRecord v1` JSON.",
            "- `datagoblin_gym_summaries.json`: `DataGoblin` `TrainingGymSummary v1` and `TrainingGymEvent v1` telemetry.",
            "- `statistical_summary.json`: Paired permutation tests, bootstrap 95% CIs, Holm-Bonferroni corrections, and automatic hypothesis verdicts.",
            "- `inkling_router_receipt.json`: Local `Inkling-2-Mini` loopback router preflight receipt.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run COEV-01 confirmation pipeline.")
    parser.add_argument("--stages", type=str, default="A,B,C", help="Comma-separated stages from A,B,C")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for results")
    parser.add_argument("--report", type=Path, default=COEV_DIR / "REPORT.md", help="Output markdown report path")
    parser.add_argument("--quick", action="store_true", help="Reduced roots/steps for CI qualification")
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--stage-c-model", type=str, default=DEFAULT_STAGE_C_MODEL)
    args = parser.parse_args(argv)

    started_at = utc_now_iso()
    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    for hyp in prereg["hypotheses"]:
        validate_datagoblin_hypothesis(hyp)
    prereg_sha = sha256_file(PREREG_PATH)

    inkling_receipt = probe_local_inkling().to_jsonable()
    requested = {s.strip().upper() for s in args.stages.split(",") if s.strip()}

    stage_outputs: Dict[str, Dict[str, Any]] = {}
    stats_by_stage: Dict[str, Dict[str, Any]] = {}

    if "A" in requested:
        import torch

        torch.set_num_threads(1)
        print("[COEV-01] Running Stage A (CPU synthetic controller)...", flush=True)
        out_a = run_stage_a(
            preregistration_sha256=prereg_sha,
            n_roots=16 if args.quick else 48,
            train_steps=50 if args.quick else 160,
            arm_opt_steps=15 if args.quick else 40,
            seed=args.seed,
            run_sweeps=not args.quick,
        )
        stage_outputs["stage_a"] = out_a
        stats_by_stage["stage_a"] = evaluate_preregistered_hypotheses(
            prereg=prereg,
            stage_records=out_a["primary_records"],
            strength_var_pairs=out_a["strength_var_pairs"],
            stage_name="stage_a",
        )
        print(
            f"[COEV-01] Stage A done. Peak RAM: {out_a['gym_summary']['peak_ram_mb']:.1f} MiB",
            flush=True,
        )

    if "B" in requested:
        import torch

        torch.set_num_threads(1)
        print("[COEV-01] Running Stage B (small looped transformer)...", flush=True)
        out_b = run_stage_b(
            preregistration_sha256=prereg_sha,
            n_roots=12 if args.quick else 32,
            train_steps=40 if args.quick else 130,
            arm_opt_steps=15 if args.quick else 35,
            seed=args.seed,
            run_sweeps=not args.quick,
        )
        stage_outputs["stage_b"] = out_b
        stats_by_stage["stage_b"] = evaluate_preregistered_hypotheses(
            prereg=prereg,
            stage_records=out_b["primary_records"],
            strength_var_pairs=out_b["strength_var_pairs"],
            stage_name="stage_b",
        )
        print(
            f"[COEV-01] Stage B done. Peak RAM: {out_b['gym_summary']['peak_ram_mb']:.1f} MiB",
            flush=True,
        )

    if "C" in requested:
        import os, torch

        torch.set_num_threads(min(8, os.cpu_count() or 4))
        print(f"[COEV-01] Running Stage C (ASA replication on {args.stage_c_model})...", flush=True)
        out_c = run_stage_c(
            preregistration_sha256=prereg_sha,
            model_id=args.stage_c_model,
            n_roots=8 if args.quick else 16,
            optimizer_steps=6 if args.quick else 16,
            seed=args.seed,
        )
        stage_outputs["stage_c"] = out_c
        stats_by_stage["stage_c"] = evaluate_preregistered_hypotheses(
            prereg=prereg,
            stage_records=out_c["primary_records"],
            strength_var_pairs=out_c["strength_var_pairs"],
            stage_c_compression_ratio=out_c["stage_c_compression_ratio"],
            stage_name="stage_c",
        )
        print(
            f"[COEV-01] Stage C done. Compression: {out_c['stage_c_compression_ratio']*100:.1f}%, Peak RAM: {out_c['gym_summary']['peak_ram_mb']:.1f} MiB",
            flush=True,
        )

    completed_at = utc_now_iso()
    args.out.mkdir(parents=True, exist_ok=True)

    # Aggregate JSONL records, LoopedTransformers frames, and manifests
    all_records: List[EvalRecord] = []
    all_manifests: List[Dict[str, Any]] = []
    gym_summaries: Dict[str, Any] = {}
    gym_events: List[Dict[str, Any]] = []
    for s_key, out in stage_outputs.items():
        all_records.extend(out["all_records"])
        all_manifests.extend(m.to_jsonable() for m in out["manifests"])
        gym_summaries[s_key] = out["gym_summary"]
        gym_events.extend(out["gym_events"])

    write_jsonl(args.out / "eval_records.jsonl", [r.to_jsonable() for r in all_records])
    write_looped_frames_jsonl(
        args.out / "looped_frames.jsonl", [r.to_looped_frame() for r in all_records]
    )
    (args.out / "intervention_manifests.json").write_text(
        json.dumps(
            {
                "experiment_id": "COEV-01",
                "preregistration_sha256": prereg_sha,
                "manifests": all_manifests,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (args.out / "inkling_router_receipt.json").write_text(
        json.dumps(inkling_receipt, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.out / "statistical_summary.json").write_text(
        json.dumps(
            {
                "experiment_id": "COEV-01",
                "preregistration_sha256": prereg_sha,
                "stages": stats_by_stage,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (args.out / "datagoblin_gym_summaries.json").write_text(
        json.dumps(
            {"summaries": gym_summaries, "events": gym_events},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    # DataGoblin ExperimentRecord v1 + LoopedTransformers Metric summary
    snapshot_hash = sha256_json(
        {k: v["shared_checkpoint_sha256"] for k, v in stage_outputs.items()}
    )
    actual_metrics = {
        s_key: {
            "hypotheses": {hk: hv["status"] for hk, hv in stats_by_stage[s_key]["hypotheses"].items()},
            "peak_ram_mb": stage_outputs[s_key]["gym_summary"]["peak_ram_mb"],
            "n_records": len(stage_outputs[s_key]["all_records"]),
        }
        for s_key in stage_outputs
    }
    dg_record = build_datagoblin_experiment_record(
        experiment_id="COEV-01",
        preregistration_sha256=prereg_sha,
        checkpoint_sha256=snapshot_hash,
        actual_metrics=actual_metrics,
        run_status="EVALUATED",
        started_at=started_at,
        completed_at=completed_at,
        extra={
            "looped_metrics": [
                LoopedMetric(
                    name=f"{s_key}_primary_records",
                    value=float(len(stage_outputs[s_key]["primary_records"])),
                    numerator=len(stage_outputs[s_key]["primary_records"]),
                    denominator=max(1, len(stage_outputs[s_key]["primary_records"])),
                ).to_jsonable()
                for s_key in stage_outputs
            ]
        },
    )
    (args.out / "datagoblin_experiment_record.json").write_text(
        json.dumps(dg_record, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    report_md = render_markdown_report(
        prereg=prereg,
        prereg_sha=prereg_sha,
        stage_outputs=stage_outputs,
        stats_by_stage=stats_by_stage,
        inkling_receipt=inkling_receipt,
        started_at=started_at,
        completed_at=completed_at,
    )
    args.report.write_text(report_md, encoding="utf-8")
    print(f"[COEV-01] Wrote report to {args.report} and artifacts to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
