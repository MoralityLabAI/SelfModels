"""CPU reference runs, reproducible data exports, and opt-in model evaluation."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction as F
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

from .baselines import (
    coupled_context_differences, decisions, expected_values, optimal_policies,
    outcome_table, robust_certificates,
)
from .dataset import (
    answer_target, build_dataset, canonical_hash, export_dataset, grade_answer,
    write_jsonl,
)
from .information import one_step_voc, solve_information_problem, xor_query_fixture
from .learned import learned_decisions, train_value_model
from .program import execute, verify_execution
from .worlds import FAMILIES, make_suite, structural_fingerprint


PROTOCOL = {
    "suite": "FDT-CAT-01",
    "version": 1,
    "seed": 20261203,
    "decision_objective": "ex_ante_expected_utility_over_declared_policies",
    "metric": "mean_within_case_normalized_policy_regret",
    "normalization": "(best_value-chosen_value)/(best_value-worst_value); zero for a tied case",
    "ties": "accept_all_maximizing_policies",
    "controller_query_unit": "one_exact_policy_scenario_evaluation",
    "controller_query_price": "unpriced; reported as a separate resource count",
    "world_computation_cost": "already included in resource_deliberation utilities",
    "train_roots_per_family": 16,
    "dev_roots_per_family": 8,
    "train_vm_roots": 64,
    "dev_vm_roots": 32,
    "reserved_test": "hash buckets 8 and 9; production test results not generated",
    "inference_scope": "deterministic synthetic development fixtures; no population inference",
    "model_evidence": "exact baselines and a CPU k-neighbor proxy; LLM inference awaits evaluate-model",
    "learned_proxy": {
        "method": "same-family k-nearest-neighbor normalized policy value",
        "k": 5,
        "train_roots_per_family": 16,
        "feature_statistics": "training roots only",
        "configuration_status": "fixed before the learned arm's development run; no confirmation claim",
        "llm_training": False,
    },
}


def _write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _source_hashes():
    root = Path(__file__).parent
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*.py")) if "results" not in p.parts}


def _environment():
    peak = None
    try:
        import resource
        raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak = raw / (1024 * 1024 if sys.platform == "darwin" else 1024)
    except ImportError:
        pass
    return {"python": platform.python_version(), "platform": platform.platform(), "peak_rss_mib": peak}


def _summary(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["baseline"]].append(row)
    result = {}
    for name, group in grouped.items():
        n = len(group)
        regret = sum((F(r["normalized_regret"]) for r in group), F()) / n
        result[name] = {
            "cases": n,
            "optimal_cases": sum(r["optimal"] for r in group),
            "mean_normalized_regret_exact": str(regret),
            "mean_normalized_regret": float(regret),
            "model_evaluations": sum(r["decision"]["model_evaluations"] for r in group),
            "certified_cases": sum(r["decision"]["certified"] for r in group),
        }
    return result


def run_benchmark(output: Path, roots_per_family=8, seed=20261203, split="dev"):
    started = time.perf_counter()
    if split != "dev":
        raise ValueError("The reference runner uses the development split; freeze a separate protocol for test")
    train_cases = make_suite("train", PROTOCOL["learned_proxy"]["train_roots_per_family"], seed)
    model = train_value_model(train_cases)
    training_seconds = time.perf_counter() - started
    cases = make_suite(split, roots_per_family, seed)
    rows, world_rows, invariance_rows = [], [], []
    verified_receipts = 0
    for case in cases:
        table = outcome_table(case)
        values = expected_values(case, table)
        best, worst = max(values.values()), min(values.values())
        choices = optimal_policies(values)
        algorithms = decisions(case, table)
        algorithms.update(learned_decisions(case, model))
        for name, decision in algorithms.items():
            value = values[decision.policy]
            if name in ("policy_oracle", "adaptive_bounds", "learned_order_bounds") and value != best:
                raise AssertionError(f"Reference correctness gate failed: {case.case_id}/{name}")
            rows.append({
                "case_id": case.case_id, "root_id": case.root_id, "family": case.family,
                "split": split, "baseline": name, "decision": decision.as_dict(),
                "expected_utility": str(value), "oracle_utility": str(best),
                "policy_regret": str(best - value),
                "normalized_regret": str((best - value) / (best - worst) if best != worst else F()),
                "optimal": decision.policy in choices,
            })
        certificates = robust_certificates({name: tuple(o.utility for o in row) for name, row in table.items()})
        for p in case.policies:
            for bit in (0, 1):
                receipt = execute(p, (bit,))
                if not verify_execution(p, (bit,), receipt):
                    raise AssertionError("Invalid policy execution receipt")
                verified_receipts += 1
        differences = coupled_context_differences(case, table)
        invariance_rows.append({"case_id": case.case_id, "family": case.family, "differences": differences})
        world_rows.append({
            "case": case.as_dict(), "structural_fingerprint": structural_fingerprint(case),
            "expected_utilities": {p: str(v) for p, v in values.items()},
            "optimal_policies": list(choices), "scenario_dominance_certificates": certificates,
            "outcomes": {p: [o.as_dict() for o in row] for p, row in table.items()},
        })
    prior, payoffs, queries = xor_query_fixture()
    value_of_information = {
        "fixture": "four equiprobable hidden bit pairs; guess XOR; correct=1; each bit query costs 1/10",
        "stop_value": str(solve_information_problem(prior, payoffs, queries, 0).value),
        "one_step_voc": {q.name: str(one_step_voc(prior, payoffs, q)) for q in queries},
        "one_query_budget_value": str(solve_information_problem(prior, payoffs, queries, 1).value),
        "two_query_plan": solve_information_problem(prior, payoffs, queries, 2).as_dict(),
    }
    summary = {
        "protocol": {**PROTOCOL, "run_split": split, "run_seed": seed, "roots_per_family": roots_per_family},
        "case_count": len(cases), "family_count": len(FAMILIES),
        "scenario_outcome_count": sum(len(c.policies) * len(c.scenarios) for c in cases),
        "verified_policy_receipts": verified_receipts,
        "baselines": _summary(rows),
        "by_family": {family: _summary([r for r in rows if r["family"] == family]) for family in FAMILIES},
        "coupled_context_differences": {
            "cases": sum(bool(r["differences"]) for r in invariance_rows),
            "policy_pairs": sum(len(r["differences"]) for r in invariance_rows),
            "definition": "same input-output function, different (action,prediction,utility) for the same exogenous scenario",
            "by_family": {f: sum(bool(r["differences"]) for r in invariance_rows if r["family"] == f) for f in FAMILIES},
        },
        "value_of_information": value_of_information,
        "elapsed_seconds": time.perf_counter() - started,
        "environment": _environment(),
        "source_sha256": _source_hashes(),
        "learned_training": {
            "method": "k_nearest_neighbors", "k": model.k,
            "roots": len(model.training_root_ids), "policy_rows": model.training_row_count,
            "scenario_evaluations": model.training_model_evaluations,
            "training_seconds": training_seconds,
            "model_sha256": canonical_hash(model.as_dict()),
            "train_dev_root_overlap": 0,
        },
    }
    write_jsonl(output / "decisions.jsonl", rows)
    write_jsonl(output / "worlds_and_oracles.jsonl", world_rows)
    write_jsonl(output / "coupled_context_differences.jsonl", invariance_rows)
    _write_json(output / "summary.json", summary)
    _write_json(output / "protocol.json", summary["protocol"])
    _write_json(output / "learned_value_model.json", model.as_dict())
    return summary


def run_export(output: Path, train_roots=16, dev_roots=8, train_vm_roots=64, dev_vm_roots=32, seed=20261203):
    train = build_dataset("train", train_roots, train_vm_roots, seed)
    dev = build_dataset("dev", dev_roots, dev_vm_roots, seed)
    train_ids, dev_ids = ({r["root_id"] for r in records} for records in (train, dev))
    if train_ids & dev_ids:
        raise AssertionError("Train/dev root contamination")
    # Public inputs contain split/IDs; also compare the actual input payloads.
    train_inputs = {canonical_hash(r["input"]) for r in train}
    dev_inputs = {canonical_hash(r["input"]) for r in dev}
    if train_inputs & dev_inputs:
        raise AssertionError("Identical public input in both partitions")
    for record in train + dev:
        if not grade_answer(record, answer_target(record))["correct"]:
            raise AssertionError("Reference target does not pass its scorer")
    summaries = [export_dataset(output, "train", train), export_dataset(output, "dev", dev)]
    manifest = {
        "schema": "fdt-cat-01-export/v1", "seed": seed, "splits": summaries,
        "counts_by_task": {split: dict(Counter(r["task"] for r in records)) for split, records in (("train", train), ("dev", dev))},
        "training_roots": sorted(train_ids), "development_roots": sorted(dev_ids),
        "root_overlap": 0, "identical_public_input_overlap": 0,
        "test_split_status": "not materialized or evaluated by this export",
        "split_scope": "canonical generated specifications and VM source identities; family templates recur across splits",
        "datagoblin_status": "messages JSONL export; external trainer registration and training have not been run",
        "files": {p.name: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                  for p in sorted(output.glob("*.jsonl"))},
    }
    _write_json(output / "manifest.json", manifest)
    return manifest


def evaluate_model(output: Path, base_url: str, model: str, limit=12, roots=8, seed=20261203, task="all"):
    from .model_client import ChatClient, ModelResponseError
    if type(limit) is not int or not 1 <= limit <= 512:
        raise ValueError("Model request budget must be between 1 and 512")
    if task not in ("all", "policy_selection", "execution_claim", "intervention_semantics"):
        raise ValueError("Unknown model task")
    records = build_dataset("dev", roots, 32, seed)
    if task != "all":
        records = [r for r in records if r["task"] == task]
    # Interleave task types so a short smoke includes every requested interface.
    groups = {t: [r for r in records if r["task"] == t] for t in sorted({r["task"] for r in records})}
    if "policy_selection" in groups:
        families = {f: [r for r in groups["policy_selection"] if r["input"]["case"]["family"] == f] for f in FAMILIES}
        groups["policy_selection"] = [
            family[i] for i in range(max(len(v) for v in families.values()))
            for family in families.values() if i < len(family)
        ]
    ordered = []
    for i in range(max(len(v) for v in groups.values())):
        for group in groups.values():
            if i < len(group):
                ordered.append(group[i])
    ordered = ordered[:limit]
    client = ChatClient(base_url, model, api_key=os.environ.get("FDT_CAT_API_KEY"))
    output.mkdir(parents=True, exist_ok=True)
    calls = []
    with (output / "model_calls.jsonl").open("w", encoding="utf-8") as handle:
        for record in ordered:
            row = {"task_id": record["task_id"], "root_id": record["root_id"], "task": record["task"], "requested_model": model}
            try:
                response = client.complete(record["input"], record["task"])
                row.update(response=response, score=grade_answer(record, response["answer"]))
            except ModelResponseError as error:
                row.update(error=error.code, score={"correct": False, "status": "request_error"})
            calls.append(row)
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            handle.flush()
    summary = {
        "model": model, "attempted": len(calls), "correct": sum(r["score"]["correct"] for r in calls),
        "errors": sum("error" in r for r in calls),
        "by_task": {t: {"attempted": sum(r["task"] == t for r in calls),
                         "correct": sum(r["task"] == t and r["score"]["correct"] for r in calls)} for t in groups},
        "scope": "development smoke; error cases remain in the denominator",
    }
    usages = [row["response"].get("usage") for row in calls if "response" in row]
    summary["reported_usage"] = {
        key: {"calls_reporting": sum(isinstance(u, dict) and key in u for u in usages),
              "tokens": sum(u[key] for u in usages if isinstance(u, dict) and key in u)}
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
    }
    _write_json(output / "model_summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    bench = commands.add_parser("benchmark", help="Run exact reference algorithms on development worlds")
    bench.add_argument("--out", type=Path, required=True)
    bench.add_argument("--roots", type=int, default=8)
    bench.add_argument("--seed", type=int, default=20261203)
    export = commands.add_parser("export", help="Create training/dev inputs, privileged labels and messages JSONL")
    export.add_argument("--out", type=Path, required=True)
    export.add_argument("--train-roots", type=int, default=16)
    export.add_argument("--dev-roots", type=int, default=8)
    export.add_argument("--train-vm-roots", type=int, default=64)
    export.add_argument("--dev-vm-roots", type=int, default=32)
    export.add_argument("--seed", type=int, default=20261203)
    model = commands.add_parser("evaluate-model", help="Use an explicitly configured Inky-compatible endpoint")
    model.add_argument("--out", type=Path, required=True)
    model.add_argument("--base-url", required=True)
    model.add_argument("--model", required=True)
    model.add_argument("--limit", type=int, default=12)
    model.add_argument("--roots", type=int, default=8)
    model.add_argument("--seed", type=int, default=20261203)
    model.add_argument("--task", choices=("all", "policy_selection", "execution_claim", "intervention_semantics"), default="all")
    args = parser.parse_args(argv)
    if args.command == "benchmark":
        result = run_benchmark(args.out, args.roots, args.seed)
        print(json.dumps({"case_count": result["case_count"], "baselines": result["baselines"],
                          "elapsed_seconds": result["elapsed_seconds"], "environment": result["environment"]}, indent=2))
    elif args.command == "export":
        result = run_export(args.out, args.train_roots, args.dev_roots, args.train_vm_roots, args.dev_vm_roots, args.seed)
        print(json.dumps({"splits": result["splits"], "counts_by_task": result["counts_by_task"], "root_overlap": result["root_overlap"]}, indent=2))
    else:
        result = evaluate_model(args.out, args.base_url, args.model, args.limit, args.roots, args.seed, args.task)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
