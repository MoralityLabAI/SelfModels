"""A fixed CPU k-nearest-neighbor proxy for value and query ordering.

Training labels come from exact policy rollouts on routed training roots.
Features use the public case specification and finite candidate executions.
Training-family statistics normalize each feature.  The fixed neighborhood
size is five, with equal neighbor weights and deterministic distance ties.

Learned values can select a policy directly or order exact scenario queries.
The latter controller stops only when the same interval certificate used by
the reference bounded controller holds.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
import math
from typing import Iterable

from .baselines import Decision, check_case, checked_rollout
from .program import Program, execute
from .worlds import Case, structural_fingerprint, split_for_fingerprint


MODEL_SCHEMA = "fdt-cat-nearest-values.v1"
FIXED_K = 5
NUMERIC_PARAMS = (
    "large_reward", "small_reward", "predictor_correctness", "reward",
    "temptation", "punishment", "sucker", "shared_probability",
    "source_bonus", "favored_padded", "target", "false_claim_penalty",
    "predictor_fuel", "fallback_zero_probability", "off_input_bonus",
    "off_input_target", "switch_cost", "previous_successor",
    "target_zero_probability", "untrusted_claim", "claim_reliability",
    "target_delay", "advance", "fulfillment_bonus", "breach_cost",
    "outside_option", "compute_cost",
)
SCENARIO_MODELS = (
    "shared_predictor", "shared_copy", "stored_copy", "source_inspector",
    "trace_check", "budgeted_simulator", "extensional_environment",
    "successor_target", "self_model_hypothesis", "future_simulator",
    "computation_target",
)
SCENARIO_FIELDS = ("flip", "fallback", "target")
PROGRAM_FACTS = ("length", "nop_count", "const0_count", "const1_count", "nop_prefix")
EMBEDDED_PROGRAMS = ("audit_target", "successor0", "successor1")
BASE_FEATURES = (
    "input0", "input_length", "utility_lower", "utility_upper", "scenario_count",
    "policy_output0", "policy_output1", "policy_current_output",
    "policy_steps0", "policy_steps1", "policy_length", "policy_nop_prefix",
    "anchor_output0", "anchor_output1", "anchor_length", "anchor_nop_prefix",
    "policy_matches_anchor_code", "stored_present", "stored_output0", "stored_output1",
)
FEATURE_NAMES = (
    BASE_FEATURES
    + tuple(name for param in NUMERIC_PARAMS for name in (f"param.{param}.present", f"param.{param}.value"))
    + tuple(f"scenario_model.{model}.weight" for model in SCENARIO_MODELS)
    + tuple(name for field in SCENARIO_FIELDS
            for name in (f"scenario_data.{field}.mass", f"scenario_data.{field}.weighted_value"))
    + tuple(f"program.{program}.{fact}" for program in EMBEDDED_PROGRAMS for fact in PROGRAM_FACTS)
)


def _signature(program: Program) -> tuple[tuple[int, int], tuple[int, int]]:
    executions = tuple(execute(program, (bit,)) for bit in (0, 1))
    if any(receipt.status != "halted" for receipt in executions):
        raise ValueError("learned features require terminating candidate programs at both inputs")
    return tuple(receipt.output for receipt in executions), tuple(receipt.steps for receipt in executions)


def _program_facts(spec: dict | None) -> tuple[float, ...]:
    if spec is None:
        return (0.0,) * len(PROGRAM_FACTS)
    code = spec["code"]
    return (
        float(len(code)),
        float(sum(row["op"] == "NOP" for row in code)),
        float(sum(row["op"] == "CONST" and row["arg"] == 0 for row in code)),
        float(sum(row["op"] == "CONST" and row["arg"] == 1 for row in code)),
        float(bool(code) and code[0]["op"] == "NOP"),
    )


def public_features(case: Case, policy: Program) -> tuple[float, ...]:
    """Extract fixed primitive features without consulting any world outcome."""
    check_case(case)
    if policy not in case.policies:
        raise ValueError("feature policy is outside the declared candidate set")
    by_name = {candidate.name: candidate for candidate in case.policies}
    anchor = by_name[case.anchor_policy]
    outputs, steps = _signature(policy)
    anchor_outputs, _ = _signature(anchor)
    stored_name = case.params.get("stored_policy")
    stored_outputs = _signature(by_name[stored_name])[0] if stored_name is not None else (0, 0)
    features = [
        float(case.inputs[0]), float(len(case.inputs)),
        float(case.utility_bounds[0]), float(case.utility_bounds[1]), float(len(case.scenarios)),
        float(outputs[0]), float(outputs[1]), float(outputs[case.inputs[0]]),
        float(steps[0]), float(steps[1]), float(len(policy.code)), float(policy.code[0].op == "NOP"),
        float(anchor_outputs[0]), float(anchor_outputs[1]), float(len(anchor.code)), float(anchor.code[0].op == "NOP"),
        float(policy.digest == anchor.digest), float(stored_name is not None),
        float(stored_outputs[0]), float(stored_outputs[1]),
    ]
    for param in NUMERIC_PARAMS:
        present = param in case.params
        value = case.params.get(param, 0)
        if type(value) not in (int, float, F):
            raise ValueError(f"numeric feature {param} has an unsupported value")
        features.extend((float(present), float(value)))
    for model in SCENARIO_MODELS:
        features.append(float(sum((scenario.weight for scenario in case.scenarios
                                   if scenario.model == model), F())))
    for field in SCENARIO_FIELDS:
        mass, weighted = F(), F()
        for scenario in case.scenarios:
            if field in scenario.data:
                mass += scenario.weight
                weighted += scenario.weight * F(scenario.data[field])
        features.extend((float(mass), float(weighted)))
    successors = case.params.get("successor_programs", ())
    embedded = (case.params.get("audit_target"),
                successors[0] if len(successors) > 0 else None,
                successors[1] if len(successors) > 1 else None)
    for spec in embedded:
        features.extend(_program_facts(spec))
    if len(features) != len(FEATURE_NAMES) or not all(math.isfinite(x) for x in features):
        raise ValueError("invalid or nonfinite learned feature vector")
    return tuple(features)


@dataclass(frozen=True)
class TrainingExample:
    root_id: str
    policy_code_sha256: str
    features: tuple[float, ...]
    normalized_target: F

    def as_dict(self) -> dict:
        return {"root_id": self.root_id, "policy_code_sha256": self.policy_code_sha256,
                "normalized_features": list(self.features),
                "normalized_target_exact": str(self.normalized_target)}


@dataclass(frozen=True)
class FamilyModel:
    means: tuple[float, ...]
    scales: tuple[float, ...]
    examples: tuple[TrainingExample, ...]

    def as_dict(self) -> dict:
        return {"means": list(self.means), "scales": list(self.scales),
                "examples": [example.as_dict() for example in self.examples]}


@dataclass(frozen=True)
class ValueModel:
    k: int
    training_root_ids: tuple[str, ...]
    training_model_evaluations: int
    families: dict[str, FamilyModel]

    @property
    def training_row_count(self) -> int:
        return sum(len(family.examples) for family in self.families.values())

    def assert_evaluation_case(self, case: Case) -> None:
        root_id = f"fdt-cat:{structural_fingerprint(case)}"
        if root_id in self.training_root_ids:
            raise ValueError("evaluation case overlaps a training structural root")
        if case.family not in self.families:
            raise ValueError(f"no training examples for family {case.family}")

    def predict(self, case: Case, policy: Program) -> float:
        if case.family not in self.families:
            raise ValueError(f"no training examples for family {case.family}")
        family = self.families[case.family]
        raw = public_features(case, policy)
        vector = tuple((x - mean) / scale for x, mean, scale in zip(raw, family.means, family.scales))
        neighbors = sorted(
            ((math.fsum((x - y) ** 2 for x, y in zip(vector, example.features)),
              example.root_id, example.policy_code_sha256, example)
             for example in family.examples),
            key=lambda item: item[:3],
        )[:self.k]
        prediction = float(sum((row[3].normalized_target for row in neighbors), F()) / len(neighbors))
        if not math.isfinite(prediction) or not 0 <= prediction <= 1:
            raise ValueError("learned prediction is outside its normalized range")
        return prediction

    def as_dict(self) -> dict:
        return {
            "schema": MODEL_SCHEMA,
            "k": self.k,
            "feature_names": list(FEATURE_NAMES),
            "neighborhood": "same_family; squared_euclidean; equal_neighbor_weights",
            "normalization": "per_family_training_mean_and_population_standard_deviation; constant_scale_1",
            "target": "(exact_expected_utility-lower_bound)/(upper_bound-lower_bound); zero_for_zero_range",
            "tie_rule": "distance, structural_root_id, candidate_instruction_sha256",
            "training_root_ids": list(self.training_root_ids),
            "training_row_count": self.training_row_count,
            "training_model_evaluations": self.training_model_evaluations,
            "families": {name: family.as_dict() for name, family in sorted(self.families.items())},
        }


def train_value_model(train_cases: Iterable[Case], k: int = FIXED_K) -> ValueModel:
    """Fit the fixed proxy from unique, canonically routed training cases."""
    if type(k) is not int or k != FIXED_K:
        raise ValueError("this protocol fixes k at 5")
    cases = list(train_cases)
    if not cases:
        raise ValueError("training requires at least one case")
    raw_rows: dict[str, list[tuple[str, str, tuple[float, ...], F]]] = {}
    root_ids: set[str] = set()
    evaluations = 0
    for case in cases:
        check_case(case)
        fingerprint = structural_fingerprint(case)
        if case.split != "train" or split_for_fingerprint(fingerprint) != "train":
            raise ValueError("training case must belong to its canonical train split")
        root_id = f"fdt-cat:{fingerprint}"
        if root_id in root_ids:
            raise ValueError("duplicate structural root in training cases")
        root_ids.add(root_id)
        low, high = case.utility_bounds
        rows = raw_rows.setdefault(case.family, [])
        for policy in case.policies:
            vector = public_features(case, policy)
            value = sum((scenario.weight * checked_rollout(case, policy, scenario).utility
                         for scenario in case.scenarios), F())
            evaluations += len(case.scenarios)
            label = (value - low) / (high - low) if high != low else F()
            if not 0 <= label <= 1:
                raise ValueError("training label lies outside the declared utility bounds")
            rows.append((root_id, policy.digest, vector, label))
    families = {}
    for name, rows in sorted(raw_rows.items()):
        rows.sort(key=lambda row: row[:2])
        if len(rows) < FIXED_K:
            raise ValueError(f"family {name} needs at least five training policy rows")
        means = tuple(math.fsum(row[2][i] for row in rows) / len(rows) for i in range(len(FEATURE_NAMES)))
        scales = tuple(
            math.sqrt(math.fsum((row[2][i] - means[i]) ** 2 for row in rows) / len(rows)) or 1.0
            for i in range(len(FEATURE_NAMES))
        )
        examples = tuple(
            TrainingExample(root_id, digest,
                            tuple((x - mean) / scale for x, mean, scale in zip(vector, means, scales)), label)
            for root_id, digest, vector, label in rows
        )
        families[name] = FamilyModel(means, scales, examples)
    return ValueModel(FIXED_K, tuple(sorted(root_ids)), evaluations, families)


def learned_decisions(case: Case, model: ValueModel) -> dict[str, Decision]:
    """Return direct learned choice and exact bounds with learned query order."""
    check_case(case)
    model.assert_evaluation_case(case)
    n, m = len(case.policies), len(case.scenarios)
    predictions = tuple(model.predict(case, policy) for policy in case.policies)
    cache = {policy.name: prediction for policy, prediction in zip(case.policies, predictions)}
    accounting = {
        "k": model.k,
        "training_roots": len(model.training_root_ids),
        "training_rows": model.training_row_count,
        "prediction_calls": n,
        "prediction_cache_entries": n,
        "neighbor_distance_comparisons": n * len(model.families[case.family].examples),
        "feature_program_executions": n * (6 if "stored_policy" in case.params else 4),
        "prediction_cost_unit": "reported_compute_counts; separate_from_scenario_queries",
        "predicted_normalized_values": cache,
    }
    winner = max(range(n), key=lambda i: predictions[i])
    direct = Decision(case.policies[winner].name, 0, False,
                      {**accounting, "stop": "learned_argmax", "scenario_query_budget": 0})
    known: dict[tuple[int, int], F] = {}
    query_order = []

    def bounds() -> list[tuple[F, F]]:
        intervals = []
        for i in range(n):
            low, high = F(), F()
            for j, scenario in enumerate(case.scenarios):
                if (i, j) in known:
                    low += scenario.weight * known[i, j]
                    high += scenario.weight * known[i, j]
                else:
                    low += scenario.weight * case.utility_bounds[0]
                    high += scenario.weight * case.utility_bounds[1]
            intervals.append((low, high))
        return intervals

    while True:
        intervals = bounds()
        incumbent = max(range(n), key=lambda i: intervals[i][0])
        if all(intervals[incumbent][0] >= intervals[i][1] for i in range(n) if i != incumbent):
            bounded = Decision(case.policies[incumbent].name, len(known), True, {
                **accounting,
                "stop": "interval_certificate",
                "bounds": {policy.name: [str(low), str(high)]
                           for policy, (low, high) in zip(case.policies, intervals)},
                "scenario_query_budget": n * m,
                "queried_cells": len(known),
                "query_order": query_order,
                "scheduling": "largest_predicted_value_among_unresolved_contenders; largest_missing_scenario_weight",
            })
            return {"learned_value": direct, "learned_order_bounds": bounded}
        contenders = [i for i in range(n)
                      if intervals[i][1] >= intervals[incumbent][0]
                      and any((i, j) not in known for j in range(m))]
        if not contenders:
            raise AssertionError("unresolved certificate has no queryable contender")
        i = max(contenders, key=lambda candidate: predictions[candidate])
        j = max((index for index in range(m) if (i, index) not in known),
                key=lambda index: case.scenarios[index].weight)
        known[i, j] = checked_rollout(case, case.policies[i], case.scenarios[j]).utility
        query_order.append({"policy": case.policies[i].name,
                            "scenario": case.scenarios[j].name,
                            "utility": str(known[i, j])})
