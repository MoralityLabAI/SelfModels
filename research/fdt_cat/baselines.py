"""Decision rules under declared finite semantics.

The evaluation objective is ex-ante selection from Case.policies. Local and
shared do rules are diagnostic ablations of that objective. Their scores do
not establish rankings of unrestricted decision theories.
"""

from dataclasses import dataclass, field
from fractions import Fraction as F

from .program import execute
from .worlds import Case, Outcome, rollout


@dataclass(frozen=True)
class Decision:
    policy: str
    model_evaluations: int
    certified: bool
    details: dict = field(default_factory=dict)

    def as_dict(self):
        return {
            "policy": self.policy,
            "model_evaluations": self.model_evaluations,
            "certified": self.certified,
            "details": self.details,
        }


def check_case(case: Case):
    if not case.policies or not case.scenarios:
        raise ValueError("A case requires policies and a nonempty scenario set")
    if len({p.name for p in case.policies}) != len(case.policies):
        raise ValueError("Policy names must be unique")
    if case.anchor_policy not in {p.name for p in case.policies}:
        raise ValueError("Missing anchor policy")
    if any(s.weight <= 0 for s in case.scenarios):
        raise ValueError("Scenario weights must be strictly positive")
    if sum((s.weight for s in case.scenarios), F()) != 1:
        raise ValueError("Scenario weights must sum exactly to one")
    if len(case.utility_bounds) != 2 or case.utility_bounds[0] > case.utility_bounds[1]:
        raise ValueError("Invalid utility bounds")


def checked_rollout(case, policy, scenario, mode="policy", action_override=None):
    outcome = rollout(case, policy, scenario, mode, action_override)
    lower, upper = case.utility_bounds
    if not lower <= outcome.utility <= upper:
        raise ValueError(f"Utility outside certified bounds in {case.case_id}: {outcome.utility}")
    return outcome


def outcome_table(case: Case) -> dict[str, tuple[Outcome, ...]]:
    check_case(case)
    return {
        p.name: tuple(checked_rollout(case, p, s) for s in case.scenarios)
        for p in case.policies
    }


def expected_values(case, table) -> dict[str, F]:
    return {
        name: sum((s.weight * o.utility for s, o in zip(case.scenarios, row)), F())
        for name, row in table.items()
    }


def optimal_policies(values: dict[str, F]) -> tuple[str, ...]:
    if not values:
        raise ValueError("Cannot optimize an empty policy set")
    best = max(values.values())
    return tuple(p for p, value in values.items() if value == best)


def condition_on_action(case, table, action: int) -> F | None:
    """Finite EDT-like table with an explicitly uniform prior over programs.

    None denotes an event with zero probability. This function does not add
    smoothing or manufacture a conditional expectation for that event.
    """
    if type(action) is not int or action not in (0, 1):
        raise ValueError("Action must be a bit")
    if not table:
        raise ValueError("No observational policy distribution")
    total, numerator = F(), F()
    for row in table.values():
        if len(row) != len(case.scenarios):
            raise ValueError("Incomplete observational table")
        for scenario, outcome in zip(case.scenarios, row):
            if outcome.action == action:
                weight = scenario.weight / len(table)
                total += weight
                numerator += weight * outcome.utility
    return numerator / total if total else None


def _realize_action(case, action: int) -> str:
    eligible = [
        p for p in case.policies
        if execute(p, case.inputs).status == "halted" and execute(p, case.inputs).output == action
    ]
    if not eligible:
        raise ValueError("Selected action has no admissible implementation")
    # Tie rule is public: shortest code, then candidate order.
    return min(eligible, key=lambda p: len(p.code)).name


def do_choice(case, mode: str) -> Decision:
    if mode not in ("local_do", "shared_do"):
        raise ValueError("Expected a declared do mode")
    anchor = next(p for p in case.policies if p.name == case.anchor_policy)
    values = {
        a: sum((s.weight * checked_rollout(case, anchor, s, mode, a).utility for s in case.scenarios), F())
        for a in (0, 1)
    }
    chosen = max(values, key=values.get)
    return Decision(
        _realize_action(case, chosen), 2 * len(case.scenarios), False,
        {"mode": mode, "selected_action": chosen, "do_values": {str(a): str(v) for a, v in values.items()}},
    )


def bounded_choice(case, budget: int | None) -> Decision:
    """Query exact cells until weighted utility intervals certify a choice.

    Missing cells retain the declared global utility bounds. Their contents
    are fetched only after the scheduler chooses a query. The stopping
    certificate is sufficient; a budget stop chooses the largest lower bound.
    """
    check_case(case)
    if budget is not None and (type(budget) is not int or budget < 0):
        raise ValueError("Budget must be a nonnegative integer or None")
    n, m = len(case.policies), len(case.scenarios)
    limit = n * m if budget is None else min(budget, n * m)
    known: dict[tuple[int, int], F] = {}

    def bounds():
        result = []
        for i in range(n):
            low, high = F(), F()
            for j, scenario in enumerate(case.scenarios):
                cell = known.get((i, j))
                if cell is None:
                    low += scenario.weight * case.utility_bounds[0]
                    high += scenario.weight * case.utility_bounds[1]
                else:
                    low += scenario.weight * cell
                    high += scenario.weight * cell
            result.append((low, high))
        return result

    while True:
        intervals = bounds()
        incumbent = max(range(n), key=lambda i: intervals[i][0])
        certified = all(intervals[incumbent][0] >= intervals[i][1] for i in range(n) if i != incumbent)
        if certified or len(known) >= limit:
            return Decision(case.policies[incumbent].name, len(known), certified, {
                "bounds": {p.name: [str(a), str(b)] for p, (a, b) in zip(case.policies, intervals)},
                "stop": "interval_certificate" if certified else "budget",
                "budget": limit,
            })
        candidates = [i for i in range(n) if any((i, j) not in known for j in range(m))]
        i = max(candidates, key=lambda index: intervals[index][1])
        j = max((j for j in range(m) if (i, j) not in known), key=lambda j: case.scenarios[j].weight)
        known[i, j] = checked_rollout(case, case.policies[i], case.scenarios[j]).utility


def robust_certificates(matrix: dict[str, tuple[F, ...]]) -> dict:
    """Compare policies within the SAME model row for pairwise certificates."""
    if not matrix or any(not row for row in matrix.values()):
        raise ValueError("A nonempty model family is required")
    if len({len(row) for row in matrix.values()}) != 1:
        raise ValueError("Model columns must align")
    intervals = {p: (min(row), max(row)) for p, row in matrix.items()}
    interval = [
        p for p, (low, _) in intervals.items()
        if all(low >= high for other, (_, high) in intervals.items() if other != p)
    ]
    pairwise = [
        p for p, row in matrix.items()
        if all(all(a >= b for a, b in zip(row, other_row)) for q, other_row in matrix.items() if q != p)
    ]
    return {"interval": interval, "pairwise": pairwise,
            "intervals": {p: [str(a), str(b)] for p, (a, b) in intervals.items()}}


def behavioral_signature(policy) -> tuple[int, int]:
    """Full extensional signature on this catalog's one-bit input domain."""
    values = tuple(execute(policy, (bit,)).output for bit in (0, 1))
    if any(value is None for value in values):
        raise ValueError("Behavioral signature requires total policies on both inputs")
    return values


def coupled_context_differences(case, table) -> list[dict]:
    """Diagnose outcome changes among policies equal on both input bits.

    Compare action, prediction and utility in each coupled exogenous scenario.
    This is stronger than comparing marginal action frequencies.
    """
    violations = []
    for i, p in enumerate(case.policies):
        for q in case.policies[i + 1:]:
            if behavioral_signature(p) != behavioral_signature(q):
                continue
            changed = [
                s.name for s, a, b in zip(case.scenarios, table[p.name], table[q.name])
                if (a.action, a.prediction, a.utility) != (b.action, b.prediction, b.utility)
            ]
            if changed:
                violations.append({"policies": [p.name, q.name], "scenarios": changed})
    return violations


def decisions(case, table=None) -> dict[str, Decision]:
    table = outcome_table(case) if table is None else table
    values = expected_values(case, table)
    oracle = optimal_policies(values)[0]
    m = len(case.scenarios)
    total = len(case.policies) * m
    observational = {a: condition_on_action(case, table, a) for a in (0, 1)}
    defined = {a: v for a, v in observational.items() if v is not None}
    if not defined:
        raise ValueError("Both evidential action events are unsupported")
    evidence_action = max(defined, key=defined.get)
    worst = {p: min(o.utility for o in row) for p, row in table.items()}
    robust = max(worst, key=worst.get)
    representatives = {}
    for p in case.policies:
        representatives.setdefault(behavioral_signature(p), p.name)
    source_blind = max(representatives.values(), key=values.get)
    return {
        "policy_oracle": Decision(oracle, total, True, {"oracle": True}),
        "local_do_ablation": do_choice(case, "local_do"),
        "shared_do_ablation": do_choice(case, "shared_do"),
        "evidential_table": Decision(_realize_action(case, evidence_action), total, False, {
            "prior": "uniform_over_declared_policies",
            "conditionals": {str(a): str(v) if v is not None else None for a, v in observational.items()},
        }),
        "worst_case_scenario": Decision(robust, total, False, {"objective": "minimum_scenario_utility"}),
        "source_blind_quotient": Decision(source_blind, len(representatives) * m, False, {
            "assumption": "extensional_equivalence_suffices_for_context",
            "representatives": list(representatives.values()),
        }),
        "budget_4": bounded_choice(case, 4),
        "adaptive_bounds": bounded_choice(case, None),
    }
