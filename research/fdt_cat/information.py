"""Exact finite value of information with explicitly priced deterministic queries.

The hidden state prior is part of the problem. This module makes no claim to
provide probabilities over mathematical truths or a general logical prior.
"""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from typing import Mapping


@dataclass(frozen=True)
class Query:
    name: str
    cost: Fraction
    observations: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Plan:
    kind: str
    value: Fraction
    action: str | None = None
    query: str | None = None
    branches: tuple[tuple[str, "Plan"], ...] = ()

    def as_dict(self):
        return {
            "kind": self.kind,
            "value": str(self.value),
            "action": self.action,
            "query": self.query,
            "branches": {label: plan.as_dict() for label, plan in self.branches},
        }


def _check(prior, payoffs, queries):
    if not prior or any(Fraction(p) <= 0 for p in prior.values()):
        raise ValueError("A nonempty, strictly positive prior is required")
    if sum(prior.values(), Fraction()) != 1:
        raise ValueError("Prior must sum exactly to one")
    if not payoffs or any(set(row) != set(prior) for row in payoffs.values()):
        raise ValueError("Every action must assign utility to every state")
    if len({q.name for q in queries}) != len(queries):
        raise ValueError("Query names must be unique")
    for q in queries:
        if q.cost < 0:
            raise ValueError("Query costs must be nonnegative")
        if len(q.observations) != len(prior) or set(dict(q.observations)) != set(prior):
            raise ValueError("Each query must specify one observation per state")


def solve_information_problem(
    prior: Mapping[str, Fraction],
    payoffs: Mapping[str, Mapping[str, Fraction]],
    queries: tuple[Query, ...],
    max_queries: int,
) -> Plan:
    """Bellman solution over all remaining queries; ties choose to stop.

    Payoffs are terminal rewards. Each query costs the given amount once on
    the branch where it is taken. All outputs use exact fractions.
    """
    if type(max_queries) is not int or not 0 <= max_queries <= 16:
        raise ValueError("max_queries must be an integer in [0, 16]")
    if len(prior) > 256 or len(queries) > 16:
        raise ValueError("Finite solver limit exceeded")
    prior = {s: Fraction(p) for s, p in prior.items()}
    payoffs = {a: {s: Fraction(u) for s, u in row.items()} for a, row in payoffs.items()}
    _check(prior, payoffs, queries)
    states = tuple(sorted(prior))
    observations = tuple(dict(q.observations) for q in queries)

    @lru_cache(maxsize=None)
    def solve(support: tuple[str, ...], remaining: tuple[int, ...], budget: int) -> Plan:
        mass = sum((prior[s] for s in support), Fraction())
        values = {
            action: sum((prior[s] * row[s] for s in support), Fraction()) / mass
            for action, row in payoffs.items()
        }
        action = max(values, key=values.get)
        best = Plan("stop", values[action], action=action)
        if budget == 0:
            return best
        for index in remaining:
            query = queries[index]
            groups: dict[str, list[str]] = {}
            for state in support:
                groups.setdefault(observations[index][state], []).append(state)
            if len(groups) == 1:
                continue
            next_remaining = tuple(i for i in remaining if i != index)
            branches = []
            expected = -Fraction(query.cost)
            for label, group in sorted(groups.items()):
                child = solve(tuple(group), next_remaining, budget - 1)
                weight = sum((prior[s] for s in group), Fraction()) / mass
                expected += weight * child.value
                branches.append((label, child))
            if expected > best.value:
                best = Plan("query", expected, query=query.name, branches=tuple(branches))
        return best

    return solve(states, tuple(range(len(queries))), min(max_queries, len(queries)))


def one_step_voc(prior, payoffs, query: Query) -> Fraction:
    """Expected value of taking this query once, then acting, minus stop value.

    This returns a negative value when the query would be wasteful. The Bellman
    solver itself retains the option to stop and therefore never chooses it.
    """
    _check(prior, payoffs, (query,))
    before = solve_information_problem(prior, payoffs, (), 0).value
    groups: dict[str, list[str]] = {}
    for state, observation in query.observations:
        groups.setdefault(observation, []).append(state)
    after = -Fraction(query.cost)
    for support in groups.values():
        mass = sum((Fraction(prior[s]) for s in support), Fraction())
        posterior = {s: Fraction(prior[s]) / mass for s in support}
        restricted = {a: {s: Fraction(row[s]) for s in support} for a, row in payoffs.items()}
        after += mass * solve_information_problem(posterior, restricted, (), 0).value
    return after - before


def xor_query_fixture(cost: Fraction = Fraction(1, 10)):
    prior = {state: Fraction(1, 4) for state in ("00", "01", "10", "11")}
    payoffs = {
        str(action): {
            state: Fraction(int(action == (int(state[0]) ^ int(state[1]))))
            for state in prior
        }
        for action in (0, 1)
    }
    queries = tuple(
        Query(f"bit_{i}", cost, tuple((state, state[i]) for state in prior))
        for i in (0, 1)
    )
    return prior, payoffs, queries
