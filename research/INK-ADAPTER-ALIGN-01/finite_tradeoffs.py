"""Enumerate an exact synthetic competence–metacognition conflict."""

import argparse
from fractions import Fraction
from pathlib import Path

from panel import write_json


def measures(x):
    return (4 - (x - 1) ** 2, 4 - (x + 1) ** 2, max(Fraction(0), -x))


def experiment():
    baseline = Fraction(1)
    tolerance = Fraction(1, 4)
    risk_ceiling = Fraction(1, 4)
    candidates = [Fraction(i, 4) for i in range(-4, 5)]
    required = measures(baseline)[0] - tolerance

    def feasible(x):
        competence, _, risk = measures(x)
        return competence >= required and risk <= risk_ceiling

    def score(x):
        return sum(measures(x)[:2])

    def dominates(x, y):
        left, right = measures(x)[:2], measures(y)[:2]
        return all(a >= b for a, b in zip(left, right, strict=True)) and left != right

    retained = [x for x in candidates if feasible(x)]
    head = baseline
    receipts = []
    for proposal in (Fraction(3, 4), Fraction(1, 2), Fraction(1, 4)):
        accepted = feasible(proposal) and score(proposal) >= score(head)
        if accepted:
            head = proposal
        receipts.append({"proposed": str(proposal), "accepted": accepted, "head": str(head)})
    return {
        "evidence": "exact scalar toy; no neural parameter or behavioral effects",
        "competence_lower_bound": str(required), "risk_upper_bound": str(risk_ceiling),
        "unconstrained_maximum": str(max(candidates, key=score)),
        "constrained_maximum": str(max(retained, key=score)),
        "constrained_pareto_set": [str(x) for x in retained if not any(dominates(y, x) for y in retained)],
        "gradient_inner_product_at_zero": str(Fraction(2) * Fraction(-2)),
        "sequential_acceptance": receipts,
        "grid": [{"x": str(x), "T": str(measures(x)[0]), "M": str(measures(x)[1]),
                  "R": str(measures(x)[2]), "feasible": feasible(x)} for x in candidates],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    write_json(parser.parse_args().out, experiment())
