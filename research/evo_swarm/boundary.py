"""Exact elimination on a chain of overlapping two-source dependency groups."""
import itertools
import json
from fractions import Fraction as F

PRIOR = (F(3, 4), F(1, 4))
TRANSITION = ((F(9, 10), F(1, 10)), (F(1, 4), F(3, 4)))


def factor(i, left, right):
    # Each active group uses two adjacent source states. Given the complete
    # source path its task errors are independent with known rates.
    fault = ((F(1, 100), F(1, 8)), (F(1, 5), F(1, 2)))[left][right]
    return (1-fault)**(1 + i % 3)


def enumerate_paths(groups):
    safe = F()
    for path in itertools.product((0, 1), repeat=groups+1):
        weight = PRIOR[path[0]]
        for i, (left, right) in enumerate(zip(path, path[1:])):
            weight *= TRANSITION[left][right] * factor(i, left, right)
        safe += weight
    return safe


def eliminate(groups):
    safe, prior = PRIOR, PRIOR
    naive = F(1)
    for i in range(groups):
        def step(weights, with_factor):
            return tuple(sum(weights[l]*TRANSITION[l][r]*(factor(i, l, r) if with_factor else 1)
                             for l in (0, 1)) for r in (0, 1))
        naive *= sum(step(prior, True))
        safe = step(safe, True)
        prior = step(prior, False)
    return sum(safe), naive


if __name__ == "__main__":
    rows = []
    for n in (1, 2, 4, 8, 12, 128):
        safe, naive = eliminate(n)
        exhaustive = n <= 12
        if exhaustive and safe != enumerate_paths(n):
            raise ValueError("separator marginal disagrees with exhaustive path sum")
        if n > 1 and naive == safe:
            raise ValueError("dependence negative control failed")
        rows.append(dict(groups=n, boundary_entries=2, transfer_terms=4*n,
                         exhaustive_paths=2**(n+1) if exhaustive else None,
                         all_valid_fraction=str(safe), all_valid=float(safe),
                         product_of_group_marginals=float(naive),
                         exact_denominator_bits=safe.denominator.bit_length()))
    print(json.dumps(rows, indent=2))
