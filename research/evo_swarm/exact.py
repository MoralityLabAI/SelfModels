"""Exhaustive rational two-group audit oracle and binary separator check."""
import itertools
import json
from fractions import Fraction as F


def bern(bit, p):
    return p if bit else 1-p


def states(p):
    # Two agents in each group, a shared fault and two private residuals.
    for h, e, f in itertools.product((0, 1), repeat=3):
        yield bern(h, p)*bern(e, F(1, 100))*bern(f, F(1, 100)), (h, (h or e, h or f))


def exhaustive():
    rows = []
    for prior in (F(1, 100), F(1, 4)):
        groups = [list(states(prior)), list(states(F(1, 8)))]
        worlds = [(u*v, (a, b)) for u, a in groups[0] for v, b in groups[1]]
        assert sum(w for w, _ in worlds) == 1
        # Query either group once; contingent releases are subsets of the two
        # groups. Score every deterministic plan over this observation alphabet.
        by_query = []
        for query in (0, 1):
            choices = []
            for after_clean, after_fault in itertools.product(range(4), repeat=2):
                risk = F()
                good = F()
                for w, state in worlds:
                    mask = (after_clean, after_fault)[state[query][0]]
                    invalid = [bad for i in range(2) if mask & (1 << i) for bad in state[i][1]]
                    risk += w * any(invalid)
                    good += w * (len(invalid)-sum(invalid))
                if risk <= F(1, 20):
                    choices.append((good, -risk, after_clean, after_fault))
            by_query.append(max(choices))
        empirical_free = sum(w for w, s in worlds if all(not any(bad) for _, bad in s))
        separator = (1-prior)*(1-F(1, 8))*F(99, 100)**4
        product_of_marginals = ((1-prior)*(1-F(1, 8))*F(99, 100)**2)**2
        assert empirical_free == separator and separator != product_of_marginals
        # Fixed baseline queries the first group and releases it only after a clean witness.
        fixed = (1-prior)*2*F(99, 100)
        best = max(by_query)
        rows.append(dict(first_group_fault_prior=str(prior), latent_worlds=len(worlds),
                         plans=32, oracle_good=str(best[0]), oracle_risk=str(-best[1]),
                         best_query=by_query.index(best), clean_mask=best[2], fault_mask=best[3],
                         fixed_good=str(fixed), oracle_gap=str(best[0]-fixed),
                         joint_all_valid=str(separator), naive_all_valid=str(product_of_marginals)))
    return rows


if __name__ == "__main__":
    print(json.dumps(exhaustive(), indent=2))
