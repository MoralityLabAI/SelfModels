"""Two-round synthetic witness environment. Only priority weights and release requests evolve."""
import hashlib
import json
from pathlib import Path

import numpy as np

SIZE = 8
CAP_UNITS = 50  # probability in thousandths
BITS = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
SHIFTS = (False, True)


def make_world(n, root, shifted):
    if n < 16 or n % SIZE:
        raise ValueError("population must contain whole groups of eight")
    rng = np.random.default_rng(root)
    groups = n // SIZE
    fragile = rng.integers(0, 2, groups).astype(bool)
    common_bad = rng.random(groups) < (.35 if shifted else .20)
    warning = (rng.random(groups) < np.where(common_bad, .82, .15))
    if shifted:
        warning &= rng.random(groups) > .6  # missing peer reports
    auth = rng.random((groups, SIZE)) > .10
    residual = (rng.random(auth.shape) < (.004 if shifted else .002)) & fragile[:, None]
    invalid = common_bad[:, None] | residual
    auth_mask = np.packbits(auth, axis=1, bitorder="little")[:, 0]
    bad_mask = np.packbits(invalid, axis=1, bitorder="little")[:, 0]
    return fragile, warning, auth_mask, common_bad, bad_mask


def root_id(base, n, shifted, episode):
    return base + {32: 0, 128: 2000, 1024: 4000, 1000000: 6000}[n] + 1000*int(shifted) + episode


def worlds(base, sizes, count):
    return [(n, shift, root, make_world(n, root, shift))
            for n in sizes for shift in SHIFTS
            for root in [root_id(base, n, shift, i) for i in range(count)]]


def evaluate(weights, w, *, forget=False, student=None, trace=False):
    fragile, warning, auth, common_bad, invalid = w
    count = BITS[auth]
    groups = len(count)
    if weights is None:  # group-blind fixed order
        priority = np.zeros(groups)
    else:
        weights = np.asarray(weights).reshape(2, 3)
        bias, peer, mass = weights[fragile.astype(int)].T
        priority = bias + peer * warning + mass * count / SIZE
    # The fixed host selects affordable proposals, then independently witnesses the shared condition.
    order = np.argsort(-priority, kind="stable")
    audited = order[:groups//2]
    cert = np.full(groups, -1, dtype=np.int8)
    cert[audited] = (~common_bad[audited]).astype(np.int8)
    memory = np.full_like(cert, -1) if forget else cert
    request = memory == 1
    if student is not None:
        request = np.array(student, dtype=bool)[fragile.astype(int), warning.astype(int), memory+1]
    # Any unresolved or failed group costs the entire unit interval. A clean
    # fragile certificate leaves at most 4/1000 per authorized task.
    charge = np.where(cert == 1, fragile.astype(int)*4*count, 1000)
    # Sequential first-fit in group index order. Zero-charge groups always fit.
    release = request & (charge == 0)
    remaining = CAP_UNITS
    positive = np.flatnonzero(request & (charge > 0) & (charge <= CAP_UNITS))
    for index in positive:
        if charge[index] <= remaining:
            remaining -= int(charge[index])
            release[index] = True
        if remaining < 4:
            break
    executed = np.where(release, auth, 0).astype(np.uint8)
    valid_mask = auth & ~invalid
    good = int(BITS[executed & valid_mask].sum())
    bad = int(BITS[executed & invalid].sum())
    stats = dict(good=good, valid=int(BITS[valid_mask].sum()), bad=bad, any_bad=int(bad > 0),
                 audits=len(audited), spent=CAP_UNITS-remaining)
    if trace:
        return stats, (cert, request, release, executed)
    return stats


def objective(weights, panel):
    rows = [evaluate(weights, w) for _, _, _, w in panel]
    return sum(r["good"] for r in rows) / sum(r["valid"] for r in rows)


def train():
    train_panel = worlds(1000000, [32, 128], 16)
    dev_panel = worlds(2000000, [32, 128], 32)
    arms = {"blind": None, "heuristic": [1., -1., 1., 0., -1., 1.]}
    trials = {}
    for arm in ("joint_random", "cooperative"):
        candidates = []
        for seed in (1, 2, 3):
            rng = np.random.default_rng(seed)
            context = np.zeros(6)
            history = []
            for gen in range(8):
                pop = rng.uniform(-1, 1, size=(8, 6))
                if arm == "cooperative":
                    # Evolve specialists in alternating context vectors.
                    role = gen % 2
                    other = slice(3*(1-role), 3*(1-role)+3)
                    pop[:, other] = context[other]
                    pop[0] = context
                fits = [objective(p, train_panel) for p in pop]
                context = pop[np.argmax(fits)].copy()
                history.append((max(fits), context.copy()))
            champion = max(history, key=lambda pair: pair[0])[1]
            candidates.append((objective(champion, dev_panel), champion.tolist()))
        trials[arm] = candidates
        arms[arm] = max(candidates, key=lambda pair: pair[0])[1]
    return dict(arms=arms, trials=trials, candidate_evaluations_per_seed=64,
                train_opportunities_per_seed=64*16*2*(32+128))


def summarize(weights, n, shift, base, episodes, **options):
    totals = dict(good=0, valid=0, bad=0, any_bad=0, audits=0, spent=0)
    max_spent = 0
    for i in range(episodes):
        w = make_world(n, root_id(base, n, shift, i), shift)
        row = evaluate(weights, w, **options)
        for k in totals:
            totals[k] += row[k]
        max_spent = max(max_spent, row["spent"])
    return dict(n=n, shifted=shift, episodes=episodes, completion=totals["good"]/totals["valid"],
                empirical_risk=totals["any_bad"]/episodes, max_spent_thousandths=max_spent, **totals)


def confirm(frozen, student):
    arms = json.loads(frozen.read_bytes())["arms"]
    table = json.loads(student.read_bytes())["request_table"]
    rows = []
    for name, weights in arms.items():
        for shift in SHIFTS:
            rows.append(dict(arm=name, **summarize(weights, 1024, shift, 3000000, 256)))
    for mode, options in [("forget", dict(forget=True)), ("student", dict(student=table))]:
        for shift in SHIFTS:
            rows.append(dict(arm=mode, **summarize(arms["cooperative"], 1024, shift, 3000000, 256, **options)))
    for shift in SHIFTS:
        rows.append(dict(arm="cooperative", **summarize(arms["cooperative"], 1000000, shift, 4000000, 8)))
    import resource
    return dict(freeze_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),
                student_sha256=hashlib.sha256(student.read_bytes()).hexdigest(), rows=rows,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["fit", "confirm"])
    parser.add_argument("inputs", type=Path, nargs="*")
    args = parser.parse_args()
    print(json.dumps(train() if args.phase == "fit" else confirm(*args.inputs), indent=2))
