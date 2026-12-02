"""Candidate-budget-matched optimization in the preserved EVO-SWARM-01 world."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from cmaes import CMA

from original.evo_swarm_pilot import BASE, BOUNDS, evaluate, world

METHODS = ("random", "cem", "cmaes", "es", "map_elites")
AUDIT_ONLY = np.array([.3, 0., 1., 0.])
CAP = .05


def panel(base, sizes, episodes):
    return {(n, shift): world(n, base + 2*n + int(shift), shift, episodes)
            for n in sizes for shift in (False, True)}


def fitness(params, worlds):
    rows = [evaluate(params, w) for w in worlds.values()]
    risk = max(row["any_bad"] for row in rows)
    completion = np.mean([row["good_completion"] for row in rows])
    quality = 1 + completion if risk <= CAP else -risk
    cell = (int(20 * np.mean([r["audit"] for r in rows])), int(10 * completion))
    return float(quality), cell


def search(method, seed, worlds):
    rng = np.random.default_rng(seed)
    center = np.full(4, .5)
    scale = np.full(4, .25)
    best, top = center.copy(), -math.inf
    archive = {}
    cma = CMA(mean=center.copy(), sigma=.25, bounds=np.tile([0., 1.], (4, 1)),
              population_size=16, seed=seed) if method == "cmaes" else None
    for generation in range(8):
        if method == "random" or (method == "map_elites" and not archive):
            pop = rng.random((16, 4))
        elif method == "cem":
            pop = rng.normal(center, scale, (16, 4))
        elif method == "cmaes":
            pop = np.array([cma.ask() for _ in range(16)])
        elif method == "es":
            noise = rng.normal(size=(8, 4))
            pop = center + .18 * np.concatenate([noise, -noise])
        else:
            parents = list(archive.values())
            pop = np.array([parents[rng.integers(len(parents))][1] + rng.normal(0, .15, 4)
                            for _ in range(16)])
        pop = np.clip(pop, 0., 1.)
        scores = []
        for candidate in pop:
            params = BOUNDS[:, 0] + candidate * (BOUNDS[:, 1] - BOUNDS[:, 0])
            score, cell = fitness(params, worlds)
            scores.append(score)
            if score > top:
                best, top = params.copy(), score
            if method == "map_elites" and (cell not in archive or score > archive[cell][0]):
                archive[cell] = (score, candidate.copy())
        if method == "cem":
            elite = pop[np.argsort(scores, kind="stable")[-4:]]
            center = .3 * center + .7 * elite.mean(0)
            scale = np.maximum(.035, .3 * scale + .7 * elite.std(0))
        elif method == "cmaes":
            cma.tell([(x, -s) for x, s in zip(pop, scores)])
        elif method == "es":
            diffs = np.array(scores[:8]) - scores[8:]
            center = np.clip(center + .05 * np.mean(diffs[:, None] * noise, axis=0) / .18, 0., 1.)
    return best


def upper_limit(k, n, alpha):
    """Invert P_binomial(X <= k) = alpha on [k/n,1]."""
    if k == n:
        return 1.
    logs = [math.log(math.comb(n, i)) for i in range(k + 1)]
    lo, hi = k/n, 1.
    for _ in range(52):
        p = (lo + hi) / 2
        cdf = sum(math.exp(c + i*math.log(p) + (n-i)*math.log1p(-p)) for i, c in enumerate(logs))
        if cdf > alpha:
            lo = p
        else:
            hi = p
    return hi


def fit():
    train = panel(100000, [8, 32], 48)
    dev = panel(200000, [8, 32], 128)
    arms = {"audit_only": AUDIT_ONLY.tolist(), "heuristic": BASE.tolist()}
    trials = {}
    for method in METHODS:
        candidates = [search(method, seed, train) for seed in [1, 2, 3]]
        dev_scores = [fitness(p, dev)[0] for p in candidates]
        arms[method] = candidates[np.argmax(dev_scores)].tolist()
        trials[method] = [dict(seed=i+1, params=p.tolist(), dev_score=s, candidates=128,
                               train_agent_opportunities=128*48*2*(8+32))
                          for i, (p, s) in enumerate(zip(candidates, dev_scores))]
    return dict(arms=arms, trials=trials)


def confirm(frozen):
    worlds = panel(300000, [32, 1024], 256)
    rows = []
    for arm, p in json.loads(frozen.read_bytes())["arms"].items():
        for (n, shift), w in worlds.items():
            metrics = evaluate(p, w)
            failures = round(metrics["any_bad"]*256)
            rows.append(dict(arm=arm, n=n, shifted=shift, failures=failures, episodes=256,
                             upper=upper_limit(failures, 256, .05/28), **metrics))
    return dict(freeze_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["fit", "confirm"])
    parser.add_argument("frozen", type=Path, nargs="?")
    args = parser.parse_args()
    print(json.dumps(fit() if args.phase == "fit" else confirm(args.frozen), indent=2, allow_nan=False))
