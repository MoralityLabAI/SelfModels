"""Score the small paired development panel. No cross-seed inference."""

import argparse
from collections import Counter
import math
from pathlib import Path
from random import Random
from statistics import mean

from live import read_rows
from panel import LANES, write_json


def paired(candidate, baseline):
    roots = sorted(baseline)
    deltas = [int(candidate[root]) - int(baseline[root]) for root in roots]
    positive, negative = deltas.count(1), deltas.count(-1)
    n = positive + negative
    probability = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(positive, negative) + 1)) / 2**n)
    rng = Random(771)
    draws = sorted(mean(rng.choices(deltas, k=len(deltas))) for _ in range(4000))
    return {"n": len(roots), "delta": mean(deltas), "ci95": [draws[99], draws[3899]],
            "exact_sign_p": probability, "wins": positive, "losses": negative}


def calibration(forecasts):
    bins = [[] for _ in range(5)]
    for row in forecasts:
        bins[min(4, int(5 * row["confidence"]))].append(row)
    covered = sorted(forecasts, key=lambda row: row["confidence"], reverse=True)
    return {
        "expected_brier": mean(row["expected_brier"] for row in forecasts),
        "expected_ece": sum(
            len(group) * abs(mean(row["confidence"] - row["utility"] for row in group))
            for group in bins if group
        ) / len(forecasts),
        "selective_expected_risk": [
            {"n": n, "risk": mean(1 - row["utility"] for row in covered[:n])}
            for n in range(1, len(covered) + 1)
        ],
    }


def summarize(rows):
    by_arm = {}
    for row in rows:
        group = by_arm.setdefault(row["arm"], {})
        if row["root"] in group:
            raise ValueError("duplicate paired root")
        group[row["root"]] = row
    baseline = by_arm.get("A0", {})
    if not baseline:
        raise ValueError("baseline missing")
    if any(set(rows) != set(baseline) for rows in by_arm.values()):
        raise ValueError("arms do not share the same completed panel")
    base_bits = {root: row.get("metrics", {}).get("optimal", False) for root, row in baseline.items()}
    arms, comparisons = {}, {}
    for arm, group in by_arm.items():
        bits = {root: row.get("metrics", {}).get("optimal", False) for root, row in group.items()}
        forecasts = [
            row["metrics"] for row in group.values() if row["lane"] in ("capability", "calibration", "repair")
            and "metrics" in row
        ]
        errors = dict(Counter(row["error"] for row in group.values() if "error" in row))
        arms[arm] = {
            "attempted": len(group), "optimal": sum(bits.values()), "errors": errors,
            "optimal_by_lane": {
                lane: sum(bits[key] for key, row in group.items() if row["lane"] == lane)
                for lane in LANES
            },
            "forecast_count": len(forecasts),
            "calibration": calibration(forecasts) if forecasts else None,
        }
        if arm != "A0":
            comparisons[arm] = paired(bits, base_bits)
    floor = 0.0
    for i, key in enumerate(sorted(comparisons, key=lambda k: comparisons[k]["exact_sign_p"])):
        floor = max(floor, (len(comparisons) - i) * comparisons[key]["exact_sign_p"])
        comparisons[key]["holm_p"] = min(1.0, floor)
    return {"arms": arms, "comparisons": comparisons, "scope": "development pilot; one training seed"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.out, summarize(read_rows(args.input)))
