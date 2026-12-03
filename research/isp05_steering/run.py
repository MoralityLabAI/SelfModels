"""Replay ISP-05 under a one-GiB address-space cap and a 25-second deadline."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "smtk_starter_repo/src"))


def experiment():
    import numpy as np
    from smtk.steering import (
        LinearDynamics,
        ledger_metadata,
        plan_steering,
        receding_horizon,
        replay,
        verify_steering,
    )

    rows = []
    for horizon in (1, 2, 4, 8):
        system = LinearDynamics.constant(np.eye(2), np.eye(2), horizon)
        initial, target = [0.2, -0.1], [1.2, 0.4]
        exact_energy = 1.25 / horizon
        for scale in (0, 0.25, 1, 2):
            budget = exact_energy * scale
            proposal = plan_steering(system, initial, target, energy_budget=budget)
            receipt = verify_steering(system, initial, target, proposal, energy_budget=budget)
            rows.append({"case": f"identity-R{horizon}-budget{scale}", "horizon": horizon,
                         "proposal_status": proposal.status, "diagnostics": proposal.diagnostics,
                         "verification": receipt, "analytic_minimum_energy": exact_energy,
                         "last_step_only_energy": 1.25})
    system = LinearDynamics.constant(np.eye(2), [[1], [0]], 3)
    proposal = plan_steering(system, [0, 0], [1, 1], energy_budget=2)
    rows.append({"case": "unreachable-coordinate", "proposal_status": proposal.status,
                 "diagnostics": proposal.diagnostics,
                 "verification": verify_steering(system, [0, 0], [1, 1], proposal, energy_budget=2)})
    system = LinearDynamics((np.array([[1, 1], [0, 1]]), np.array([[0, 1], [-1, 0]])),
                            (np.array([[1], [0]]), np.eye(2)))
    proposal = plan_steering(system, [1, -1], [2, 2], energy_budget=20)
    rows.append({"case": "noncommuting-time-varying", "proposal_status": proposal.status,
                 "diagnostics": proposal.diagnostics,
                 "verification": verify_steering(system, [1, -1], [2, 2], proposal, energy_budget=20)})
    system = LinearDynamics.constant(np.eye(2), np.eye(2), 4)
    disturbances = ([0.2, -0.1], [0, 0], [0, 0], [0, 0])
    proposal = plan_steering(system, [0, 0], [1, -0.5], energy_budget=2)
    fixed = replay(system, [0, 0], proposal.controls, disturbances=disturbances)
    adaptive = receding_horizon(system, [0, 0], [1, -0.5], energy_budget=2, disturbances=disturbances)
    summary = {"schema": "isp05.v1", "evidence": "constructed_finite_linear_simulations",
               "cases": len(rows), "learned_models_evaluated": 0, "training_updates": 0,
               "native_system_mutations": 0,
               "statuses": {status: sum(row["proposal_status"] == status for row in rows)
                            for status in ("reachable", "budget_limited", "unreachable")},
               "verified_reaches": sum(row["verification"]["accepted"] for row in rows),
               "energy_budget_violations": sum(not row["verification"]["energy_ok"] for row in rows),
               "maximum_analytic_energy_error": max(abs(row["diagnostics"]["minimum_energy_for_reachable_projection"]
                                                        - row["analytic_minimum_energy"])
                                                     for row in rows if "analytic_minimum_energy" in row),
               "adaptive": {"open_loop_terminal_error": float(np.linalg.norm(fixed[-1] - [1, -0.5])),
                            **adaptive},
               "ledger_adapter": ledger_metadata(system, [0, 0], [1, -0.5], proposal, energy_budget=2,
                                                    decision={"mode": "offline", "drift_budget": 0.1}),
               "python": platform.python_version(), "numpy": np.__version__}
    if summary["energy_budget_violations"] or summary["maximum_analytic_energy_error"] > 1e-12:
        raise AssertionError("control verification failed")
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        import resource
        if resource.getrlimit(resource.RLIMIT_AS) != (1024**3, 1024**3):
            raise RuntimeError("worker requires the launcher's active 1-GiB address-space cap")
        if resource.getrlimit(resource.RLIMIT_CPU) != (20, 20):
            raise RuntimeError("worker requires the launcher's active CPU cap")
        started = time.monotonic()
        summary, rows = experiment()
        summary.update(elapsed_seconds=time.monotonic() - started,
                       peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                       resource_caps={"address_space_mib": 1024, "cpu_seconds": 20, "wall_seconds": 25})
        print(json.dumps({"summary": summary, "cases": rows}, allow_nan=False))
        return
    if args.output is None:
        parser.error("--output is required")
    if os.name != "posix" or sys.platform == "darwin":
        parser.error("this launcher requires Linux RLIMIT_AS; use a Linux CPU runner")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("output must be new or empty")

    def limits():
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (1024**3, 1024**3))
        resource.setrlimit(resource.RLIMIT_CPU, (20, 20))

    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    run = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker"],
                         env=env, capture_output=True, text=True, timeout=25, preexec_fn=limits, check=False)
    if run.returncode:
        sys.stderr.write(run.stderr)
        raise SystemExit(run.returncode)
    payload = json.loads(run.stdout)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(payload["summary"], indent=2) + "\n")
    (args.output / "cases.jsonl").write_text("".join(json.dumps(row) + "\n" for row in payload["cases"]))
    manifest = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in args.output.iterdir()}
    sources = [*Path(__file__).parent.glob("*.py"), ROOT / "smtk_starter_repo/src/smtk/steering.py"]
    manifest["source_sha256"] = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in sources}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
