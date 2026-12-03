import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "smtk_starter_repo/src"))
from smtk.steering import (
    LinearDynamics,
    SteeringProposal,
    controllability,
    ledger_metadata,
    plan_steering,
    receding_horizon,
    replay,
    verify_steering,
)


def test_minimum_energy_identity_has_equal_controls():
    system = LinearDynamics.constant(np.eye(2), np.eye(2), 4)
    proposal = plan_steering(system, [0, 0], [1, 2], energy_budget=2)
    for control in proposal.controls:
        assert np.allclose(control, [0.25, 0.5])
    assert proposal.diagnostics["minimum_energy_for_reachable_projection"] == pytest.approx(1.25)
    assert verify_steering(system, [0, 0], [1, 2], proposal, energy_budget=2)["accepted"]


def test_nonzero_initial_state_subtracts_free_evolution():
    system = LinearDynamics.constant([[2]], [[1]], 2)
    proposal = plan_steering(system, [3], [13], energy_budget=1)
    assert proposal.diagnostics["uncontrolled_terminal"] == [12]
    assert proposal.controls[0][0] == pytest.approx(2 / 5)
    assert proposal.controls[1][0] == pytest.approx(1 / 5)
    assert verify_steering(system, [3], [13], proposal, energy_budget=1)["accepted"]


def test_time_varying_noncommuting_transitions_and_variable_ports():
    a0 = np.array([[1, 1], [0, 1]])
    a1 = np.array([[0, 1], [-1, 0]])
    b0 = np.array([[1], [0]])
    b1 = np.eye(2)
    system = LinearDynamics((a0, a1), (b0, b1))
    matrix, transition = controllability(system)
    assert np.array_equal(matrix, np.concatenate((a1 @ b0, b1), axis=1))
    assert np.array_equal(transition, a1 @ a0)
    controls = ([2], [3, 4])
    trajectory = replay(system, [1, -1], controls)
    assert np.allclose(trajectory[-1], transition @ [1, -1] + matrix @ [2, 3, 4])
    proposal = plan_steering(system, [1, -1], [2, 2], energy_budget=100)
    assert verify_steering(system, [1, -1], [2, 2], proposal, energy_budget=100)["accepted"]


def test_reverse_control_order_is_caught():
    system = LinearDynamics.constant([[2]], [[1]], 2)
    proposal = plan_steering(system, [0], [1], energy_budget=1)
    wrong = SteeringProposal(tuple(reversed(proposal.controls)), "reachable", {"claimed_energy": 0})
    assert not verify_steering(system, [0], [1], wrong, energy_budget=1)["accepted"]


def test_unreachable_projection_and_zero_port():
    system = LinearDynamics.constant(np.eye(2), [[1], [0]], 3)
    proposal = plan_steering(system, [0, 0], [1, 1], energy_budget=10)
    assert proposal.status == "unreachable"
    assert proposal.diagnostics["unreachable_residual"] == pytest.approx(1)
    assert np.allclose(proposal.diagnostics["reachable_projection"], [1, 0])
    assert not verify_steering(system, [0, 0], [1, 1], proposal, energy_budget=10)["accepted"]
    empty = LinearDynamics.constant([[1]], [[0]], 2)
    proposal = plan_steering(empty, [0], [1], energy_budget=0)
    assert proposal.status == "unreachable"


def test_energy_ball_uses_optimal_ridge_and_obeys_budget():
    system = LinearDynamics.constant(np.zeros((2, 2)), [[2, 0], [0, 1]], 1)
    proposal = plan_steering(system, [0, 0], [1, 1], energy_budget=0.1)
    assert proposal.status == "budget_limited"
    u = proposal.controls[0]
    assert float(u @ u) == pytest.approx(0.1)
    matrix = system.ports[0]
    multiplier = proposal.diagnostics["ridge_multiplier"]
    assert np.allclose(matrix.T @ (matrix @ u - [1, 1]) + multiplier * u, 0)
    # Compare to all 720 sampled directions on the same physical energy circle.
    error = np.linalg.norm(matrix @ u - [1, 1])
    for angle in np.linspace(0, 2 * np.pi, 720):
        candidate = np.sqrt(0.1) * np.array([np.cos(angle), np.sin(angle)])
        assert error <= np.linalg.norm(matrix @ candidate - [1, 1]) + 1e-10


def test_weak_direction_rank_threshold_is_explicit():
    system = LinearDynamics.constant(np.zeros((2, 2)), [[1, 0], [0, 2.0**-80]], 1)
    proposal = plan_steering(system, [0, 0], [0, 1], energy_budget=2.0**162)
    assert proposal.status == "unreachable"
    assert proposal.diagnostics["rank"] == 1
    full = plan_steering(system, [0, 0], [0, 1], energy_budget=2.0**162, rtol=0)
    assert full.status == "reachable"
    assert verify_steering(system, [0, 0], [0, 1], full, energy_budget=2.0**162)["accepted"]


def test_zero_budget_and_already_at_target():
    system = LinearDynamics.constant([[1]], [[1]], 2)
    proposal = plan_steering(system, [1], [1], energy_budget=0)
    assert verify_steering(system, [1], [1], proposal, energy_budget=0)["accepted"]
    blocked = plan_steering(system, [0], [1], energy_budget=0)
    assert blocked.status == "budget_limited"
    assert all(float(u[0]) == 0 for u in blocked.controls)


def test_extreme_finite_scale_has_stable_replay_and_fails_unrepresentable_ridge():
    system = LinearDynamics.constant([[0]], [[1e200]], 1)
    with pytest.raises(ArithmeticError, match="physical ridge multiplier"):
        plan_steering(system, [0], [1e200], energy_budget=0.25)
    partial = SteeringProposal((np.array([0.5]),), "reachable", {})
    report = verify_steering(system, [0], [1e200], partial, energy_budget=0.25)
    assert report["energy_ok"]
    assert not report["accepted"]
    assert report["terminal_error"] == pytest.approx(5e199)
    assert report["step_injection_norms"] == [5e199]
    json.dumps(report, allow_nan=False)
    full = plan_steering(system, [0], [1e200], energy_budget=1)
    assert full.status == "reachable"
    json.dumps(full.diagnostics, allow_nan=False)
    assert verify_steering(system, [0], [1e200], full, energy_budget=1)["accepted"]
    adaptive = receding_horizon(system, [0], [1e200], energy_budget=1, disturbances=([1e199],))
    assert adaptive["terminal_error"] == pytest.approx(1e199)
    json.dumps(adaptive, allow_nan=False)


def test_ledger_replays_and_checks_each_physical_drift():
    system = LinearDynamics.constant([[1]], [[10]], 2)
    proposal = plan_steering(system, [0], [0.1], energy_budget=1)
    meta = ledger_metadata(system, [0], [0.1], proposal, energy_budget=1,
                           decision={"mode": "offline", "drift_budget": 0.03})
    assert meta["verification"]["accepted"]
    assert not meta["per_step_drift_ok"]
    assert not meta["eligible_for_external_review"]
    assert not meta["applied"]
    forged = SteeringProposal((np.array([10.0]), np.array([10.0])), "reachable", {})
    meta = ledger_metadata(system, [0], [0.1], forged, energy_budget=1)
    assert not meta["eligible_for_external_review"]


def test_adaptive_replanning_uses_observed_state_and_remaining_energy():
    system = LinearDynamics.constant(np.eye(2), np.eye(2), 4)
    disturbances = ([0.2, -0.1], [0, 0], [0, 0], [0, 0])
    open_loop = plan_steering(system, [0, 0], [1, -0.5], energy_budget=2)
    baseline = replay(system, [0, 0], open_loop.controls, disturbances=disturbances)
    adaptive = receding_horizon(system, [0, 0], [1, -0.5], energy_budget=2,
                                disturbances=disturbances)
    assert np.linalg.norm(baseline[-1] - [1, -0.5]) > 0.2
    assert adaptive["terminal_error"] < 1e-9
    assert adaptive["control_energy"] <= 2
    assert adaptive["plans"][1]["remaining_energy_before"] < 2


@pytest.mark.parametrize("bad", [-1, float("nan"), float("inf")])
def test_budget_validation(bad):
    system = LinearDynamics.constant([[1]], [[1]], 1)
    with pytest.raises(ValueError):
        plan_steering(system, [0], [1], energy_budget=bad)


def test_shape_and_finite_validation():
    with pytest.raises(ValueError):
        LinearDynamics.constant(np.array([[1j]]), [[1]], 1)
    with pytest.raises(ValueError):
        LinearDynamics.constant([["1"]], [[1]], 1)
    with pytest.raises(ValueError):
        LinearDynamics.constant([[1, 2]], [[1]], 1)
    with pytest.raises(ValueError):
        LinearDynamics.constant([[1]], [[float("nan")]], 1)
    with pytest.raises(ValueError):
        LinearDynamics.constant([[1]], [[1]], 0)
    system = LinearDynamics.constant([[1]], [[1]], 1)
    with pytest.raises(ValueError):
        replay(system, [0], [[1, 2]])
