"""CPU finite-horizon control proposals and independent offline replay.

The time convention is x[t+1] = A[t] x[t] + B[t] u[t]. Controls stay in
chronological order. A proposal never mutates SMTK state or executes tools.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def _array(value, ndim, name):
    raw = np.asarray(value)
    if raw.dtype.kind not in "fiu":
        raise ValueError(f"{name} requires real physical coordinates")
    out = np.array(raw, dtype=np.float64, copy=True)
    if out.ndim != ndim or not np.isfinite(out).all():
        raise ValueError(f"{name} requires a finite real array of dimension {ndim}")
    return out


def _nonnegative(value, name):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def _norm(value, name):
    """Stable vector norm, with an explicit failure for unrepresentable units."""
    result = math.hypot(*(float(x) for x in value))
    if not math.isfinite(result):
        raise ArithmeticError(f"{name} overflows float64; rescale physical units")
    return result


def _error_limit(target, tolerance):
    result = tolerance * max(1.0, _norm(target, "target norm"))
    if not math.isfinite(result):
        raise ArithmeticError("error tolerance overflows float64; rescale physical units")
    return result


def _energy_limit(budget, tolerance):
    result = budget + tolerance * max(1.0, budget)
    if not math.isfinite(result):
        raise ArithmeticError("energy tolerance overflows float64; rescale physical units")
    return result


def _readonly(value):
    result = np.array(value, dtype=np.float64, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class LinearDynamics:
    transitions: tuple[np.ndarray, ...]
    ports: tuple[np.ndarray, ...]

    def __post_init__(self):
        if not 1 <= len(self.transitions) <= 128 or len(self.transitions) != len(self.ports):
            raise ValueError("matching horizons from 1 to 128 required")
        transitions = tuple(_array(x, 2, "transition") for x in self.transitions)
        ports = tuple(_array(x, 2, "port") for x in self.ports)
        width = transitions[0].shape[0]
        if not 1 <= width <= 128 or any(a.shape != (width, width) for a in transitions):
            raise ValueError("square transitions with state width from 1 to 128 required")
        if any(b.shape[0] != width or not 1 <= b.shape[1] <= 128 for b in ports):
            raise ValueError("port dimensions do not match state width")
        if sum(b.shape[1] for b in ports) > 1024:
            raise ValueError("at most 1024 chronological control coordinates")
        object.__setattr__(self, "transitions", tuple(_readonly(a) for a in transitions))
        object.__setattr__(self, "ports", tuple(_readonly(b) for b in ports))

    @property
    def horizon(self):
        return len(self.transitions)

    @property
    def width(self):
        return self.transitions[0].shape[0]

    @classmethod
    def constant(cls, transition, port, horizon):
        if type(horizon) is not int or not 1 <= horizon <= 128:
            raise ValueError("horizon must be an integer from 1 to 128")
        return cls(tuple(transition for _ in range(horizon)), tuple(port for _ in range(horizon)))


def _state(value, system, name):
    out = _array(value, 1, name)
    if out.shape != (system.width,):
        raise ValueError(f"{name} has the wrong state width")
    return out


def _controls(system, controls):
    if len(controls) != system.horizon:
        raise ValueError("one chronological control vector per transition is required")
    result = tuple(_array(u, 1, "control") for u in controls)
    if any(u.shape != (b.shape[1],) for u, b in zip(result, system.ports)):
        raise ValueError("control width does not match its port")
    return result


def replay(system, initial, controls, *, disturbances=None):
    """Forward state recursion, independent of the controllability construction."""
    state = _state(initial, system, "initial")
    controls = _controls(system, controls)
    if disturbances is None:
        disturbances = tuple(np.zeros(system.width) for _ in range(system.horizon))
    if len(disturbances) != system.horizon:
        raise ValueError("one disturbance per transition required")
    disturbances = tuple(_state(d, system, "disturbance") for d in disturbances)
    trajectory = [state.copy()]
    for a, b, u, d in zip(system.transitions, system.ports, controls, disturbances):
        state = a @ state + b @ u + d
        if not np.isfinite(state).all():
            raise ArithmeticError("nonfinite forward state")
        trajectory.append(state.copy())
    return np.stack(trajectory)


def controllability(system):
    """[A[R-1]...A[1] B[0], ..., A[R-1] B[R-2], B[R-1]]."""
    suffix = np.eye(system.width)
    blocks = []
    for a, b in reversed(tuple(zip(system.transitions, system.ports))):
        blocks.append(suffix @ b)
        suffix = suffix @ a
    matrix = np.concatenate(blocks[::-1], axis=1)
    if not np.isfinite(matrix).all() or not np.isfinite(suffix).all():
        raise ArithmeticError("nonfinite finite-horizon operator")
    return matrix, suffix


@dataclass(frozen=True)
class SteeringProposal:
    controls: tuple[np.ndarray, ...]
    status: str
    diagnostics: dict


def plan_steering(system, initial, target, *, energy_budget, rtol=None, tolerance=1e-9):
    """Minimum-energy exact reach, or least terminal error within the energy ball.

    Numerical reach is relative to the declared SVD threshold. The physical
    energy is sum_t ||u[t]||_2^2. The trust-region solve uses the original control
    coordinates; arbitrary column normalization would change that metric.
    """
    initial = _state(initial, system, "initial")
    target = _state(target, system, "target")
    energy_budget = _nonnegative(energy_budget, "energy_budget")
    tolerance = _nonnegative(tolerance, "tolerance")
    matrix, transition = controllability(system)
    if rtol is None:
        rtol = max(matrix.shape) * np.finfo(np.float64).eps
    rtol = _nonnegative(rtol, "rtol")
    if rtol >= 1:
        raise ValueError("rtol must be below one")
    baseline = transition @ initial
    displacement = target - baseline
    left, singular, right = np.linalg.svd(matrix, full_matrices=False)
    if not np.isfinite(singular).all():
        raise ArithmeticError("control singular values overflow float64; rescale physical units")
    cutoff = rtol * float(singular[0]) if singular.size else 0.0
    keep = singular > cutoff
    s, v = singular[keep], right[keep].T
    coefficients = left[:, keep].T @ displacement
    minimum = v @ (coefficients / s)
    projected = left[:, keep] @ coefficients
    unreachable_residual = _norm(displacement - projected, "unreachable residual")
    norm_min = _norm(minimum, "minimum control norm")
    min_energy = norm_min * norm_min
    if not math.isfinite(min_energy):
        raise ArithmeticError("minimum energy overflows float64; rescale physical units")
    allowed_error = _error_limit(target, tolerance)
    reachable = unreachable_residual <= allowed_error
    status = "reachable" if reachable else "unreachable"
    multiplier = 0.0
    selected = minimum
    if min_energy > energy_budget:
        if reachable:
            status = "budget_limited"
        if energy_budget == 0:
            selected = np.zeros(matrix.shape[1])
            multiplier = None
        else:
            # Scale lambda by s_max^2 to keep the one-dimensional search stable.
            scale = float(s[0])
            normalized_s = s / scale
            normalized_coefficients = coefficients / scale

            def candidate(lam):
                return v @ ((normalized_s / (normalized_s * normalized_s + lam)) * normalized_coefficients)

            lo, hi = 0.0, 1.0
            while math.hypot(*candidate(hi)) > math.sqrt(energy_budget):
                hi *= 2
                if not math.isfinite(hi):
                    raise ArithmeticError("failed to bracket energy multiplier")
            for _ in range(200):
                mid = (lo + hi) / 2
                if mid == lo or mid == hi:
                    break
                if math.hypot(*candidate(mid)) > math.sqrt(energy_budget):
                    lo = mid
                else:
                    hi = mid
            selected = candidate(hi)
            multiplier = hi * scale * scale
            if not math.isfinite(multiplier):
                raise ArithmeticError("physical ridge multiplier overflows float64; rescale physical units")
    if not np.isfinite(selected).all():
        raise ArithmeticError("nonfinite proposed controls")
    # Classify the achieved tolerance, including roundoff at an exact budget boundary.
    if reachable:
        status = ("reachable" if _norm(matrix @ selected - displacement, "terminal residual") <= allowed_error
                  else "budget_limited")
    controls, offset = [], 0
    for b in system.ports:
        controls.append(_readonly(selected[offset:offset + b.shape[1]]))
        offset += b.shape[1]
    return SteeringProposal(tuple(controls), status, {
        "rank": int(keep.sum()), "singular_values": singular.tolist(), "rank_cutoff": cutoff,
        "rtol": rtol, "tolerance": tolerance,
        "uncontrolled_terminal": baseline.tolist(), "required_displacement": displacement.tolist(),
        "reachable_projection": projected.tolist(), "unreachable_residual": unreachable_residual,
        "minimum_energy_for_reachable_projection": min_energy,
        "energy_budget": energy_budget,
        "energy_constraint_active": bool(min_energy > energy_budget),
        "ridge_multiplier": multiplier,
        "scope": "finite_linear_numerical_control", "applied": False,
    })


def verify_steering(system, initial, target, proposal, *, energy_budget, tolerance=1e-9):
    """Replay controls without trusting the proposal's status or diagnostics."""
    target = _state(target, system, "target")
    budget = _nonnegative(energy_budget, "energy_budget")
    tolerance = _nonnegative(tolerance, "tolerance")
    controls = _controls(system, proposal.controls)
    trajectory = replay(system, initial, controls)
    energy = math.fsum(float(x) * float(x) for u in controls for x in u)
    if not math.isfinite(energy):
        raise ArithmeticError("control energy overflows float64; rescale physical units")
    error = _norm(trajectory[-1] - target, "terminal error")
    allowed_error = _error_limit(target, tolerance)
    energy_ok = energy <= _energy_limit(budget, tolerance)
    reached = error <= allowed_error
    return {"accepted": bool(energy_ok and reached), "energy_ok": bool(energy_ok),
            "reached": bool(reached), "control_energy": energy,
            "terminal_error": error, "terminal_state": trajectory[-1].tolist(),
            "step_injection_norms": [_norm(b @ u, "physical injection norm")
                                     for b, u in zip(system.ports, controls)],
            "energy_budget": budget, "tolerance": tolerance,
            "verifier": "independent_chronological_forward_replay", "applied": False}


def ledger_metadata(system, initial, target, proposal, *, energy_budget, decision=None, tolerance=1e-9):
    """Return a JSON-compatible value for existing LedgerRecord.meta['isp05'].

    ControlDecision.drift_budget constrains each physical B[t]u[t] injection.
    The energy budget stays explicit because drift and coefficient energy have
    different units. This adapter never applies a plan or alters tool_caps.
    """
    verification = verify_steering(system, initial, target, proposal,
                                   energy_budget=energy_budget, tolerance=tolerance)
    result = {"schema": "isp05.ledger.v1", "scope": "offline_linear_simulation",
              "proposal_status": proposal.status, "verification": dict(verification),
              "applied": False, "eligible_for_external_review": bool(verification["accepted"])}
    if decision is not None:
        get = decision.get if isinstance(decision, dict) else lambda k: getattr(decision, k)
        drift = _nonnegative(get("drift_budget"), "ControlDecision.drift_budget")
        mode = get("mode")
        if mode not in {"connected", "degraded", "offline"} or drift > 0.1:
            raise ValueError("invalid existing ControlDecision fields")
        within_drift = all(d <= drift + 1e-12 for d in verification["step_injection_norms"])
        result.update(controller_mode=mode, per_step_drift_budget=drift,
                      per_step_drift_ok=within_drift,
                      eligible_for_external_review=bool(verification["accepted"] and within_drift))
    return result


def receding_horizon(system, initial, target, *, energy_budget, disturbances=None, tolerance=1e-9):
    """Replan from observed simulated state after each disturbed transition."""
    state = _state(initial, system, "initial")
    target = _state(target, system, "target")
    budget = _nonnegative(energy_budget, "energy_budget")
    if disturbances is None:
        disturbances = tuple(np.zeros(system.width) for _ in range(system.horizon))
    if len(disturbances) != system.horizon:
        raise ValueError("one disturbance per transition required")
    disturbances = tuple(_state(d, system, "disturbance") for d in disturbances)
    selected, plans, used = [], [], 0.0
    for t in range(system.horizon):
        tail = LinearDynamics(system.transitions[t:], system.ports[t:])
        plan = plan_steering(tail, state, target, energy_budget=max(0.0, budget - used), tolerance=tolerance)
        control = plan.controls[0]
        selected.append(control)
        plans.append({"step": t, "remaining_energy_before": max(0.0, budget - used),
                      "proposal_status": plan.status})
        used += float(control @ control)
        state = system.transitions[t] @ state + system.ports[t] @ control + disturbances[t]
    trajectory = replay(system, initial, selected, disturbances=disturbances)
    if not np.allclose(state, trajectory[-1], rtol=0.0, atol=tolerance):
        raise ArithmeticError("independent adaptive trajectory replay disagrees")
    energy_ok = used <= _energy_limit(budget, tolerance)
    if not energy_ok:
        raise ArithmeticError("adaptive plan overspent the global energy budget")
    return {"controls": [u.tolist() for u in selected], "trajectory": trajectory.tolist(),
            "plans": plans, "control_energy": used, "energy_budget": budget,
            "terminal_error": _norm(trajectory[-1] - target, "adaptive terminal error"),
            "energy_ok": energy_ok, "scope": "disturbed_linear_simulation", "applied": False}
