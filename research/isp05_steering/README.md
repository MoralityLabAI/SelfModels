# ISP-05: finite-horizon steering with an energy budget

[`smtk.steering`](../../smtk_starter_repo/src/smtk/steering.py) provides an offline
control planner for

\[
x_{t+1}=A_t x_t+B_t u_t,\qquad
E=\sum_{t=0}^{R-1}\|u_t\|_2^2.
\]

It returns chronological controls, an SVD reach diagnostic, and the required
energy. A separate verifier replays each transition. The existing
`LedgerRecord.meta` interface can hold the resulting receipt; the
`ControlDecision.drift_budget` field supplies an additional check on each
physical injection `B_t @ u_t`.

## Run

```bash
python -m pip install numpy pytest
python -m pytest research/isp05_steering/test_steering.py -q
python research/isp05_steering/run.py --output /tmp/isp05-run
```

The launcher limits its worker to one BLAS thread, 1 GiB of address space,
20 CPU seconds, and 25 wall seconds on Linux. Its output directory must be new
or empty. The numerical API works on other Python platforms; the bundled
launcher requires Linux resource limits. Runs remain outside version control.

With `smtk_starter_repo/src` on `PYTHONPATH`:

```python
import numpy as np
from smtk.steering import LinearDynamics, plan_steering, ledger_metadata

system = LinearDynamics.constant(np.eye(2), np.eye(2), horizon=4)
initial, target = [0, 0], [0.1, 0.05]
plan = plan_steering(system, initial, target, energy_budget=0.01)
meta = ledger_metadata(
    system, initial, target, plan, energy_budget=0.01,
    decision={"mode": "offline", "drift_budget": 0.03},
)
# A caller may attach meta to its own LedgerRecord.meta["isp05"].
```

`ledger_metadata` performs its own replay. It returns a value for external review
and leaves `applied=False`. The module never mutates `IdentityKernel`, changes a
controller's `tool_caps`, loads a checkpoint, or acts on an external system.
An operator can supply a measured local linear system; its use on nonlinear
hidden states still requires native finite intervention checks.

## Control convention and solution

The terminal controllability matrix is

\[
C_R=[A_{R-1}\cdots A_1 B_0,\ldots,A_{R-1}B_{R-2},B_{R-1}].
\]

Its first block multiplies the earliest control. The required displacement is
`target - A[R-1] @ ... @ A[0] @ initial`. A nonzero initial state therefore
changes the solve. The time-varying implementation retains the order of
noncommuting matrices and allows different port widths at different steps.

For a target in the retained numerical range, the pseudoinverse gives the
minimum-energy control `u = C_R^dagger displacement`. Its energy is
`||u||_2^2`. The declared relative SVD cutoff defaults to
`max(C_R.shape) * eps(float64)`. An unreachable component is reported as a
projection residual. A weak direction below that cutoff is numerically
unresolved; callers may request a different explicit cutoff for their units.

If the minimum-energy control exceeds the budget, the solver minimizes terminal
squared error inside the energy ball. In retained SVD coordinates it uses
`s / (s*s + lambda)`, finding the nonnegative multiplier by a bracketed scalar
search. This keeps the physical control metric. Column normalization changes
that metric and is absent from the minimum-energy solver.

`verify_steering` ignores a proposal's claimed status and energy. It computes
the trajectory directly, sums the actual controls' squared norms, and reports
terminal error at a stated tolerance. An affordable approximate result can be
useful even when its receipt does not accept exact target reach.

## Adaptive simulation

`receding_horizon` observes the simulated state after each disturbed step,
replans over the remaining transitions, and deducts the energy already spent.
The final trajectory is replayed independently. Future disturbances are absent
from the planner's inputs. The function assumes the supplied nominal dynamics
and does not estimate them.

The constructed four-step identity-system example injects `[0.2, -0.1]` after
the first action. Fixed open-loop control has terminal error `0.22360679775`.
Replanning reaches the target with observed error zero and energy
`0.204166666667`, within its budget of 2. This is a finite simulation result.

## Verification and evidence

The 18 public cases include identity dynamics at four horizons and four energy
budgets, a permanently inaccessible coordinate, and noncommuting time-varying
dynamics. Their analytic identity-case minimum is `1.25 / horizon`; the local
run agreed within `4.45e-16`. The independent tests also verify chronological
control order, the energy-ball KKT equation, forged metadata rejection, and
individual drift limits. They cover a weak dyadic direction whose inclusion
depends on the explicit numerical rank threshold.

Vector norms use scaled `hypot` arithmetic so finite values such as `1e200`
retain finite errors and injection norms. A quantity whose physical units
exceed FP64 range, including the ridge multiplier, raises `ArithmeticError`
and requires rescaling before another solve.

A controller's drift radius is measured in physical state units. Total control
energy has squared coefficient units, and `B_t` may scale them. The adapter
checks both quantities separately. A plan can satisfy its energy budget while
exceeding a per-step drift limit; its receipt remains ineligible for review as a
controller-compliant plan.

All cases are public, constructed systems. This evidence supplies no trained
self-model sample, heldout neural result, or population power estimate. Model
evaluations and training updates are zero. The [ISP paper][isp] motivates the
attention to reach cost; these finite controls follow standard linear algebra
and do not depend on its infinite-dimensional claim.

[isp]: https://github.com/anthropics/formal-math/blob/6bb031d7ecd6f25331359cd20e5d4333f389da9b/isp-hilbert-spaces/paper.tex
