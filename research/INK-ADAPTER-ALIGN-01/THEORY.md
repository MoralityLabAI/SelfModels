# Constrained continual learning

For a finite menu of parameters, checkpoints, or randomized deployment
policies, write the feasible set as

```text
F = {theta : R(theta) <= epsilon_R
             and T_j(theta) >= T_j(theta_0) - delta_j for every protected j}.
```

Optimize the registered score `T + alpha M + beta C + gamma W` over F.
Every score is an operational measurement on an explicit task population.
Subjective experience remains an unresolved latent variable outside the
objective. Welfare scoring in the pilot uses a stipulated maximin aggregation
over two models of stakeholder interests. Other aggregations define different
experiments.

**Finite proposition.** If F is finite and nonempty, the scalarized score
attains a maximum. With strictly positive weights on all four benefits, every
maximizer is Pareto-undominated for those four benefits within F.

Pick an element of F and recursively replace it whenever the next element
has larger score. The final value is at least every enumerated value.
If a feasible candidate weakly improved every benefit and strictly
improved one, positivity would strictly increase its scalarized score.
The conclusion concerns the constrained benefits. Risk can vary among
maximizers below the risk ceiling.

The exact [scalar experiment](results/finite-tradeoffs.json) uses
`T(x) = 4 - (x - 1)^2`, `M(x) = 4 - (x + 1)^2` and `R(x) = max(0, -x)`
on a quarter-step grid. Starting from `x = 1`, the competence allowance is
`1/4`. The unconstrained maximum of `T + M` is `0`; the constrained maximum
is `1/2`. The gradients at zero have inner product `-4`. A subsequent
proposal at `1/4` improves the objective but violates the competence floor.
The finite accept rule rejects it and keeps `1/2`.

`Retention.lean` checks the finite maximum and monotone feasible-update
claims for natural-valued scores and a Boolean feasibility predicate.
The Pareto claim above uses positive scalar weights and is given as a
mathematical argument. The Lean audit reports only `propext` where used.

**Finite continual guarantee.** Under fixed constraints, accept a candidate
only when it lies in F and its objective does not decrease relative to the
current head. Induction yields a feasible chain with nondecreasing objective.
This gives no guarantee on a shifted task population or an unobserved neural
quantity. For a finite experimental score table the premise can be checked
by enumeration. Under sampling, lower confidence bounds on protected
competence and an upper confidence bound on risk are necessary for the
corresponding statistical acceptance claim.

Rehearsal adds positive weight to capability targets in the finite training
mixture. Even a nonnegative local gradient dot product does not guarantee
retention after a finite update. A first-order approximation must account
for a step-size-dependent remainder and stays distinct from a retention
result on held-out tasks. Test adapter composition with independent arms,
their joint model and matched initialization. H6 additionally needs the
relevant factorial contrasts. The eight registered arms alone cannot
identify every pairwise interaction.
