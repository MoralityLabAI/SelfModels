# KERNEL-COMP-06: unknown disagreement mass and anytime-valid auditing

Offline synthetic abstract policy only. No real secrets, operating-system hooks, network access or production authorization.

## Protocol

Use the KC05 nine- and 49-candidate banks, five synthetic laws, four cost ratios (1,2,4,8), and 16 new roots per law. Fit both candidate policies on the same 96 actively selected length-four labels; then freeze them. Independently draw two iid length-six observation streams per root: 8,192 marginal-estimation observations and a separate 8,192-item audit pool. The controller sees observation keys and policy decisions; labels in the audit pool are revealed only when selected. The simulator uses the true law to generate both streams and the exact benchmark, but the controller receives neither true marginal masses nor true conditional label probabilities. Reuse streams across cost ratios and methods for paired comparisons.

Each label step uses the first 32n marginal-estimation observations at label count n. The full audit pool is available from the beginning. It contains iid observation items; targeted arms filter by disagreement direction and reveal labels in within-stratum arrival order. They do not rank individual histories within a direction. Uniform reads the next unused item. Targeted policies fall back to uniform if relevant buckets run out. Count up to 256 labels, check promotion every step, and report fixed looks 8/16/32/64/128/256 and first crossing. Full pool acquisition costs 8,192 unlabeled items for targeted selection (and is also available to the uniform comparator for matching); the additional marginal stream consumes up to 8,192. A recorded maximum selected index is only a lower bound on required prefix, not a claim of actual online pool acquisition cost. Same label budget, not same actual computing cost. A zero observed bucket is not a certificate of equivalence.

## Anytime confidence sequence

For iid Bernoulli observations with n draws and k successes, mix the alternative likelihood over q uniformly on [0,1]. Against null p, the likelihood-ratio e-process is

```
E_n(p) = 1 / ((n+1) * choose(n,k) * p^k * (1-p)^(n-k)).
```

For interior nulls the likelihood-ratio mixture is a nonnegative martingale with initial value 1; at boundary nulls it is a supermartingale (use appropriate limiting values). Ville's inequality gives a confidence sequence by retaining p with E_n(p) <= 4/alpha. Use this for the two unknown marginal disagreement masses m_j and two conditional beneficial-label probabilities g_j. Each direction's conditional labels are iid in within-stratum arrival order, independent of the marginal stream; counts may be adaptively selected using past labels and stratum membership. Simultaneous union-bound coverage is at least 1-alpha = 95% for a fixed pair, fixed cost and method across all times. The finite pool is generated independently of labels; availability and filtering do not depend on unqueried labels. The guarantee does not cover all roots/methods/costs jointly, model refitting or arbitrary dependent sampling. Numerical inversion uses exterior bisection endpoints and floating-point logarithms, not formal interval arithmetic.

For the two directions, Delta = sum_j m_j (g_j - offset_j), offsets [1/(1+c),c/(1+c)], normalized loss as in KC05. For each term lower-bound by multiplying the lower endpoint of g_j-offset_j by the lower mass endpoint if nonnegative or the upper endpoint otherwise; reverse for the upper bound. This propagates unknown mass, including unobserved rare strata. Promote only when the summed lower bound is positive. Report first crossing (valid even if chosen adaptively), and continuing checkpoint decisions for diagnosis. Plug-in gain estimates are diagnostic only; adaptive allocation need not preserve unbiasedness.

## Allocation

Compare uniform, empirical mass-proportional, balanced and adaptive Neyman-style allocation. With known m_j,g_j and fixed total conditional label budget N, minimizing variance sum m_j^2*g_j*(1-g_j)/n_j gives n_j proportional to m_j*sqrt(g_j*(1-g_j)) for nondegenerate strata. The implemented adaptive rule uses smoothed past counts and greedily maximizes estimated marginal variance reduction mhat_j^2*ghat_j*(1-ghat_j)/((n_j+1)*(n_j+2)). This is a plug-in heuristic, not an optimal finite-sample CS-width solver. Availability is respected. On pairs with only one nonempty disagreement direction, the targeted allocations are effectively the same.

## Results at 256 audit labels

| Environment | c | Beneficial pairs | Both directions | Uniform ever | Mass-proportional ever | Balanced ever | Neyman ever | False promotions (all) | Coverage failures (all) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nominal | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| nominal | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| nominal | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| nominal | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| in-bank-alias | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| in-bank-alias | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| in-bank-alias | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| in-bank-alias | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| kc02-shift | 1 | 13 | 0 | 0 | 2 | 2 | 2 | 0 | 0 |
| kc02-shift | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| kc02-shift | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| kc02-shift | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| outside-expanded-alias | 1 | 16 | 0 | 13 | 16 | 16 | 16 | 0 | 0 |
| outside-expanded-alias | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| outside-expanded-alias | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| outside-expanded-alias | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| asymmetric-holdout | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| asymmetric-holdout | 2 | 5 | 0 | 0 | 2 | 2 | 2 | 0 | 0 |
| asymmetric-holdout | 4 | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| asymmetric-holdout | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Diagnostic: exact gain and risk are computed from exhaustive integer masses over 15,625 observation histories per law. No test conditional labels are supplied to policy fitting or audit selection. Confidence coverage is evaluated at every label step, not just saved looks. No actual kernel deployment, reviewer reliability, latency, or physical memory is tested.

## Reproduce

```sh
node research/kernel_compactification/kernel_comp_06.mjs /tmp/kc06.json
node research/kernel_compactification/compare_json.mjs /tmp/kc06.json research/kernel_compactification/summary_06.json
node research/kernel_compactification/kernel_comp_06.mjs /tmp/kc06-full.json --full
```

Compact summary includes per-root first crossing, final bounds and checkpoint promotion masks; full output includes all saved checkpoints. Conditional sampling still assumes an iid pool and a reliable synthetic label source. Further work should test multiple nontrivial disagreement directions, changing distributions, imperfect reviewers and jointly controlled repeated model promotion.
