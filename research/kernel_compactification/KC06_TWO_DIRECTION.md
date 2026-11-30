# KC06-S: controlled two-direction stress test

KC06's learned frozen policy pairs had no roots with both disagreement directions nonempty. Thus the three targeted strategies were identical there. This independent stress test supplies both directions explicitly, with 64 roots per scenario. These are controlled Bernoulli strata, not learned security policies; m and g are simulation parameters known only to the generator and diagnostic evaluation. There are no real system actions or sensitive data.

Same audit and mass budgets, independent iid streams, reveal labels only on selection, same beta-mixture confidence sequences and 95% per-pair guarantee as KC06. Xorshift32 supplies deterministic pseudorandom simulation. Both positive and negative true gains are included. Oracle Neyman fractions m_j sqrt(g_j(1-g_j)) normalized over directions are reported for diagnosis; allocators receive empirical counts only. Finite pool can exhaust rare strata. The allocation target minimizes conditional variance with known masses, not confidence-sequence width with estimated masses.

| Scenario | True normalized gain | Uniform ever | Mass-proportional ever | Balanced ever | Adaptive Neyman ever |
|---|---:|---:|---:|---:|---:|
| balanced-gain | 0.056000 | 5 | 60 | 61 | 59 |
| unequal-mass | 0.108500 | 64 | 64 | 64 | 64 |
| opposed-effects | -0.014000 | 0 | 0 | 0 | 0 |
| rare-direction | 0.027680 | 4 | 43 | 45 | 41 |
| asymmetric-loss | 0.042667 | 4 | 64 | 64 | 64 |

| Scenario | Oracle fraction to first direction | Uniform final width | Mass-proportional width | Balanced width | Neyman width |
|---|---:|---:|---:|---:|---:|
| balanced-gain | 0.449 | 0.150137 | 0.092627 | 0.092498 | 0.092101 |
| unequal-mass | 0.807 | 0.095313 | 0.064507 | 0.063118 | 0.060833 |
| opposed-effects | 0.534 | 0.096926 | 0.061094 | 0.060951 | 0.060474 |
| rare-direction | 0.989 | 0.105172 | 0.055719 | 0.055930 | 0.056581 |
| asymmetric-loss | 0.803 | 0.105190 | 0.055208 | 0.056889 | 0.055450 |

No claim of adaptive allocation dominance; inspect the per-root coverage and promotion metrics. Both strata must be sampled for meaningful conditional variance diagnostics. Joint coverage across the whole experiment is not asserted.

```sh
node research/kernel_compactification/kc06_two_direction.mjs /tmp/kc06s.json
node research/kernel_compactification/compare_json.mjs /tmp/kc06s.json research/kernel_compactification/summary_06_two_direction.json
```
