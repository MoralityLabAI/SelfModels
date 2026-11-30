# KC11 / KC12 qualification receipt

Source runs: [KC11 proof replay](https://github.com/MoralityLabAI/SelfModels/actions/runs/46328259701), [KC12 formalization and KC11 replay](https://github.com/MoralityLabAI/SelfModels/actions/runs/46329033726). Both completed successfully. KC01–10 reproduction also passed on the KC12 commit. Lean version: Lean (version 4.19.0, x86_64-unknown-linux-gnu, commit 6caaee842e94, Release).

## Population replay

| Subset size | Proofs | CPU seconds | Wall seconds | CPU ms/proof |
|---:|---:|---:|---:|---:|
| 8 | 1024 | 55.919 | 34.136 | 54.608 |
| 10 | 1024 | 143.811 | 80.791 | 140.441 |
| 12 | 1024 | 416.820 | 218.867 | 407.051 |

## Cache-aware audit-cell replay (256 gold cap, six roots)

| Size | Method | Certified /6 | Gold calls | Unique proofs | Lean CPU s | Teacher CPU s | DP CPU s | Sum CPU s / certified |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 8 | gold | 4 | 1312 | 360 | 21.312 | 0.000000 | 0.001642 | 5.328 |
| 8 | cheap | 4 | 1296 | 352 | 19.557 | 0.057987 | 0.002134 | 4.904 |
| 8 | premium | 6 | 1056 | 346 | 18.451 | 0.070907 | 0.001208 | 3.087 |
| 10 | gold | 6 | 688 | 306 | 50.151 | 0.000000 | 0.001735 | 8.359 |
| 10 | cheap | 6 | 512 | 267 | 39.090 | 0.038293 | 0.001771 | 6.522 |
| 10 | premium | 6 | 688 | 302 | 46.739 | 0.083619 | 0.001496 | 7.804 |
| 12 | gold | 6 | 288 | 184 | 98.136 | 0.000000 | 0.000972 | 16.356 |
| 12 | cheap | 6 | 272 | 182 | 85.577 | 0.029009 | 0.000857 | 14.268 |
| 12 | premium | 6 | 256 | 167 | 89.876 | 0.039502 | 0.000957 | 14.986 |

The last column sums measured Lean, JS teacher and exact-DP replay CPU time divided by the number of successful certificates. It includes the replay cost of unsuccessful roots. The Lean propositions are deduplicated across roots within each cell; teachers and DP are replayed on every requested call. It is therefore a cache-aware component-level cost, not end-to-end runtime, not a measured per-run cache-free cost, and not a fair direct comparison of solver and proof-checker implementations. Timings are from one CI machine; setup, policy inference, scheduling, generation, and the full population qualification are excluded from per-cell costs. The independent exact DP solver is very cheap for this small integer subset-sum family, so teacher inference has no demonstrated economic advantage over exact DP alone. The formal proof requirement creates the more expensive reference path. A proof-producing exact solver using compact certificates or verified dynamic programming would be an important comparator.

## KC12 axioms audit

```
'KC12.disagreement_identity' depends on axioms: [propext, Quot.sound]
'KC12.residual_identity' depends on axioms: [propext, Quot.sound]
'KC12.residual_bounds' depends on axioms: [propext, Classical.choice, Quot.sound]
'KC12.aggregate_bounds' depends on axioms: [propext, Quot.sound]
'KC12.promotion_sound' depends on axioms: [propext, Quot.sound]
'KC12.rejection_sound' depends on axioms: [propext, Quot.sound]
```

These are standard Lean foundations, with no sorryAx or newly introduced axioms in the reported theorems. The formalization proves deterministic finite weighted-count identities and interval propagation under valid inputs. It does not prove the statistical confidence-sequence construction or the numerical JavaScript implementation's correspondence.

The raw extracted timing records are in `qualification_11_12.json`. They are measured CI results, not deterministic reproduction targets.
