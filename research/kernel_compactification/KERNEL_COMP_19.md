# KERNEL-COMP-19: algebraically structured recurrent transitions

Offline synthetic subset-sum mathematical task. This follows KC18's negative result for arbitrary minimal behavioral IDs. KC19 deliberately changes to a common dense truncated support representation (9 or 25 bits), so this is not a claim that learned models attain the minimum KC16 class-ID bound. All arms receive the same support bits, opaque action IDs and exact next-support labels. Output queries are exact reads of the predicted support; no learned encoder or decoder is included.

## Protocol

Three finite domains, four split/training seeds, 4/16/64 natural transition examples per action sampled with replacement from train roots. Initial roots are split by full four-step behavioral equivalence; all masks in a held-out class are excluded from natural training. Held-out ordered histories are independently selected. No later-state teacher forcing in natural training. Evaluate one-step whole support on every held-out initial root and every action, on all 512 arbitrary masks for the small domain and up to 256 sampled arbitrary masks per larger domain, and complete four-step recurrent rollouts on held-out roots/histories. The arbitrary-mask evaluation need not be disjoint from supervised probes; it is a diagnostic of operator correctness, not an independent test of probe generalization.

For each budget run three evidence modes: natural only; natural plus a query of the singleton at bit zero per action (the attainable empty-list support); natural plus zero and every singleton per action (a complete basis, including masks not attainable as actual subset-sum lists). Additional full-vector gold labels are charged explicitly. The simulator knows the allowed shift for each action; learners receive opaque action IDs, not the numeric action weights. All methods share the same rows within each mode and seed.

- Dense: action-conditioned fully connected sigmoid output layer (one affine threshold per output), Adam with 240 updates, batch 8, lr 0.025, FP64 weights, hard Boolean outputs fed back on rollout. This is a dense threshold baseline, not a multilayer recurrent net.
- Monotone OR: eliminate every input dependency that contradicts a negative output; retain all remaining possible dependencies. Exact training consistency is checked.
- Sparse OR: same candidate set; deterministic greedy set cover of positive rows. This is a sparsity heuristic, not exact minimum set cover.
- Shift-tied: restrict each action to the hypothesis family x OR (x << k) truncated to the support range, k in 0..D. Fit by exact consistency and select the smallest surviving k; record version-space size. This strong prior contains the true generator and therefore makes the learning task substantially easier.

Fixed sample and optimizer budgets, no matched wall time or search. Storage figures for dense count FP64 weights; OR masks count ideal logical adjacency bits, with an alternate sparse-list payload including per-output counts and indices; shift-tied counts one fixed-width offset per action. All exclude shared code, metadata, root input, program and runtime overhead.

## Algebraic certification

An OR-linear operator preserves zero and bitwise union. Therefore its singleton images determine it on every finite Boolean mask. The symbolic OR and shift-tied models are OR-linear by construction; exact singleton and zero agreement with the reference yields an all-input certificate within the finite support domain. The dense threshold model is not presumed OR-linear, so no such guarantee follows from singleton checks. The JS runner checks the basis on every trained model and verifies that any certified model agrees with all evaluated arbitrary masks and trajectories. The Lean file proves that the untruncated shift operator preserves unions and that any two union-linear maps agreeing on a finite basis decomposition agree on its union. It does not formalize the JS learned matrices, truncation code, or each numerical receipt. Lean qualification is required.

## Main results (16 natural examples per action)

| Domain | Evidence | Model | Paid vector labels | Certified roots /4 | Held-out query trajectories | Whole-state trajectories | Arbitrary-mask transition accuracy |
|---|---|---|---:|---:|---:|---:|---:|
| small | natural | dense | 32 | 0 | 44.31% | 21.85% | 20.48% |
| small | natural | monotone-or | 32 | 0 | 40.34% | 26.64% | 22.41% |
| small | natural | sparse-or | 32 | 0 | 50.61% | 39.10% | 42.43% |
| small | natural | shift-tied | 32 | 4 | 100.00% | 100.00% | 100.00% |
| small | natural+singleton0 | dense | 34 | 0 | 45.53% | 19.16% | 21.17% |
| small | natural+singleton0 | monotone-or | 34 | 0 | 40.34% | 26.64% | 22.44% |
| small | natural+singleton0 | sparse-or | 34 | 0 | 47.48% | 39.10% | 43.60% |
| small | natural+singleton0 | shift-tied | 34 | 4 | 100.00% | 100.00% | 100.00% |
| small | natural+basis | dense | 52 | 0 | 77.62% | 57.49% | 58.13% |
| small | natural+basis | monotone-or | 52 | 4 | 100.00% | 100.00% | 100.00% |
| small | natural+basis | sparse-or | 52 | 4 | 100.00% | 100.00% | 100.00% |
| small | natural+basis | shift-tied | 52 | 4 | 100.00% | 100.00% | 100.00% |
| sparse | natural | dense | 32 | 0 | 23.95% | 0.05% | 0.10% |
| sparse | natural | monotone-or | 32 | 0 | 39.23% | 4.38% | 0.68% |
| sparse | natural | sparse-or | 32 | 0 | 54.68% | 11.24% | 3.71% |
| sparse | natural | shift-tied | 32 | 4 | 100.00% | 100.00% | 100.00% |
| sparse | natural+singleton0 | dense | 34 | 0 | 27.39% | 0.10% | 0.15% |
| sparse | natural+singleton0 | monotone-or | 34 | 0 | 39.23% | 4.38% | 0.68% |
| sparse | natural+singleton0 | sparse-or | 34 | 0 | 54.68% | 11.24% | 3.71% |
| sparse | natural+singleton0 | shift-tied | 34 | 4 | 100.00% | 100.00% | 100.00% |
| sparse | natural+basis | dense | 84 | 0 | 48.11% | 2.77% | 1.90% |
| sparse | natural+basis | monotone-or | 84 | 4 | 100.00% | 100.00% | 100.00% |
| sparse | natural+basis | sparse-or | 84 | 4 | 100.00% | 100.00% | 100.00% |
| sparse | natural+basis | shift-tied | 84 | 4 | 100.00% | 100.00% | 100.00% |
| clustered | natural | dense | 48 | 0 | 12.03% | 0.00% | 0.20% |
| clustered | natural | monotone-or | 48 | 0 | 33.97% | 9.71% | 1.07% |
| clustered | natural | sparse-or | 48 | 0 | 35.59% | 4.08% | 5.70% |
| clustered | natural | shift-tied | 48 | 4 | 100.00% | 100.00% | 100.00% |
| clustered | natural+singleton0 | dense | 51 | 0 | 18.71% | 0.00% | 0.16% |
| clustered | natural+singleton0 | monotone-or | 51 | 0 | 33.97% | 9.71% | 1.07% |
| clustered | natural+singleton0 | sparse-or | 51 | 0 | 35.85% | 4.08% | 5.70% |
| clustered | natural+singleton0 | shift-tied | 51 | 4 | 100.00% | 100.00% | 100.00% |
| clustered | natural+basis | dense | 126 | 0 | 25.28% | 2.71% | 1.60% |
| clustered | natural+basis | monotone-or | 126 | 4 | 100.00% | 100.00% | 100.00% |
| clustered | natural+basis | sparse-or | 126 | 4 | 100.00% | 100.00% | 100.00% |
| clustered | natural+basis | shift-tied | 126 | 4 | 100.00% | 100.00% | 100.00% |

All 4/16/64 budgets, per-run counts, learned symbolic masks and version spaces are in summary_19.json. Complete basis probing is a constructive identification method, not evidence that passive learning found a general rule. Shift-tied identification leverages an explicitly supplied operator family; generalization to other operator families is untested. Arbitrary-mask and trajectory accuracies concern this finite mathematical task, not security or deployed models.

## Reproduce

```sh
node research/kernel_compactification/kernel_comp_19.mjs /tmp/kc19.json
node research/kernel_compactification/compare_json.mjs /tmp/kc19.json research/kernel_compactification/summary_19.json
cat research/kernel_compactification/KC13SubsetSum.lean research/kernel_compactification/KC15Cone.lean research/kernel_compactification/KC19Linear.lean > /tmp/KC19.lean
lean /tmp/KC19.lean
```

No actual kernel hooks, secret data, real teacher APIs, neural model deployment or production authorization.
