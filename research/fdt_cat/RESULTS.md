# FDT-CAT-01 development results

Run date: 2026-12-03. The executable definition and seed are in [protocol.json](results/dev/protocol.json). This report covers the supplied finite development fixtures.

The full reference implementation and original measured evidence are committed in PR #23. The recorded checks below ran locally; the repository workflow independently reproduces the benchmark and dataset.

**106 tests passed.** The final verification used one worker with a 2048 MiB address-space limit. It made no live model requests. [verification.json](results/verification.json) and [test_log.txt](results/test_log.txt) retain the checks.

## Policy decisions

The run contains 96 worlds across 12 families, with eight generated roots per family. Each world has six executable candidate programs. Exact enumeration produced 870 policy/scenario outcomes and independently checked 1152 policy execution receipts.

| Rule | Optimal choices | Mean normalized regret | Scenario evaluations at decision time |
| --- | ---: | ---: | ---: |
| Exhaustive policy oracle | 96/96 | 0.000% | 870 |
| Exact bounds | 96/96 | 0.000% | 636 |
| Five-neighbor value choice | 84/96 | 8.710% | 0 |
| Learned query order with exact bounds | 96/96 | 0.000% | 636 |
| Four-query bound search | 89/96 | 2.401% | 338 |
| Quotient by input/output behavior | 91/96 | 0.318% | 580 |
| Local action override ablation | 53/96 | 32.916% | 290 |
| Shared output override ablation | 80/96 | 4.878% | 290 |
| Finite evidential table | 86/96 | 0.734% | 870 |
| Worst-case scenario choice | 80/96 | 16.667% | 870 |

Exact bounds used 234 fewer scenario evaluations than exhaustive search, a reduction of 26.90%. Both certified controllers attained an optimal choice on every development world. Learned ordering used the same 636 evaluations as the fixed bound-guided rule.

The direct five-neighbor choice missed 12 optimal choices. Its verification-free decision has zero charged scenario evaluations; feature execution and neighbor search still consume CPU. The verified controller can keep querying after an inaccurate prediction until exact intervals establish its final choice.

The fitted model uses k=5, 106 public features, 192 training worlds and 1152 policy examples. Constructing its training labels required 1710 exact scenario evaluations. The model and training-only normalization statistics are in [learned_value_model.json](results/dev/learned_value_model.json).

No hyperparameter search was performed. The configuration was fixed before the learned arm ran on development. Family templates recur across splits, so these results describe within-template development performance.

For a case with candidate values $V$, normalized regret is $(\max V-V(\hat p))/(\max V-\min V)$. A fully tied case has zero regret. The aggregate gives each development world equal weight. Exact rational values remain in the machine-readable records.

The outcome objective is ex-ante policy replacement. Local and shared output overrides answer different queries; their selected actions are realized with a declared shortest-program rule before policy reward is scored. The worst-case baseline optimizes minimum scenario utility. These objective choices shape the comparison.

The combined benchmark, including model fitting, took 1.375 seconds in the recorded Python 3.12.16 process. Peak resident memory reported at that point was 37.55 MiB. The resource metric in the table counts abstract world queries; it does not price learned feature work or imply a wall-clock speedup.

## Source and runtime sensitivity

The same-scenario comparison found 26 policy-pair differences across 13 worlds. Eight worlds inspect source prefixes; five use bounded simulators. Programs in each pair agree on both ordinary input/output values, yet their interaction with the environment changes.

The extensional compiler family preserves the padded encodings in every checked case. This gives a positive control alongside the environments that observe implementation details. The diagnostic preserves each exogenous scenario coupling. It therefore checks a stronger relation than equality after marginalizing hidden states.

## Value of information

The separate fixture hides two independent fair bits and rewards a correct XOR guess with one utility unit. Each bit query costs 1/10.

| Decision rule | Exact net expected utility |
| --- | ---: |
| Stop immediately | 1/2 |
| Best policy with at most one query | 1/2 |
| Optimal two-query policy | 4/5 |

Either individual query has one-step value -1/10. The two-query Bellman policy reveals enough information to answer correctly, giving 1 - 2/10 = 4/5. Its full branch structure is saved in the summary.

## Data and verification boundaries

| Partition | Policy tasks | Execution claims | Intervention tasks | Total records | Roots |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 192 | 172 | 324 | 688 | 256 |
| dev | 96 | 90 | 174 | 360 | 128 |

The exporter found zero shared train/dev roots. Public inputs and privileged targets are stored separately, with opaque task IDs and explicit answer schemas. Claim truth is balanced within each intervention scope. The future production test partition remains unmaterialized.

The DataGoblin messages export is ready for a runner adapter. Inky Mini evaluation requires the configured endpoint and served model ID. The transport and its failure handling have been tested with mocked responses from all twelve world families.

The trace certificates are checked by an independent Python transition verifier. A Lean proof and a derivation of general logical counterfactuals remain outside this delivery.

## Evidence files

- [summary.json](results/dev/summary.json): aggregate and per-family results, source hashes, query-value plan and runtime.
- [decisions.jsonl](results/dev/decisions.jsonl): every rule choice, exact regret, query counts and intervals.
- [worlds_and_oracles.jsonl](results/dev/worlds_and_oracles.jsonl): public worlds and privileged exact outcome tables.
- [manifest.json](results/dataset/manifest.json): data counts, root membership and hashes.
- [THEORY.md](THEORY.md): mathematical assumptions and experimental scope.
