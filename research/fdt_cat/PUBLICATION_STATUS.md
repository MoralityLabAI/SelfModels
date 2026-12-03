# FDT-CAT-01 publication status

2026-12-04: partial restoration of the approved research handoff. Keep this PR in draft until the entire handoff has been restored. The five initial Python files match the original Git blob hashes byte-for-byte.

Original base: `cd3ecbb1911463906b2df1b4a2ab47e41d13c31c`.
Original local commit: `711dab12c36e0e5c51ed2ebbae8619d4736775d5`.

## Present in this branch

- Immutable bit-machine and independent execution receipt verifier.
- Exact rational Bellman value-of-information solver.
- Original unit tests for both modules, including forged receipts and a two-query XOR fixture.

Run `python -m unittest discover -s research/fdt_cat/tests -v` from the repository root.

## Full handoff evidence (local)

The original archive was recovered, all 41 manifest entries passed SHA-256 verification, and all 106 unit tests passed again. The remaining benchmark modules, 12 world families, JSONL datasets, fitted model, results, and full CI workflow are in the original archive. They have yet to be transferred to this repository. The following results were measured with that complete local payload.

| Decision rule | Optimal choices | Scenario evaluations |
| --- | ---: | ---: |
| Exhaustive | 96/96 | 870 |
| Exact bounds | 96/96 | 636 |
| Learned value predictor | 84/96 | 0 |
| Learned ordering with exact bounds | 96/96 | 636 |
| Four-query bounds | 89/96 | 338 |

Exact bounds reduce the abstract scenario evaluation count by 26.9%. Learned ordering gives no further savings in the measured development split. The reported 106 tests and full benchmark results do not represent hosted CI on this partial branch.

## Recovery

Use the original `fdt_cat_01.zip` handoff with its `DELIVERY.json` and `changes.patch`. Restore the full patch relative to the original base in a clean worktree, verify the resulting tree and run all tests before transferring it to this branch. Preserve the existing branch history and use a normal fast-forward push. Replace this temporary publication status and the limited workflow with the original full payload. No reviewers should be requested automatically.

The benchmark supplies explicit finite intervention semantics. It does not resolve general logical counterfactuals. Live Inky Mini evaluation and DataGoblin runner registration remain future integration steps.
