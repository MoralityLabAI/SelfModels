# RSI-META-05: archived checkpoint provenance and proof coverage

Read-only analysis of the RAM-02 and RAM-03 metrics/checkpoint manifests at LoopedTransformers commit `68eb6f1c2cca99809e83142f6802c429decb6d3a`. No model weights were loaded or edited, no Lean proof was rerun, no new evaluation was conducted.

The audit checks 36 distinct declared best/last checkpoint hashes from 18 fits, links all nine RAM-02 learned evaluations and three RAM-03 selected models to their declared best checkpoints, and reconciles 65 RAM-02 certified instances and 157 RAM-03 certified instances. Each of the 157 RAM-03 certificate records has matching source/replay hashes and its theorem identity is reconciled against the corresponding solved set. Counts and model-only/native-only sets are recomputed independently. The committed audit function was read back and re-executed; receipt JSON matched exactly. Three mutations (checkpoint identity, certificate replay hash, missing solved theorem) were rejected.

## Historical FC-13 coverage, same-name policies

| Policy | RAM-02 /16 | RAM-03 primary /16 | Retained | Gained | Lost |
|---|---:|---:|---:|---:|---:|
| Native | 6 | 14 | 6 | 8 | 0 |
| Frequency | 6 | 15 | 6 | 9 | 0 |
| Loop32 (seed 17) | 6 | 15 | 6 | 9 | 0 |
| Loop64 (seed 43) | 6 | 14 | 6 | 8 | 0 |
| Flat64 (seed 43) | 6 | 15 | 6 | 9 | 0 |

RAM-03 primary prospective: every policy certifies the same eight of twelve theorems; zero model-only wins. Secondary prospective: native and loop64 likewise share all eight successes. The three primary historical FC-13 policies with one extra success share that declaration (see original RAM-03 RESULTS); it also succeeds under frequency. These are historical system comparisons. Changes in supervision, architecture, search grammar, persistent backend, and resource budgets confound checkpoint effects. The evidence does not isolate transfer of diagnostic reliability or establish recursive improvement. FC-13 was already exposed. No protected data were opened.

## Reproduce

```sh
node research/rsi_meta_05/audit.js /path/to/LoopedTransformers
```

Use the pinned checkout. The CLI verifies Git blob identities. The isolated JS function was tested; the Node-specific wrapper and repository-wide CI were not executed. Actual checkpoint bytes are referenced by external paths in the source manifests, and were unavailable. The next admissible frozen-checkpoint audit requires independently identified checkpoint bytes, identical evaluation contracts and per-case results; do not treat the present archival comparison as that experiment.
