# RSI-META-07: independent Lean kernel replay

A certificate source-integrity audit does not establish that Lean still accepts those sources. Both historical campaigns pin MathCan at c84e2025334e9a967c1297425a490f98d5b3d189 and Lean 4.35.0. The pinned Lake manifest has no external packages.

This stage compiles only the 78 already archived certificate source files. It does not run a model, proof search, training, or any protected evaluation.

## Reproduce

Build MathCan with its pinned toolchain in its original checkout, using `lake build MathCan`. With both original checkouts at their pinned commits, run from SelfModels:

```sh
python research/rsi_meta_07/replay_lean.py --self-test
python research/rsi_meta_07/replay_lean.py --mathcan /path/to/MathCan --looped /path/to/LoopedTransformers --group lean_ram02 --output /tmp/meta07-ram02
python research/rsi_meta_07/replay_lean.py --mathcan /path/to/MathCan --looped /path/to/LoopedTransformers --group lean_ram03 --output /tmp/meta07-ram03
```

The replay checks the repository HEADs, exact toolchain, frozen index Git blob, all source SHA256 digests, and target of each embedded axiom query. Each compiler process is independently invoked with a 60-second cap and a two-worker limit, with a 600-second campaign deadline. A pass requires successful exit, exactly one marked theorem-axiom record, the matching theorem name, an allowed axiom set identical to the historical index, and no detected error or admission warning. A timeout is a failed replay, not mathematical refutation.

The CI matrix uses the historical MathCan build, read-only permissions, and pinned input commits. Each job retains logs and the per-certificate receipt. A fresh successful replay supports the archived proofs' kernel acceptance under this dependency context; it does not establish theorem-statement equivalence beyond the archived source or a gain attributable to a learned search policy.

The shell available during authoring lacks Lean/Lake and GitHub network resolution. Hosted CI execution is required to establish a fresh compilation result.
