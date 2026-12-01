# RSI-META-06: archived Lean source integrity and unified regression

At LoopedTransformers commit `68eb6f1c2cca99809e83142f6802c429decb6d3a`, both certificate indexes list 222 historical certified instances and 78 distinct campaign/source paths. Each UTF-8 source was retrieved and independently SHA-256 hashed. All 12 RAM-02 and 66 RAM-03 source digests match their index and filenames. All indexed replay digests match their source digests. This confirms archived source integrity, not a new Lean proof execution. The seven batch receipts preserve exact Git blob IDs and recomputed hashes. Three aggregate mutations (missing batch, altered digest, overlapping coverage) were rejected.

## Offline regression

```sh
node research/rsi_meta_06/verify_bundle.js
```

This checks seven summary/receipt files, their cross-stage consistency, seven deliberate mutations, the deterministic META-01 benchmark and the META-03/META-06 aggregation replays. No external checkout or protected task data is required. The pure bundle checker and mutation tests passed in an isolated JS runtime. The Node CLI is separately exercised by the scoped GitHub Actions workflow when available.

## Local source verification

```sh
node research/rsi_meta_06/aggregate.js /path/to/LoopedTransformers
```

Use the pinned LoopedTransformers checkout. The optional path validates raw-byte Git blob and SHA256 hashes for every certificate and both index blobs. Without a path only the archived batch receipts are reconciled.

The present environment cannot resolve GitHub from its shell and has no Lean or Lake executable. Fresh Lean compilation, actual checkpoint transfer, and external routing trajectory membership remain unverified. The audit does not change model weights, access locked evaluation data, or establish recursive self-improvement.
