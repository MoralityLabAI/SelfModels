# RSI-META-04: independent archived calibration label audit

Read-only replay of [LSAD calibration data](https://github.com/MoralityLabAI/LoopedTransformers/blob/68eb6f1c2cca99809e83142f6802c429decb6d3a/experiments/loop_schedule_architecture_discovery_v1/datasets/calibration.jsonl) at the same pinned source commit used in META-03. The raw ASCII calibration source SHA-256 equals the original manifest digest. Independently decode input tokens and reconstruct task outcomes and semantic identities, using cycle decomposition, affine composition, ordered rewrite matching, and exhaustive enumeration of the 288 valid 4x4 Sudoku boards. The implementation is independent of the generator code, while sharing its published task specification.

## Results

- 896/896 symbolic and Sudoku labels and semantic fingerprints agree. All 128 Sudoku puzzles have one valid completion.
- 113 routing labels remain unaudited: their underlying environment data require a separate verifier.
- 896 wrong-label, 896 malformed-framing, and 896 stale-semantic-hash mutations are each rejected by the new verifier (2,688 tests). These mutations do not constitute a bound on all possible verifier errors.
- All 27 original A2 prediction files (20,736 records) were re-read; their connector Git blob IDs agree with META-03 and their recomputed SHA-256 values agree with the original result manifests. Every prediction target, example identity, fingerprint, family, difficulty, split and binary exact flag agrees with independently reconstructed gold. The three groups have identical 768-case coverage.
- Recomputed correctness totals agree with META-03 at all depths.

| Depth | Correct | Total |
|---|---:|---:|
| 8 | 887 | 6912 |
| 12 | 749 | 6912 |
| 16 | 504 | 6912 |

The prior depth-stability audit's retention results are supported by the independent label audit. This is calibration evidence for historical low-accuracy cells only; it makes no new prospective model or self-improvement claim. No locked evaluation data, model edits or training were used.

## Reproduction

```sh
node research/rsi_meta_04/replay.js /path/to/LoopedTransformers
```

Use LoopedTransformers at `68eb6f1c2cca99809e83142f6802c429decb6d3a`. The pure JavaScript gold audit and per-file checks were executed on connector-returned text; SHA-256 known-answer tests and all original file digests passed. The local Node wrapper additionally checks exact raw-byte Git blob hashes using Node crypto. The wrapper and repository-wide CI have not yet been executed.
