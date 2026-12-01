# RSI-META-03: archived depth-stability audit

Read-only retrospective audit of the full LSAD A2 S0 calibration roster at LoopedTransformers commit `68eb6f1c2cca99809e83142f6802c429decb6d3a`. [A2 manifest](https://github.com/MoralityLabAI/LoopedTransformers/blob/68eb6f1c2cca99809e83142f6802c429decb6d3a/experiments/loop_schedule_architecture_discovery_v1/campaign/manifests/A2.json), [original campaign closeout](https://github.com/MoralityLabAI/LoopedTransformers/blob/68eb6f1c2cca99809e83142f6802c429decb6d3a/experiments/loop_schedule_architecture_discovery_v1/campaign/closeout_v1.json). The original campaign closed with zero qualifying architectures. No locked evaluation examples were fetched.

## Evidence

Two candidate schedules and the matched periodic control, each at seeds 401, 409, 419. All nine completed cells, 768 calibration cases per cell, depths 8, 12 and 16. Total 20,736 prediction records and 6,912 paired model-case units per comparison. The source receipt pins 37 Git blob identities (36 run files plus the manifest). For each proposal the audit joins the exact example ID, fingerprint, target, task family, difficulty and split across depths and cells. It recomputes binary correctness and reconciles family and macro counts with the original result JSON. The three proposal groups share the same length/FNV64 identity checksum; this checksum is a comparison aid, not a cryptographic proof of cross-group identity. The CLI additionally checks raw-byte Git blob hashes and original SHA256 prediction hashes.

| Depth comparison | Initially correct | Retained correct | Lost | Gained | Final correct | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 → 12 | 887 | 123 | 764 | 626 | 749 | 13.87% |
| 8 → 16 | 887 | 140 | 747 | 364 | 504 | 15.78% |

Depth-8 accuracy is 12.83%, depth-12 10.84%, depth-16 7.29%. Every one of the 344 pointer-chase model-case units correct at depth 8 becomes incorrect at both later depths, while newly correct cases contribute 276 and 121 at depths 12 and 16 respectively. At depth 16 all 2,304 pointer-chase predictions change their predicted token. Retention is conditional on depth-8 correctness; it does not measure retention through every intermediate depth.

The counts are descriptive. The three seed blocks are reused across schedules and all cells use the calibration task bundle. Treating the pooled units as independent would inflate the effective sample size. No significance claim, prospective confirmation, real model editing or self-improvement claim follows. Accuracy is low even at the starting depth; this is evidence about this historical small-scale campaign, not a claim about Inkling or all looped models.

## Verification and reproduction

The committed audit function was executed on connector-returned source text for all three proposals; each rejected a mutated target. The committed aggregate function was read back and executed over the committed proposal receipts: parsed JSON matched summary.json exactly, and a duplicate proposal was rejected. Node-specific CLI and raw-byte cryptographic verification remain to be run locally.

With LoopedTransformers checked out at the pinned commit, from SelfModels:
```sh
for p in LSAD-B1-K4L8-01 LSAD-B1-K4L8-02 LSAD-C-K4L8; do
  node research/rsi_meta_03/audit.js /path/to/LoopedTransformers research/rsi_meta_03/$p.json
done
node research/rsi_meta_03/aggregate.js
```
Each per-proposal CLI prints the core audit fields; the committed receipt also contains the source repository, commit, manifest and mutation-test metadata.

## Related BPD evidence

The [native TRM DT02-A report](https://github.com/MoralityLabAI/BPD/blob/25c31aa0dfc2f1a6525de11fea47d299bc221ecc/mechinterp/bpd/experiments/depth_steering_gym/RESULTS_CI.md) records 0/64 exact Sudoku and synthetic ARC solutions per root at depths 8 and 12, and Storyworld 0/16 terminal successes for each excluded engineering seed despite high isolated action accuracy. The [DT03 review](https://github.com/MoralityLabAI/BPD/blob/25c31aa0dfc2f1a6525de11fea47d299bc221ecc/mechinterp/bpd/experiments/depth_steering_gym/DT03_REVIEW.md) identifies task specification, group leakage, endpoint and physical SVD issues and the absence of same-case depth-6 predictions. These are related historical observations, not inputs to the LSAD counts or a newly executed BPD audit.

For a future independent offline assessment, report the joint two-depth correctness table alongside aggregate accuracy and preserve task-family and seed grouping. For intervention audits distinguish prediction stability, correctness, and externally verified retention. Keep protected data sealed and original scientific decisions unchanged.
