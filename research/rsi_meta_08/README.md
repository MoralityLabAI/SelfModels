# RSI-META-08: original local input identity and routing membership

Read-only verification of the two external evidence gaps in the META campaign. The lock is derived from the original LoopedTransformers commit `68eb6f1c2cca99809e83142f6802c429decb6d3a`: eight normalized trajectory JSONL files, eighteen RAM-02 checkpoint files and eighteen RAM-03 checkpoint files. The files themselves remain on the original machine.

## Windows example

Use Node 22 and the SelfModels PR branch. Set the LoopedTransformers checkout path to a working tree containing the original pinned bytes. These three source roots come from the original manifests; adjust if the files were moved.

```powershell
node research/rsi_meta_08/verify_local.js --self-test
node research/rsi_meta_08/verify_local.js --looped "D:/Research Engine/RAM-03/LoopedTransformers" --routing-root "D:/Research_Engine/tesseract_persistent/data/normalized_trajectories" --ram02-root "D:/Research Engine/RAM-02/LoopedTransformers/experiments/lean_ram02/runs/campaign-01" --ram03-root "D:/Research Engine/RAM-03/LoopedTransformers/experiments/lean_ram03/runs/training-01" --out "rsi-meta08-local.json"
```

The checkout used for --looped must contain the exact pinned Git bytes; the old RAM-03 working tree may need a separate checkout of the specified LoopedTransformers revision. The command accepts any subset of the three external roots. Each root must point directly to the named directory, with checkpoint paths organized by model/seed subdirectory. Existing output files are never overwritten.

## Checks and verdicts

The script first checks the calibration archive and three original manifests against their pinned Git blob identities. Routing validation hashes the entire original file, reconstructs the first 80 qualifying state prompts, deduplicates by SHA256, sorts by hash and selects exactly the original calibration interval. It reconciles the 113 archived rows with the original environment, source path, prompt, semantic identity and token encoding. It does not open the locked evaluation shard or emit the unselected prompts.

Checkpoint verification streams raw bytes and compares their SHA256 with the original manifests (also original file size when recorded). It does not deserialize, execute, or modify checkpoints.

Exit code 0 means all 8 sources, all 113 routing calibration rows and all 36 checkpoint files verified. Code 2 means evidence is incomplete (missing inputs or omitted roots); code 1 means a mismatch, invalid/unreadable input, or other audit error. The receipt reports file identifiers, statuses and counts. It contains no raw prompts, checkpoint bytes, local absolute paths, or unexpected file hashes. Do not publish original external files.

A complete identity receipt would establish the external source membership and checkpoint byte identities. Actual controlled cross-checkpoint inference and any scientific transfer claim remain separate experiments. Synthetic self-tests cover membership mutations, file hash/size checks, CRLF, Unicode, prefix limits and missing source handling. No actual external files were available in the authoring environment.
