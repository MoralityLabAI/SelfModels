# EVO-SWARM

EVO-SWARM studies which gradient-free controllers can retain verified completion as collective failure opportunities grow. SelfModels owns the synthetic gyms, frozen evaluations, registrations, formalization and experiment receipts. DataGoblin independently replays the training traces and emits failure-aware LoopedTransformers frames. Start with the [manuscript](MANUSCRIPT.md), the [primary registration](REGISTRATION.md) and the [results](receipts/).

## Replay

Use Linux x86-64, Python 3.12, libseccomp2 and Lean 4.19.0. CI runs the entire job in a CPU-only container with a 6 GiB memory and swap-inclusive limit. Each synthetic experiment uses a single Python worker, one numerical thread, a hard address-space limit of at most 6 GiB, and a kernel filter blocking socket creation and child processes. Trusted fixed Python performs simulation and verification. Candidate numeric vectors and restricted syntax trees have no operating-system interface. Timeout belongs to the outer CI job. The two-round witness gym terminates after the release decision. All published roots are deterministic and disjoint by partition.

From this directory, with DataGoblin revision `b898566965882f26f2fc337e9d036a24eb64394a` checked out alongside SelfModels:

```sh
python -m pip install -r requirements.txt
python -m unittest -v
lean CollectiveRisk.lean
python verify.py --portable ../../../DataGoblin
```

The verifier reproduces the archive, refits the optimizers, recomputes the development freeze, regenerates the DataGoblin bundle and compares all scientific fields with the published receipts. The portable x86 profile pins NumPy dispatch and BLAS kernels. Its archive mismatches are preserved and must reproduce exactly. Omitting `--portable` checks the original native receipts from an AVX-512 host. Timing and machine-dependent peak RSS are separate. To export a durable dataset, see the [DataGoblin workflow](https://github.com/MoralityLabAI/DataGoblin/pull/275). The original ZIP is preserved verbatim under `original/`. To inspect an independently obtained copy, run `python intake.py path/to/evo_swarm_01.zip /tmp/evo-original` with an unused output directory. Exact replay runs both original scripts without editing them.

## Integrations

| Project | Tested surface |
|---|---|
| SelfModels | Existing EVO-SWARM-01 simulator for the optimizer panel. A separate grouped witness world supplies exact conditional bounds, heterogeneous specialists, discrete adapters and one-million-agent tests. |
| DataGoblin | Canonical training roots, independently checked actions, matched counterfactuals and a separate failure view. Replay binds all bundle members to the source, policy and verifier digests. |
| LoopedTransformers | DataGoblin produces the documented SFT row envelope with a typed release-request target; only the instruction and input go to the learner. The supplied student is finite-state. Neural Lattice Deduction Transformer training is a subsequent experiment. [Pinned SFT specification](https://github.com/MoralityLabAI/LoopedTransformers/blob/68eb6f1c2cca99809e83142f6802c429decb6d3a/docs/sft_export.md) |
| CryptoHiveSwarm | Located the original handoff's agent-gateway track in CryptoSwarmArena. Replayed its three benign synthetic cases in both registry and NFT modes using its own referee and ledger checks. These six integration checks are outside the optimizer panel. [Upstream provenance](https://github.com/patrickdugan/CryptoSwarmArena/pull/5) |
| Goose LDT | Verified the distilled request component using the pinned LDT35 membership/conformance worker and the Goose backend's product-state checker. The three symbols encode absent, adverse and clean witnesses. The four public role/warning contexts were checked separately. [Upstream draft](https://github.com/MoralityLabAI/DataGoblin/pull/229) |

To reproduce the integration receipt, check out CryptoSwarmArena at `f1e60097710d9939747492af927d2948fe542e0a` and the DataGoblin Goose draft at `edc8cddf35b482346b6f5537e80731236b707756`. Run `python cpu.py integrations.py /path/to/CryptoSwarmArena /path/to/GooseDataGoblin receipts/student-frozen.json` and compare the resulting JSON with [the integration receipt](receipts/integrations.json).

## ShinkaEvolve

The task directory accepts one literal POLICY tree in a marked block. The fixed evaluator interprets bounded operations on public features and returns Shinka's correct.json and metrics.json. The Shinka runner reproduced generation zero and performed one mutation with a local, quantized Inkling-2-Mini. The proposal reproduced the seed exactly. Its upstream revision was `0f1ae6832551d8d0c8e74cdc6b019943cbcd0784`. This workspace redirected the runner's unused Slurm Docker-cache path to writable temporary storage. The local-only config disables embeddings, meta recommendations and prompt evolution. [Seed receipt](receipts/shinka.json) · [Upstream task interface](https://github.com/SakanaAI/ShinkaEvolve/blob/0f1ae6832551d8d0c8e74cdc6b019943cbcd0784/docs/cli_usage.md)

With that Shinka version installed and a writable cache location, the seed-only smoke is:

```sh
EVO_SWARM_ROOT="$PWD" SHINKA_PRICING_MODE=offline OPENBLAS_NUM_THREADS=1 \
  shinka_run --task-dir shinka_task --config-fname local.yaml \
  --results_dir runs/shinka-seed --num_generations 1 \
  --max-evaluation-jobs 1 --max-proposal-jobs 1 --max-db-workers 1
```

The dedicated [proposal workflow](../../.github/workflows/evo-swarm-proposer.yml) stages checksum-pinned weights and runtime, then starts both processes in a 6 GiB, no-swap container with external networking disabled. Only loopback port 18090 supplies proposals. The full run, frozen candidate and held-out readout are recorded in the [trial](shinka_task/TRIAL.md) and [confirmation receipt](receipts/shinka-confirm.json).
