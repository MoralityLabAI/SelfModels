# SELF-FS-02 — Learned recurrent autobiographical state

Extends SELF-FS-01 with actual CPU optimization, full BPTT and Adam. Run Node 18+ with no dependencies:

    node experiments/SELF-FS-02/run.mjs
    node experiments/SELF-FS-02/binding_gated.mjs

## Frozen pilot protocol

The first study uses 512 generated training histories and 128 separately seeded evaluation histories. Two initialization seeds are crossed with widths 4, 8, 16 in the ownership-relative tanh RNN, plus width-8 actor-blind controls. Four binary heads predict the acting agent's memory, peer memory, commitment after valid/invalid revision, and ability. The model observes randomized event order and distractors, with delays of 1–4 during training and 8–12 at length-shift evaluation. Exact history overlap is zero. The root seeds are public and this is a qualification pilot rather than a concealed confirmation.

The second study supplies all arms with the same absolute self identifier and event information. Absolute actor coordinates require learned binding, while relative coordinates are a derived representation supplied to the positive control. The input-gated recurrence is h' = u*h + (1-u)*tanh(W*x + R*h + b), where u = sigmoid(G*x + g). Each model is optimized end to end with exact recurrent gradients. No supervised hidden states or manually specified gate weights are used. The gate bias starts at 1. Seeds and generators differ from study A. Each of eight fits receives 12,288 updates. Gates increase parameter count; this is not yet a parameter-matched architecture comparison.

## Results

| Family | Width | Parameters | Long-delay accuracy (two seeds) |
|---|---:|---:|---:|
| A: blind tanh | 8 | 276 | 59.18% |
| A: relative tanh | 4 | 124 | 63.87% |
| A: relative tanh | 8 | 276 | 71.78% |
| A: relative tanh | 16 | 676 | 65.14% |
| B: absolute tanh | 8 | 292 | 58.40% |
| B: absolute gated | 8 | 484 | 96.78% |
| B: relative gated | 8 | 484 | 100.00% |
| B: absolute gated | 16 | 1092 | 95.21% |

The absolute gated width-8 student's signed agreement on ownership swaps averaged 90.07% (87.50%, 92.65%). Off-target flips averaged 1.46%. Relative gated students achieve 100% signed agreement and zero off-target flips. Each width-8 absolute gated fit achieves over 92% accuracy when the *final* hidden state is quantized to one bit per coordinate. This tests readout-time compression, not repeatedly quantized recurrence or a proven minimal state. Wider models show seed sensitivity.

All 16 fits reduced training loss. All checkpoint parity tests serialize weights and intermediate hidden state and resume via an independently written row-dot-product implementation of the same architecture. This qualifies numerical migration; it does not demonstrate cross-model identity migration. Both experiments retain the full per-task results and every seed, including weak fits. No claims about welfare, consciousness or personal identity follow.

## Next frozen campaign: SELF-FS-03

Before running another experiment, prepare a manifest for 8 independent optimization seeds and at least 128 new confirmation roots. Use an externally held seed and holdout generation code independent from the training script. Include:
- Same-information, parameter-matched tanh/GRU/retention and structured state encoders, matched optimizer update counts and wall time.
- Counterbalanced new actor names, 3–8 actors, unseen ownership assignments and identity switches. Include equal-information bag and generic sequence controls.
- Multiple revisions and competing valid/invalid reasons; delayed effects, peer controls, independent self-prediction with Brier score.
- Quantize *every recurrent transition*, including checkpoint resume; test 1,2,4,8 bits and compress a shared state code rather than only final readout.
- Actual cross-architecture translation with frozen adapter and paired full continuation replay; independently reconstruct from semantic records, evaluate multi-edit intervention closure and distinguish numerical parity from semantic equivalence.
- Report root-paired signed ownership agreement, off-target rates, general task accuracy, calibration, confidence intervals clustered by root, training resources and seed effects. Preserve negative results and all model checkpoints.
- Exclude all evaluation descendants from DataGoblin. Export only verified new training episodes after rights, provenance, dedup and actual Aleph-token accounting.

Actual TRM, LDT, Baby Goblin and local endpoint adapters remain unexecuted; their checkpoints and runtime are unavailable in this connector execution environment.
