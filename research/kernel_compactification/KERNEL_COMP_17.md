# KERNEL-COMP-17: learned finite-horizon behavioral quotient

Offline mathematical experiment building on the qualified KC16 exact quotient. All data are synthetic bounded subset-sum tasks. No real kernel hooks, secrets, network operations, real LLMs or deployment.

## Protocol

Two attainable domains from KC16 (sparse and clustered, weights alphabet 2/3/5/7/11/13, all nondecreasing lists up to length 5, deduplicated by exact truncated support). Fixed four-step horizon. Enumerate complete future-answer signatures using all multisets of permitted actions of length <=4. Addition updates commute, so canonical continuations cover all possible ordered continuation answers. Split initial masks by whole behavioral class (75% of classes train, rest held out); no test initial class occurs in training. Independently split ordered length-four histories into 65% train and 35% held out. Evaluate all test initial roots and up to 48 fixed training roots. Ground truth is deterministic bitset semantics, with the mathematical bitset recurrence proved equivalent to subset-sum in KC13. The JS implementation itself has not been formally verified.

Each network has a learned tanh encoder from truncated support bits, shared tanh recurrent transition with action embedding, and linear multi-Bernoulli readout of current query bits. No support bits are supplied after initialization. Actual full backpropagation through four transitions, Adam, 320 optimizer steps, batch 8, learning rate 0.009, three seeds and widths 4/8/16. Float64 arithmetic; inference quantizes only the hidden state after encoding and every transition to signed symmetric 4-bit or 8-bit levels (unused negative extreme), or leaves it float64. Weights and arithmetic are not quantized. Latent payload excludes weights, action input, horizon, alignment and metadata. Primary inference parameter counts are matched; auxiliary heads are training-only and unused at inference. Initialization and training-example sampling are matched across arms.

- Decision: current query-label BCE at all five states.
- Cone: same primary objective plus BCE on three randomly sampled non-query dependency-cone bits at each nonterminal step.
- Behavior: same primary objective plus BCE on three randomly sampled future-answer signature coordinates at each nonterminal step. The full signature defines the exact class; training uses sampled binary supervision, not a class-ID softmax or a complete certificate.

Auxiliary weight 0.65; equal auxiliary draws between cone and behavior, different head sizes and target distributions. No wall-clock compute matching or hyperparameter search. Held-out histories are excluded from recurrent training rollouts. Behavior auxiliary labels on training roots may include future answers for those histories, so the history-only split is rollout-disjoint but not necessarily label-disjoint. Main test uses both unseen initial classes and held-out rollouts; later states may coincide with training states. This tests approximate generalization, not an exact learned quotient.

## Results

Mean across three independently initialized models (matched seeds across arms). Vector accuracy requires every query bit correct at a state; trajectory accuracy requires every query vector correct at all five states. Main split: held-out initial behavioral classes and held-out histories.

| Domain | Width | Arm | Precision | Bit accuracy | Vector accuracy | Full trajectory accuracy |
|---|---:|---|---|---:|---:|---:|
| attainable-sparse | 4 | decision | float64 | 84.73% | 64.98% | 15.94% |
| attainable-sparse | 4 | decision | int4 | 84.57% | 64.54% | 14.81% |
| attainable-sparse | 4 | decision | int8 | 84.78% | 65.07% | 16.26% |
| attainable-sparse | 4 | cone | float64 | 84.32% | 64.98% | 15.86% |
| attainable-sparse | 4 | cone | int4 | 84.42% | 65.31% | 16.51% |
| attainable-sparse | 4 | cone | int8 | 84.23% | 64.70% | 15.78% |
| attainable-sparse | 4 | behavior | float64 | 83.79% | 63.82% | 14.33% |
| attainable-sparse | 4 | behavior | int4 | 83.59% | 63.48% | 14.81% |
| attainable-sparse | 4 | behavior | int8 | 83.78% | 63.75% | 14.25% |
| attainable-sparse | 8 | decision | float64 | 86.97% | 68.70% | 18.36% |
| attainable-sparse | 8 | decision | int4 | 86.81% | 68.41% | 17.47% |
| attainable-sparse | 8 | decision | int8 | 86.99% | 68.76% | 18.36% |
| attainable-sparse | 8 | cone | float64 | 86.85% | 68.20% | 17.87% |
| attainable-sparse | 8 | cone | int4 | 86.77% | 67.78% | 17.23% |
| attainable-sparse | 8 | cone | int8 | 86.88% | 68.26% | 18.20% |
| attainable-sparse | 8 | behavior | float64 | 86.23% | 67.63% | 17.79% |
| attainable-sparse | 8 | behavior | int4 | 86.16% | 67.55% | 17.07% |
| attainable-sparse | 8 | behavior | int8 | 86.23% | 67.67% | 17.79% |
| attainable-sparse | 16 | decision | float64 | 89.44% | 74.56% | 26.01% |
| attainable-sparse | 16 | decision | int4 | 89.19% | 74.01% | 25.28% |
| attainable-sparse | 16 | decision | int8 | 89.44% | 74.57% | 26.01% |
| attainable-sparse | 16 | cone | float64 | 89.69% | 74.94% | 28.50% |
| attainable-sparse | 16 | cone | int4 | 89.55% | 74.70% | 28.66% |
| attainable-sparse | 16 | cone | int8 | 89.73% | 75.01% | 28.74% |
| attainable-sparse | 16 | behavior | float64 | 89.60% | 74.09% | 26.81% |
| attainable-sparse | 16 | behavior | int4 | 89.60% | 74.15% | 27.38% |
| attainable-sparse | 16 | behavior | int8 | 89.63% | 74.09% | 26.97% |
| attainable-clustered | 4 | decision | float64 | 87.05% | 61.14% | 7.80% |
| attainable-clustered | 4 | decision | int4 | 86.97% | 61.10% | 7.99% |
| attainable-clustered | 4 | decision | int8 | 87.03% | 61.14% | 7.80% |
| attainable-clustered | 4 | cone | float64 | 87.17% | 61.79% | 7.88% |
| attainable-clustered | 4 | cone | int4 | 87.30% | 61.93% | 8.22% |
| attainable-clustered | 4 | cone | int8 | 87.17% | 61.79% | 7.90% |
| attainable-clustered | 4 | behavior | float64 | 87.32% | 61.34% | 8.12% |
| attainable-clustered | 4 | behavior | int4 | 87.25% | 61.21% | 7.82% |
| attainable-clustered | 4 | behavior | int8 | 87.31% | 61.35% | 8.09% |
| attainable-clustered | 8 | decision | float64 | 90.50% | 68.36% | 16.90% |
| attainable-clustered | 8 | decision | int4 | 90.37% | 67.81% | 15.77% |
| attainable-clustered | 8 | decision | int8 | 90.48% | 68.31% | 16.89% |
| attainable-clustered | 8 | cone | float64 | 89.80% | 66.25% | 14.33% |
| attainable-clustered | 8 | cone | int4 | 89.65% | 66.23% | 14.66% |
| attainable-clustered | 8 | cone | int8 | 89.82% | 66.26% | 14.32% |
| attainable-clustered | 8 | behavior | float64 | 90.28% | 67.58% | 15.27% |
| attainable-clustered | 8 | behavior | int4 | 90.27% | 67.46% | 15.37% |
| attainable-clustered | 8 | behavior | int8 | 90.28% | 67.54% | 15.16% |
| attainable-clustered | 16 | decision | float64 | 92.79% | 75.03% | 25.90% |
| attainable-clustered | 16 | decision | int4 | 92.86% | 75.04% | 25.80% |
| attainable-clustered | 16 | decision | int8 | 92.80% | 75.10% | 26.05% |
| attainable-clustered | 16 | cone | float64 | 92.34% | 73.40% | 21.78% |
| attainable-clustered | 16 | cone | int4 | 92.37% | 73.68% | 22.69% |
| attainable-clustered | 16 | cone | int8 | 92.35% | 73.46% | 21.80% |
| attainable-clustered | 16 | behavior | float64 | 92.46% | 74.35% | 25.03% |
| attainable-clustered | 16 | behavior | int4 | 92.45% | 74.18% | 24.76% |
| attainable-clustered | 16 | behavior | int8 | 92.46% | 74.34% | 25.02% |

The JSON stores per-seed metrics, history-only and class-only splits, primary train loss, weight fingerprints, parameter counts and quantized code collision diagnostics. A conflicting code is a quantized hidden state at the same depth shared by two distinct exact future signatures in evaluated histories. Counts are unique codes within model/depth, summed across depths and seeds in aggregate. Absence of observed collisions is not a proof of global injectivity. No exact learned quotient, statistical universal dominance, actual Inkling/Jev integration, or physical kernel performance is claimed. Sampled future-answer supervision does not establish a generalization gain at this budget. Consider exact quotient-target consistency, codebook transition learning and capacity/compute-matched controls next.

## Reproduce

```sh
node research/kernel_compactification/kernel_comp_17.mjs /tmp/kc17.json
node research/kernel_compactification/compare_json.mjs /tmp/kc17.json research/kernel_compactification/summary_17.json
```

Floating-point comparison uses existing numerical tolerance; integer counts are exact. Rounded fingerprints are diagnostic; library variation could affect training near decision thresholds. CI qualification remains required. All training runs executed in the authoring environment. No checkpoint weight arrays are committed; deterministic retraining is the reproduction path.
