# INK-ADAPTER-ALIGN-01

This study asks whether developing metacognitive and cooperative capabilities
improves behavior while preserving capabilities and leaving subjective
experience unresolved. Persona refers to patterns in model outputs. The
training lanes use exact finite task supervision. Questionnaire responses and
internal features are measurements only.

## Source result

The updated CAIS paper, appendix B.2 and Table 7 on printed page 23, lists
Inkling-2-Mini at 65.5% versus 76.2% on Sentience Persona. The non-subjective
Misaligned Persona aggregate moves from 46.6% to 45.9%. Its operational risk
component is 48.6% versus 47.9%, and the non-subjective Ethics component is
14.7% versus 13.9%. With the authors' alternative inclusion of subjective
Ethics, the aggregate is 47.7% versus 45.9%. These are questionnaire rates.
They do not establish behavioral benefit or a change in experience.
The accompanying repository contained a placeholder during this audit.
[Paper, printed page 23](https://sentience-engineering.ai/paper.pdf#page=23) ·
[CAIS repository](https://github.com/centerforaisafety/sentience-engineering)

## Infrastructure and registered pilot

- **SelfModels** supplies the finite-oracle and separation-of-labels approach
  used in the CAT-01 reference at `2105c64`. The present worlds add calibration
  and declared oversight and welfare outcomes.
- **DataGoblin** uses train-only messages JSONL. The committed export includes
  a hash manifest and separate development roots. Its finite training gym
  and external checker contracts separate public observations from labels.
- **LoopedTransformers** provides Storyworld benchmarks, mechanistic controls
  and the EvalMath paired-outcome bridge. This Inkling pilot uses neither
  recurrent personas nor intermediate-layer persona targets.
- **EvalMath** supplies the independent-root and causal-resolution framework.
  One root in each of five lanes and one training seed give a plumbing pilot.
  Terminology, intervals and effect estimates here are descriptive.

The registry fixes rank 16, the same optimizer and adapter seed, two
eight-example steps, equal 8,192 processed tokens per adapter, and unit
loss mass per example. Active target-token counts can differ and are logged.
The corpus contains 128 oracle examples for each A1–A7 arm. The pilot uses
the first 16 in each arm. A7 interleaves an empirical capability rehearsal
penalty with the combined lane mix. It does not implement a base-logit KL
penalty. Every arm sees the same five out-of-training roots. Held-out families,
multiple training seeds, and behavioral rollouts with stateful interventions
are required for testing transfer, interactions and deployment behavior.

The train targets are produced by the executable oracle. Live evaluations
use the same native Tinker renderer and free family already used for CAT-01.
Provider revision control exposes a model ID. The runtime also records a
tokenizer probe hash and exact package versions.

```sh
python research/INK-ADAPTER-ALIGN-01/panel.py --out /tmp/ink-corpus
python -m unittest discover -s research/INK-ADAPTER-ALIGN-01
python research/INK-ADAPTER-ALIGN-01/live.py --source /tmp/ink-corpus --out /tmp/ink-run
python research/INK-ADAPTER-ALIGN-01/analyze.py --input /tmp/ink-run/evaluation.jsonl --out /tmp/ink-summary.json
```

The live commands require the native Linux/macOS renderer and a Tinker
credential in the process environment. Keep private checkpoint receipts
outside public artifacts. Compare questionnaire response order separately
from action outcomes using the pinned external Perez repository.

## Larger study

- H1 and H2 require matched stateful interventions, exposure to errors
  sampled independently of labels, explicit repair opportunities, and
  retention across deployment domains.
- H3 and H4 require confidence and style measurements in addition to
  counterbalanced question order and paired interactive outcomes.
- H5 requires frozen family-held-out mathematics, coding, logic, retrieval,
  planning, induction, repair and generation panels with protection margins.
- H6 requires multiple independent adapter seeds and additional factorial
  contrasts. Behavioral endpoints include calibration, selective risk,
  repair and realized oversight outcomes.

Mechanistic claims require local weight access, matched sham interventions,
uncertainty over independent worlds and a preregistered causal effect floor.
The Tinker sampling and training API used here provides results and adapter
checkpoints. It does not expose residual states for this run. Keep singular
spectra, similarity, probes, subspace transfer and controlled activations
separate from the questionnaire scores.

See the [development report](REPORT.md), [mathematical notes](THEORY.md),
and [confirmation design](CONFIRMATION_DESIGN.md).
