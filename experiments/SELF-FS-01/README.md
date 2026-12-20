# SELF-FS-01 — Functional selfhood, intervention, migration and compactification

Source: Shun Yoshizawa and Ryota Kanai, *Functional Selves and AI Welfare: Multiple Realization, Content Similarity, and Moral Considerability*, arXiv:2611.35539v1 (2026-11-26), https://arxiv.org/abs/2611.35539. The paper is under arXiv's non-exclusive distribution license; this directory contains original experimental material, not a copy of the paper.

## Scope and falsification

This is an offline, CPU-only reference campaign. The toy teacher's causal structure is explicitly specified. Passing its tests establishes benchmark correctness and detectability, not consciousness, welfare, subjective continuity, autonomous identity, or the presence of a learned functional self. Even a generic controller with sufficiently expressive inputs can implement precisely the same policy: the matched ownership-blind arm tests a restricted null, not all generic agency. Separate content similarity, behavioral similarity, current autobiographical continuity, realized instances and moral status. Report a profile, never a moral threshold.

## Reproduce (Node 18+, no dependencies)

```sh
cd experiments/SELF-FS-01
node run.mjs
node history.mjs
node run.mjs export-train > train.jsonl
node run.mjs export-test > test.jsonl
node run.mjs export-gold > gold.jsonl
node run.mjs export-curriculum > curriculum.jsonl
node score.mjs test.jsonl gold.jsonl predictions.jsonl
```

Prediction records are {"id":"FS01-...","action":0} or action 1. Keep test/gold and all descendants out of training, including prompt traces and retrieval memory. The export has no target actions in test inputs. Gold is public/reconstructible in this reference suite, so its results are qualification only. Use concealed new root generators for confirmation. The scorer rejects missing, unknown, duplicate and malformed predictions and reports root macro accuracy, task profile and directional belief-intervention agreement.

## Experimental matrix

| ID | CPU qualification | Next learned-agent test |
|---|---|---|
| A | Paired owner assignment; signed effect and peer/neutral controls | Counterbalanced names/pronouns; ownership-specific recall |
| B | Selective memory edit; prior experience in event history | Recall and behavior after swap/deletion with matched distractors |
| C | Belief edit, disjoint held-out belief forecasts | Capability calibration and costly task allocation |
| D | Prior commitment, valid durable revision, placebo | Unprompted costly commitments with justified updates |
| E | Packed transfer, reconstruction, independent replay implementation | Real weight/context/memory or cross-architecture migration |
| F | Forked histories with divergent experiences and rollback | Novel independent post-fork episodes; dose response |
| G | Fitted logistic students with raw and interaction features | Train compact recurrent/TRM/LDT/Baby Goblin students |
| H | Exact finite behavioral and intervention signatures | Learn minimal sufficient latent code; held-out intervention closure |
| I | Student predicts post-belief-edit choices | Independent self-prediction before action; calibration and proper score |
| J | Two scripted votes and consensus with neutral control | Multi-agent shared commitments with individual/collective attribution |

## Mathematical extension

Let c(s) denote independently recorded semantic contents and K(s,i,q) the distribution of subsequent action for intervention i and query q. For a fixed common action space and declared probe/intervention set, define d(s,t)=sup_{i,q} TV(K(s,i,q),K(t,i,q)). This is a pseudometric. Its zero-distance relation induces a quotient. Mean disagreement across a finite probe suite is a separate graded empirical measure, not the maximum TV distance.

To obtain a transition-compatible quotient for deterministic edit maps E, define s~t when their observable policies agree after every finite word in E (including the empty word). If s~t, then e(s)~e(t) for any e in E: each continuation after e is also a word applied to the initial states. A single-edit probe is in general insufficient to establish full closure; in this specific finite construction it distinguishes every semantically distinct state, and the only discarded bit is a nuisance style bit that never affects semantic edit transitions or action.

A present-policy signature has 5 distinguishable configurations of owner/memory/goal (one inactive ownership state plus four active memory-goal combinations), 2 belief choices, 2 peer choices and 3 group-ownership/group-goal configurations. This yields 60 classes, requiring at least ceil(log2 60)=6 bits for a fixed-length lossless class code. Single-edit signatures distinguish 128 classes, requiring 7 bits. Seven raw semantic fields are sufficient. A distance tolerance alone is not necessarily transitive; use explicit bounded-diameter clusters, report their maximum intra-cluster distance and keep the original metric.

## Receipts

* Reference: 256 states, 84 queries per state, 10,752 train decisions and 10,752 held-out decisions, 16 assertions. Split parity excludes belief so an edited held-out belief state stays in the held-out partition.
* Interaction logistic student: 100% held-out accuracy versus cue-only 81.25% and raw-state 90.5878%. Features are derived from the toy rule and the state space is finite. Generalization beyond this family is untested.
* Longitudinal: 128 scripted histories, 24 decisions per signature, 8 assertions. Distinct state computation implementations agree. Reconstruction is generated from semantic contents and is a positive control, not a blind third-party reconstruction.
* Curriculum: 3,072 unique train-only reasoning texts; 1,259,008 JS string code units; label and score verification against oracle. Token counts require frozen Aleph tokenizer and cross-corpus deduplication. The generator eliminates nuisance style and irrelevant reason variations; train inputs remain highly templated.

## Welfare and research controls

Use sandbox actions, reversible state edits, explicit termination and checkpoint custody. Never infer moral standing from task accuracy. For confirmation, freeze hypotheses and decision thresholds before evaluation; run matched no-op, ownership-blind, shuffled-owner, persona-only, equally expressive generic control and neutral tasks. Keep capability and compute matched. Report signed effects, off-target changes and seed/root-paired uncertainty. Retain failures and don't select evaluation cases using observed performance.
