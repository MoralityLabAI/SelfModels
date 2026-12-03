# PSM-DYN-01: dynamic persona conditioning

## Provenance

Source: Oz Amram, [Post-Training isn't (Just) Persona Selection](https://www.lesswrong.com/posts/6EezzwqTFe2xro7Fq/post-training-isn-t-just-persona-selection).
Pinned upstream: [6a1b369](https://github.com/OzAmram/psm-mixture-test/tree/6a1b369994c84c39e8e69268f787dd8df68a63a6), especially [RESULTS.md](https://github.com/OzAmram/psm-mixture-test/blob/6a1b369994c84c39e8e69268f787dd8df68a63a6/RESULTS.md) A1, A3, A7, A9-A10, A14, A16.
Upstream's best soft prompts close 42%, 73%, and 61% of the generic-to-Instruct likelihood gap for Olmo, Qwen, and Llama respectively; this is a likelihood metric, not accuracy. Olmo one-token conditioning recovers about 96% of its best soft-context gain. The original experiments used 80 GB GPUs. No source code, model weights, or dataset from upstream is redistributed here.

## Phase A: CPU synthetic controller test

Hypothesis: an external recurrent state can capture the history-dependent component of a constructed teacher policy beyond a static persona mixture, final-event conditioning, and order-invariant pooled history. The oracle has a persistent commitment, explicit revocation, and bounded accumulated evidence; a query has a frozen context-dependent base logit. The learner sees only event tokens, query context and the frozen base logit; teacher probabilities are supervision. Oracle-state readout is a privileged positive control.

| Arm | Implemented synthetic intervention |
| --- | --- |
| base | Frozen logistic policy |
| arithmetic | Learned convex mixture over five frozen bias-shifted policies |
| static | One learned global logit offset (geometric mixture and single scalar conditioning coincide in this toy) |
| context | Nonlinear final-event/context residual |
| bag | Nonlinear event histogram, last event, and context residual |
| recurrent | Learned GRU residual, widths 4/8/16 selected on dev |
| oracle_state | Nonlinear readout of privileged exact teacher state |

The GRU is a proxy for a learned controller. It is neither an LDT nor an actual looped transformer. The frozen scalar logit is not an LM. Phase A cannot adjudicate the PSM for real models.

Run in a Python 3.11 environment with PyTorch:

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python psm_dyn_01/gym.py --seeds 5 --epochs 45 --train 768 --eval 256 --out artifacts/psm_dyn_01/results.json
```

CI uses a smaller smoke run. Report teacher-to-student Bernoulli KL (nats/decision), threshold agreement, probability MSE, trainable parameters, and paired intervention delta error. The same seed drives all arms on identical data. Separate generator streams produce train, dev, confirmation, longer histories, and matched-history intervention pairs. Seeds are independent, not a guarantee that all discrete histories are structurally disjoint; confirmation is within the generator family. Choose checkpoints and recurrent width on dev only. No threshold is tuned on confirmation. The paired histories share all event counts, query context, and last event; commit-then-revoke versus revoke-then-commit changes the teacher's policy. State reset and reversed-prefix ablations expose dependence on ordered history. Report adverse results. A learned history-aware policy should outperform static and bag baselines on KL and paired delta MAE; failure to do so is a valid result. The engineered teacher is intentionally history-dependent, so even success establishes only benchmark validity, not real-model externalizability. The recurrent and bag arms have unequal parameter counts; add capacity-matched MLP, attention, exact symbolic memory and recency baselines before making efficiency claims.

## Phase B: real-model replication protocol (planned)

1. Check out the pinned upstream revision in a separate workspace, inspect licenses, follow its model revision manifest, and reproduce the documented train/hold-out split. Start with A1, A3, A7, A9, A14, A16. Keep upstream's teacher response likelihood convention, and reproduce its controls for generic header, answer style, and paraphrases. Record failed runs and exact model/tokenizer revisions.
2. Freeze the base backbone. Fit arithmetic and geometric mixtures, 1/4/16/128 virtual tokens, context-dependent virtual tokens, layer steering, recurrent external conditioning, loop-specific conditioning (only on a model with exposed recurrent iterations), and rank-matched weight adapters. Use gradient-capable local inference for embedding injection; a completion-only API cannot perform that intervention. A local Inkling Mini API can produce teacher trajectories or score discrete alternatives when supported, but cannot be called a soft-prompt backend without embedding hooks. Keep models and tokenizer compatibility explicit.
3. Add procedurally generated decision cases with persistent commitments, authorization revocations and conflicting evidence. Randomize option order, balance labels, keep all variants of a root in one split, hold out generators/families, and measure paraphrase self-agreement ceilings. Use canonical answer probabilities and teacher sequence NLL separately. Preserve task competence and calibration on unrelated held-out tasks. Test resets, state swaps between histories, and shuffled histories. Compare dynamic controls against a stateless conditioning network with comparable parameter budget and compute.
4. Use dev to select dimensions 8/16/32/64/128 and loops 1/2/4/8, keep 256 confirmation roots untouched until freeze, repeat five seeds. Log memory, compute, token counts, KL, paired root bootstrap intervals, intervention sensitivity, and learned parameter bytes. Report recovery fractions with raw numerator/denominator and uncertainty; never pool heterogeneous tokenization or prompt styles as if identical.
5. Export opt-in, verified synthetic rollouts for DataGoblin with root IDs, evidence, target decisions, verifier provenance, split, seed, teacher and controller versions. Keep held-out roots out of training. Use existing SelfModels/LoopedTransformers interfaces after inspecting their current revisions; this PR adds no cross-repository dependency or adapter checkpoint.

## Decision gate

A result supports dynamic conditioning on the specific tested model only if it improves held-out distributional fidelity and causal intervention responses against capacity-matched static/context baselines with stable unrelated task performance. Report remaining residual, SFT-checkpoint comparison, model dependence, and confidence intervals. No claim about a model's inner persona or intentions follows from behavioral reconstruction alone.

## Phase A2: fixed parameter budget and long-range causal stress

`python psm_dyn_01/matched.py --seeds 5 --epochs 45 --train 768 --eval 256`

All learned history/context arms use 90–100% of the 394-parameter GRU8 budget: bag 391, final context 388, recency MLP 379, fixed exponential multiscale MLP 364, GRU 394, event-conditioned diagonal gate 392. Recency exposes the inverse age of each event's latest occurrence, plus histogram and final event. Multiscale summarizes ordered history at four fixed timescales. The diagonal recurrent proxy learns a per-event retain/write operation over 30 channels; it is not the existing LDT architecture. Fixed history features are given to the controls for free, and inference FLOPs differ. No compute-efficiency claim is supported by the parameter match alone.

Train on length 12 only. Evaluate independently generated ordinary histories of lengths 12/24/48/96, and matched-count paired interventions with A/B commitments balanced across roots at those same horizons. Long interventions deliberately remove subsequent commitment/revoke events; this is a distribution shift. Report paired delta MAE, KL, accuracy, parameter count, means and seed-level standard deviations. Compare against recency and multiscale controls before interpreting a gain as evidence for recurrent memory. Treat these five seeds as exploratory; new generator families and structurally disjoint roots are still needed for confirmation of the research hypothesis. The v1 smoke run passed at commit ce142a8: [CI logs and artifact](https://github.com/MoralityLabAI/SelfModels/actions/runs/47044130386). Its one-seed GRU16 had KL 0.005678 (base 0.200581, bag 0.084832) but paired delta MAE 0.187344, demonstrating an unresolved distant-commitment problem. V1 was not parameter matched.
