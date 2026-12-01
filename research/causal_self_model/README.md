# CSM-01 — Causal predictive self-model, December 2026

## Purpose

Rearchitect SMTK as a typed predictive state adjacent to a recurrent language core. Retain the existing ledger, McKinstry vectors, RePo allocator and externally governed commitment records. The new self-model estimates the agent's capability-conditioned action outcomes before decisions; its predictions can be falsified by a verifier. It is not a claim about consciousness, moral status, intrinsic self-preservation or general autonomous improvement.

## Literature review (primary sources, accessed 2026-12-01)

- Yoshizawa and Kanai, Functional Selves and AI Welfare, 2026-11-26, https://arxiv.org/abs/2611.35539: distinguish attribution, autobiographical memory, beliefs and commitments; require causal behavioral tests and distinguish functional equivalence from actual continuity.
- Sundaram, Sancaktar, Isola, Do LLM Agents Still Need to Be Told How to Self-Improve?, 2026-11-17, https://arxiv.org/abs/2611.23219: frozen agents organize context learning in bounded self-generated games. Transfer to external games motivates fixed external evaluation; the authors note causality and long-run plateaus remain unresolved.
- Li et al., Where Is the Self of a Large Language Model?, v7 2026-11-16, https://arxiv.org/abs/2610.16717: self-index representation and editing effects support controlled source-attribution tests.
- Tang et al., When Should Agents Remember?, 2026-11-10, https://arxiv.org/abs/2611.14326: candidate memories as falsifiable scoped hypotheses with transfer and regression gates.
- Yin et al., From Reflection to Co-Evolution, 2026-11-07, https://arxiv.org/abs/2611.10382: replay source decisions with/without candidate memory; distinguish local influence from transfer.
- Atkinson, Plunkett, Bau, Identifying Introspection From the Inside, 2026-10-05, https://arxiv.org/abs/2610.07186: attribution similarity across report and decision tasks is a potential signature of faithful reports in the studied setting.
- Ackerman, Selective Deficits in LLM Mental Self-Modeling, v3 2026-09-26, https://arxiv.org/abs/2603.26089: self-modeling task benefits from explicit reasoning traces; test a separate recurrent workspace.
- Hao and Ho, The Role of Self-Concept In Language Models, 2026-10-29, https://arxiv.org/abs/2610.39795: declarative identity SFT may induce preservation/replication preferences. Do not reward these or train a model to regard infrastructure, checkpoints or permissions as personal interests.
- Anthropic, Introspection Adapters, https://alignment.anthropic.com/2026/introspection-adapters/: lightweight elicitation of behavioral self-knowledge motivates a small, separable prediction head. Verbal reports remain untrusted until checked.

These are research leads, primarily recent preprints, not proof of a unified self-model theory. Store citation metadata only; no copied paper text is part of the corpus.

## Architecture

Let w be the ordinary recurrent workspace and b_i a compact predictive belief for authenticated actor i. Each b_i updates with a shared gated cell from actor-attributed evidence. A separate versioned ledger stores immutable receipts and authorized commitments. A report head consumes the same state as the action forecaster. The acting identity is an external binding, not a learned preference or goal.

At a recurrent boundary, forecast p(y | history, action, visit, checkpoint) and uncertainty; choose among a finite authorized task action set using external verifier utility minus actual measured resource cost. Include a reliable fallback. Preserve the original externally specified task objective. Actor-local slots are a proposed inductive bias; use bounded shared-context messages if the physical task couples actors. Measure selective causal effects, including peer-only, identity permutation, counterfactual outcome and neutral controls.

Use BPD on a frozen core/checkpoint to produce calibrated full-continuation effects. Store physical site, pass, checkpoint and factor identities, donor/control provenance, realized dose, confidence, and verifier outcome. Compare ordinary telemetry, gradient and dense depth critics before attributing gains to BPD. A detached causal estimate q(s,a) can enter the unbiased finite-action control variate:

    g = (R-q(s,a)) grad log pi(a|s) + sum_b q(s,b) grad pi(b|s)

R is the independently verified task return. Diagnostic importance is not the reward. BPD does not authorize changes. Refit or requalify the basis after core weight changes. See https://github.com/MoralityLabAI/BPD/pull/212 for the native objective, variance findings and failed promotion gates.

Three clocks: within-task recurrence; across-episode capability belief updates; externally supervised review of candidate memory/calibration/adapter updates. The last clock is a bounded offline gym protocol with immutable evaluator, separate partitions, explicit resource limits, human-controlled release and rollback. No shell/network/tool action or model/checkpoint promotion is delegated to the learner. No goal of preserving, copying or expanding its own deployment.

## Existing program alignment

- SMTK: ledger and context allocation; preserve stable provenance and distinguish semantic claims from actual observed outcomes.
- Nafsprobe: causal commitment edit and recovery tests; discrepancies must be validated against independent receipts rather than self-report alone.
- QSM-03: better Brier score need not improve utility when actions have little regime dependence. ASM-01 supplies a deliberately action-sensitive hidden-regime task. QSM-05 models drift, finite-memory error envelopes and detection.
- SELF-FS-02, PR #13: gated recurrent ownership binding on synthetic histories; CSM-01 compares fixed equal-size state and explicit outcome forecasts.
- DataGoblin Agonist: human taste, bounded original task construction, independent verifier, train-only exports. Gym controller may choose among a fixed set of experiment templates within a declared budget; evaluation roots and authority remain outside it.
- LoopedTransformers: keep explicit checked LDT state and latent TRM workspace; add a compact predictor/head and preserve physical tying. No modification of native trainer in this PR.

## Run

    node research/causal_self_model/csm01.mjs > /tmp/csm01.json

Node 18+, no dependencies. The 12 fits ran in a JS CPU execution environment. This is a learned synthetic development experiment, no pretrained-model/LLM or hardware result. Fixed seed roots are public. Training includes a verifier-scored randomly selected specialist action for each actor at each time step; the binary regime label is inferred from its action and outcome. Prior feedback represents the previous verified result, never a future outcome. Evaluation uses matched exogenous logs and counterfactual task reward; selected actions do not change the subsequent logs. All learners receive the same ordered evidence except the no-probe ablation. No shared task dynamics are present in this first gym.

## First results

192 train roots, 24 steps, 3 actors, 18 epochs, 4 initializations x 3 recurrent arms. Each seed has 3,456 Adam steps per fit. Each held-out world contains 128 distinct generated episode IDs; the initialization runs share data. Each episode root is generated from a disjoint seed/episode stream; exact semantic deduplication across worlds is not yet audited. Brier and utility are aggregated by episode, then seed. No claim of statistical significance with four seeds.

| Arm | parameters | persistent coordinates | nominal Brier | nominal utility | stale-probe utility | fast drift utility |
|---|---:|---:|---:|---:|---:|---:|
| generic gated | 141 | 6 | .12064 | .86615 | .79612 | .76048 |
| shared actor-slot gated | 19 | 6 | .11534 | .87156 | .79907 | .76530 |
| actor-slot without diagnostic | 19 | 6 | .14315 | .83803 | .83618 | .71085 |
| nominal Bayesian | known law | 3 probabilities | .11495 | .87176 | .79121 | .76982 |
| law-informed Bayesian | privileged law | 3 probabilities | .11495 | .87176 | .83551 | .80717 |

The learned slot model is more parameter-efficient here but is not parameter/FLOP matched. Its actor permutation invariance and peer isolation follow directly from the imposed factorization; they qualify implementation and not emergent selfhood. Generic and slot models both see identical actor-indexed evidence. A synthetic noisy diagnostic is only a proxy for a mechanistic signal. The label-free native BPD relevance remains untested in this new architecture.

Calibration candidate: scale the diagnostic in {0,.25,.5,.75,1}, choose via Brier score on 48 adaptation roots, then test on 64 separate stale-probe and 64 weak-probe falsification roots. Require transfer Brier improvement >=.002, nonnegative transfer utility and <=.01 utility degradation under weak-probe variation. All four seeds select scale 0 and pass. The simulator provides an external diagnostic-version scope. A global application would damage nominal performance by .0352–.0447 in the separate regression pool; stable scope therefore retains scale 1. The simulation has not tested a real version-discovery mechanism or mutable external persistence. On stale-probe evaluation roots, scoped utility improves .79907 to .83755 and Brier falls .17808 to .14649. A separately trained no-probe model is a strong control (.83618 utility). In this first experiment scoped and unconditionally chosen candidate agree on stale roots, so there is no evidence for additional benefit from the gate itself. Reversed diagnostics and faster drift expose the limits of the nominal learned model. All failures and metrics remain in csm01_report.json.

## Next bounded gym

Before any larger run, register separate development/confirmation task families and fixed effect floors. Include correlated actor regimes, counterbalanced identity and source IDs, hidden capability switches, delayed/missing and stale feedback, checkpoint mismatch, and interventions in both report and action channels. Use independent roots for each task law; match train tokens, state bits, parameter count, and compute by adjusting widths, and compare an equally expressive generic recurrent predictor, known-law Bayes, finite history, shuffled owner and shuffled diagnostics.

The next learned-model run should use fixed SFT curricula and real BPD factor receipts on a competent local looped core, with forecasts collected before action. Compare forecast-only, telemetry-only and BPD-assisted heads at the same verifier and CPU budgets. Require independent held-out gain and report faithfulness before using the head as a training input. Separate the incremental gain of a learned diagnostic from ordinary model output, and charge the intervention and calibration cost. No unattended model editing or deployment is in scope.
