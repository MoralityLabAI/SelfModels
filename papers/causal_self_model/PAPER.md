# Causal Predictive Self-Models for Recurrent Language Agents

**Working research paper | 1 December 2026 | CSM series**

## Abstract

A self-model can be tested by its predictions of a system's own task-conditioned capabilities, its response to independently controlled interventions, and the utility of decisions made from those predictions. We propose a predictive state adjacent to a tied recurrent workspace, coupled to an authenticated event ledger, a finite action allocator, and a separately governed mechanism-diagnostic channel. Initial synthetic experiments compare an actor-factorized recurrent predictor with a generic recurrent predictor at equal persistent-state coordinate count. The factorized predictor requires fewer trainable parameters and achieves comparable nominal decision utility. A scoped recalibration experiment shows how stale diagnostics can harm utility and how separately validated calibration can recover performance. These are engineering and development results. The paper specifies tests for correlated capabilities, report/action faithfulness, native behavioral parameter decomposition (BPD), and bounded verifier-guided curriculum improvement.

## Research question

When does a persistent, intervention-sensitive predictive state add operational value to a recurrent learner, relative to an equally informed generic controller? We distinguish forecast calibration from decision utility and mechanism-specific effects from correlations. A functional self-state may be useful without warranting any conclusion about phenomenal experience or moral status.

## Formal framework

At task time t let x denote permitted observations, h the ordinary recurrent workspace, b the predictive state, and a an externally specified legal action. A checkpoint identifier c binds model-dependent diagnostic claims. The head predicts a distribution over independently scored outcomes conditional on (x,h,b,a,c). For a finite legal action space, decision utility is the expectation of the external outcome score less measured resource cost. Forecast quality is assessed with proper scoring rules; useful self-modeling requires additional decision value in situations in which knowledge of the acting system's condition changes the best action.

Ownership and provenance are part of the typed observation interface. They neither add a utility term for continued existence nor confer permission to revise commitments or deployment. Candidate changes are sandboxed and require external approval before any real promotion. In all experiments below the evaluator and objective are fixed.

## Architecture and initial evidence

The following dossier preserves the original technical design, bibliography, CSM-01 results, limitations and next registered research questions. The executable source and raw results remain in the research subfolder rather than being duplicated into the manuscript.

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

Calibration candidate: scale the diagnostic in {0,.25,.5,.75,1}, choose via Brier score on 48 adaptation roots, then test on 64 separate stale-probe and 64 weak-probe falsification roots. Require transfer Brier improvement >=.002, nonnegative transfer utility and <=.01 utility degradation under weak-probe variation. All four seeds select scale 0 and pass. The simulator provides an external diagnostic-version scope. A global application would damage nominal performance by .0352–.0447 in the separate regression pool; stable scope therefore retains scale 1. The simulation has not tested a real version-discovery mechanism or mutable external persistence. On stale-probe evaluation roots, scoped utility improves .79907 to .83755 and Brier falls .17808 to .14649. A separately trained no-probe model is a strong control (.83618 utility). In this first experiment scoped and unconditionally chosen candidate agree on stale roots, so there is no evidence for additional benefit from the gate itself. Reversed diagnostics and faster drift expose the limits of the nominal learned model. All failures and metrics remain in [CSM-01 report](../../research/causal_self_model/csm01_report.json).

## Next bounded gym

Before any larger run, register separate development/confirmation task families and fixed effect floors. Include correlated actor regimes, counterbalanced identity and source IDs, hidden capability switches, delayed/missing and stale feedback, checkpoint mismatch, and interventions in both report and action channels. Use independent roots for each task law; match train tokens, state bits, parameter count, and compute by adjusting widths, and compare an equally expressive generic recurrent predictor, known-law Bayes, finite history, shuffled owner and shuffled diagnostics.

The next learned-model run should use fixed SFT curricula and real BPD factor receipts on a competent local looped core, with forecasts collected before action. Compare forecast-only, telemetry-only and BPD-assisted heads at the same verifier and CPU budgets. Require independent held-out gain and report faithfulness before using the head as a training input. Separate the incremental gain of a learned diagnostic from ordinary model output, and charge the intervention and calibration cost. No unattended model editing or deployment is in scope.

## Evidence and reproducibility

- [CSM-01 source](../../research/causal_self_model/csm01.mjs)
- [CSM-01 complete receipt](../../research/causal_self_model/csm01_report.json)
- [Paired receipt audit](../../research/causal_self_model/receipt_audit.json)
- [BPD-LOOP-RL campaign](https://github.com/MoralityLabAI/BPD/pull/212)
- [SELF-FS-01/02](https://github.com/MoralityLabAI/SelfModels/pull/13)

## Discussion

The initial comparison motivates a compositional representation of capability state. The next comparison must distinguish that architectural bias from parameter count and compute differences. In particular, independently evolving actors create a setting where complete separation is advantageous by construction. Correlated regimes require an explicitly scored communication mechanism. Similarly, changes in the diagnostic model require independent predictive evidence of a scope change rather than an assumption of an available version tag.

A mechanistic signal can inform an outcome predictor or a corrected control variate. It must earn its role through matched causal controls and independent task outcomes. The native BPD experiments cited above already warn that reduced gradient variance need not produce resource-adjusted downstream improvement.

This manuscript remains a living draft; new experiments and negative results will be added as separate sections with immutable source and receipt links.

## CSM-02/03: Conditional communication and matched recurrent capacity

Source commit [b371294](https://github.com/MoralityLabAI/SelfModels/commit/b371294f87c17c4f9a6dd822f8e71395b54b704b). [Executable](../../research/causal_self_model/csm02.mjs) and [full receipt](../../research/causal_self_model/csm02_report.json).

The follow-up introduces common latent capability regimes. Independent actors follow separate two-state Markov chains. Coupled actors receive state-specific deviations from a common binary Markov regime. The training mixture has 96 independent and 96 coupled roots, each 20 steps. Diagnostics and previous-time verifier feedback are actor indexed. A public coupling category is supplied to all model arms. Six initialization seeds and four recurrent arms yield 24 fitted models, each with 79 allocated parameters, nine persistent recurrent coordinates and 2,688 Adam steps. Both the absolute and relative query-conditioned arms have invertibly related observations with the actor ID. Local and scoped masks reduce access to peer evidence by design and therefore differ in effective feature capacity; the allocated parameter and recurrent coordinate counts are equal. No FLOP or wall-cost parity claim is made.

| Arm | Independent utility | Coupled utility | Weak coupling | Stale coupled diagnostic |
|---|---:|---:|---:|---:|
| Absolute identifiers | .81650 | .84328 | .73493 | .73888 |
| Relative identifiers | .87616 | .84676 | .74397 | .73236 |
| Scoped communication | .88093 | .85543 | .72616 | .74454 |
| Isolated slots | .88098 | .80676 | .74188 | .72537 |
| Known-law exact Bayesian reference | .88347 | .86176 | .78804 | .81032 |

Each held-out condition has 144 public roots, shared across initializations. The generator checks exact observed-history disjointness. The known-law reference enumerates joint states and conditions on delayed observations; the realized sample utility is not a guaranteed upper bound on every finite test sample.

Scoped communication improves coupled utility over isolated slots by .04867 and has negligible difference in independent utility. Its mean absolute peer-probe intervention effect is zero for independent actors by construction, and .12399 for coupled actors. A coupled peer-probe intervention changes the selected action in .29653 of evaluated prefixes. These edits are sensitivity checks, including insertion of a previously absent probe; they do not identify a native BPD mechanism. Cyclic actor renaming is approximately, not exactly, invariant because the actor ID remains in the learned inputs. Mean absolute renaming errors are .01939 and .01243 in the respective conditions.

At inference, uniform quantization is applied after **every** recurrent transition, including feedback updates. The scoped model's one-bit-per-coordinate code has nine persistent bits for all three actor slots (three bits per queried actor), excluding model parameters, actor metadata, inputs and workspace. It retains independent/coupled utility .86564/.85116; two-bit coordinates yield .87842/.85353. This is post-training quantization, not a minimality proof.

The weak-coupling result is a substantive failure of the scoped prior: the public category alone does not tell the model how informative peer observations actually are. The learned self-state also suffers from stale and reversed diagnostic laws. This motivates calibration of uncertainty about the coupling law rather than merely a binary communication mask.

## CSM-08A: Untagged calibration with endogenous outcome feedback

Source commit [93aea6d](https://github.com/MoralityLabAI/SelfModels/commit/93aea6d7212fc8253a293d11b25a7de0816fe87b). [Executable](../../research/causal_self_model/csm08a.mjs) and [full receipt](../../research/causal_self_model/csm08a_report.json).

This reduced development pilot reuses three frozen CSM-02 scoped checkpoints. Six hypotheses cross local/full communication with diagnostic sign scales +1, 0 and -1. Each policy runs the same six predictive hypotheses, carrying 54 recurrent coordinates, plus hypothesis weights and delayed-feedback bookkeeping. A leaky online log-score update uses only the verifier result released from the preceding time step. Feedback has a fixed audit opportunity, otherwise it comes from the selected specialist action. Fallback supplies no hidden-regime label. In the decoy arm, expert weights update using a different actor's prediction against the available feedback; the predictor's input feedback remains correctly attributed. This isolates an error in expert-credit attribution. The adaptive policies do not receive the true regime label.

An initial larger pilot exceeded the execution limit and produced no receipt. The smaller executed configuration uses 12 development and 32 evaluation roots per environment, 40 steps, and seven environments, including five hidden transitions after step 20. The fixed robust expert is selected on development roots; all three choose the nominal full-communication expert. The same exogenous hidden-state tapes are used for each policy. Chosen actions alter the future observation/feedback sequence; they do not change the physical regime dynamics. The initializations share these roots.

| Policy | Post-shift utility (five environments) | Post-shift Brier | Stable-world utility |
|---|---:|---:|---:|
| Fixed nominal / dev-selected | .74971 | .21945 | .81837 |
| Static uniform mixture | .77381 | .21088 | .78256 |
| Decoy attribution | .78927 | .19456 | .80383 |
| Adaptive, fixed audits only | .79430 | .18920 | .81615 |
| Adaptive, all available verified feedback | .79623 | .18626 | .82040 |
| Privileged scope selection | .82563 | .15473 | .86424 |

The adaptive mixture gains .02241 post-shift utility over the static mixture and .04652 over the fixed expert. The gain over the audit-only control is only .00192. The decoy attribution control reaches .78927, indicating that the experiment has not isolated a strong ownership-specific benefit. In the weak-coupling world, adaptive post-shift utility is .74131, slightly below the static mixture's .74537. Under reversed diagnostics, adaptive utility is .78835 versus .60302 for the fixed nominal calibration; the decoy reaches .80346. The privileged scope policy is given the simulator's regime category and selects a corresponding bank member. It is not an exact Bayes oracle for the weak-coupling world.

These results justify studying verifier-calibrated, scoped beliefs about diagnostic reliability. They do not qualify a promotion gate: the experiment is small, public, selected after an execution timeout, and the hypothesis bank increases recurrent memory and compute. Feedback availability is policy-dependent. No core weights or external artifacts are changed by the evaluated learner. No native BPD component intervention, active experiment selection, or autonomous curriculum benefit is established.

## Revised architecture and next experiments

Replace the binary communication mask with an uncertain, externally bounded association model. Preserve actor-specific state as the default and allow shared evidence through a calibrated relation estimator. Track diagnostic reliability as a belief conditional on checkpoint, site, pass, actor and task law, with change-point or mixture updates when verified predictions fail. Treat conflicting evidence as uncertainty. The persistent event ledger remains the source of identity and authorized commitments.

The next preregistered experiment should compare a memory- and CPU-matched single adaptive recurrent cell against expert mixtures, exact candidate-law filtering and a generic controller. Vary coupling strength continuously, distinguish informative from misleading peer evidence, and audit selective report/action interventions on fresh roots. For CSM-06, freeze a human-specified gym bank, independent verifier, resource budget and untouched transfer cohort; let a bounded curator choose train-only task samples. Measure actual downstream learner uplift relative to uniform, loss, gradient, shuffled-diagnostic and competence-aware controls. Keep model promotion, checkpoint replacement and any external side effects outside the learner. Native BPD work should use the pinned fitted-factor receipts and dose-matched controls already specified in BPD PR #212.

## CSM-09: Learned signed association and diagnostic gates

Source commit [8d81aef](https://github.com/MoralityLabAI/SelfModels/commit/8d81aef9363275e792857cbd25fc47838b3f060a). [Executable](../../research/causal_self_model/csm09.mjs), [architecture receipt](../../research/causal_self_model/csm09_report.json), [paired audit](../../research/causal_self_model/csm09_audit.json).

CSM-02 exposed the weakness of a binary coupling category. CSM-09 removes that category from the predictor's inputs. A delayed joint audit provides previous-time verified states for all actors, and a preceding diagnostic can be matched to its corresponding audit. Exponentially discounted signed agreement and effective observation counts form separate estimates of actor association and diagnostic reliability. These statistics use only already released evidence. They are additional persistent state, not included in the nine neural recurrent coordinates.

For queried actor i and peer j, let c_ij and n_ij be the discounted signed association estimate and normalized count, and let r_j and m_j be the diagnostic reliability estimate and count. Learned gates are

    s_ij = tanh(theta_0 + theta_1 c_ij + theta_2 n_ij)
    d_j  = tanh(phi_0 + phi_1 r_j + phi_2 m_j).

Own evidence has association gate one. Peer diagnostics are multiplied by s_ij d_j, while peer audit feedback is multiplied by s_ij. The same six gate parameters are shared across actor-relative slots. The recurrent cell also sees the underlying summary statistics. A raw-evidence control uses its six additional parameters in an additive forecast readout; a misbound control permutes the statistics used by the gate. These models have equal allocated parameter count (121), persistent neural coordinates (9) and optimizer budgets, but different mathematical operations and effective evidence access. They are not wall-clock- or FLOP-matched.

Four initialization seeds cross three arms (12 actual fitted gated RNNs). Each fit uses 192 public training histories with 24 steps, three actors, continuously varied transition and reliability laws, and 14 epochs (2,688 Adam updates). Six held-out environments contain 96 new histories each. A separate 384-root train-only candidate bank is reserved for CSM-06A. Exact observable-history overlap is checked across the pools. Finite-difference checks on eight selected parameter coordinates per fit give maximum absolute gradient error 1.73e-11. This is a sampled derivative check, not an exhaustive proof.

| Environment | Raw evidence | Learned gates | Misbound gates |
|---|---:|---:|---:|
| Independent | .85824 | .85712 | .85558 |
| Strong coupling | .83188 | .83458 | .82364 |
| Weak coupling | .75489 | .75565 | .75241 |
| Signed coupling | .80513 | .81073 | .79651 |
| Stale diagnostics | .75652 | .76274 | .75765 |
| Hidden coupling shift | .75842 | .76284 | .76348 |
| Equal-environment macro | .79418 | .79728 | .79154 |

Macro Brier scores are .18685, .18361 and .18988 respectively. The learned-gate macro utility exceeds the raw and misbound controls on all four shared model-initialization seeds. The mean absolute utility advantage over raw is only .00310. These are development estimates over shared synthetic task cohorts, not independent replications or a significance claim.

The mean absolute peer gate is .667 under strong coupling versus .507 under independence and .435 under weak coupling; the mean absolute diagnostic gate falls from .814 in strong coupling to .634 under stale diagnostics. Gate magnitude is a property of the learned predictor, not itself an identified causal association coefficient. In independent worlds, removing direct peer evidence changes the forecast by .04785 on average in the learned-gate arm, compared with .03218 in the raw arm. Summary statistics remain available during this intervention; it is a direct-evidence ablation rather than a complete peer-information removal. The architectural isolation problem remains unresolved. No native BPD measurements, action-dependent observation dynamics, verified changes to external models, or concealed confirmation are present.

## CSM-06A: Does mechanistic curriculum selection improve the learner?

[Complete training receipt](../../research/causal_self_model/csm06a_report.json).

This experiment initializes each of four arms from the same seven-epoch CSM-09 warm start per seed. The gym curator receives 48 shared eight-root candidate pools and selects four roots from each pool. The four arms are uniform, highest verifier loss, loss plus a finite mechanistic proxy, and loss plus a permuted proxy. The proxy is the positive increase in the acting-actor's verified log loss after removing direct peer evidence over the candidate history. All arms perform both clean and ablated forecasts on every candidate, then receive exactly 192 optimizer updates, 1,344 forward calls and 576 backward calls. Repeated candidate exposure is possible; these are optimizer presentations rather than distinct admitted corpus roots. No cheaper-arm reinvestment or measured wall-cost comparison is supplied.

| Selector | Equal-environment macro utility | Brier | Selected mean mechanism effect |
|---|---:|---:|---:|
| Uniform | .79625 | .18455 | .02417 |
| Loss | .79177 | .18732 | .01363 |
| Mechanistic + loss | .79197 | .18721 | .01573 |
| Shuffled mechanism + loss | .79143 | .18739 | .01364 |

Uniform exceeds the mechanistic selector on all four seeds. The mean mechanistic-minus-uniform utility difference is -.00427; the difference against loss alone is +.00021. This is a negative result for the chosen proxy and selection policy, and is consistent with previous BPD pilot limitations. It does not establish that mechanistic curriculum selection generally fails. The proxy is synthetic, not a fitted native BPD basis. All evaluation roots remain outside the candidate pools.

### Revised gym objective

The curator should estimate the value of a training action through its effect on a separately evaluated learner. Define prospective learning gain for a training candidate e as U_dev(theta after a bounded update on e) minus U_dev(theta before the update), less the measured cost of the update and evaluation. Mechanistic features are potential predictors of this quantity, alongside loss, gradient norm, difficulty, diversity and calibration error. Train any gain predictor on a disjoint collection of actual bounded update receipts and evaluate it against uniform, loss, gradient and matched shuffled-feature controls. Include a no-update control, an equal-wall-cost uniform reinvestment arm, and a completely untouched task-law transfer cohort. Keep the candidate pool and allowed actions human-specified and the evaluator immutable. Any promotion of checkpoints remains a separate authorized review.

The proposed next architecture uses shrinkage-aware signed association estimates, and treats diagnostic reliability and predictive uncertainty as distinct. CSM-09 gives a small matched-budget engineering result for such gates, with the stated effective-capacity limitation. A stronger experiment must account for all persistent statistics and compare a calibrated single-cell controller against equal-total-state Bayesian and generic controls; it should test whether communication is necessary before optimizing it. No unrestricted self-modification or deployment is part of this research.

## CSM-06B: Measured local learning gain and transfer failure

[Source](../../research/causal_self_model/csm06b.mjs), [144 measured fork targets](../../research/causal_self_model/csm06b_meta.json), [continuation receipt](../../research/causal_self_model/csm06b_report.json), [posthoc development replay](../../research/causal_self_model/csm06b_dev_audit.json).

The curator predicts the actual change in smooth external task utility after a single norm-clipped SGD update (step size .08). The smooth decision policy uses a softmax over the two forecasted specialist success probabilities and fixed fallback utility .76, at temperature .12. Its expected return is computed against verifier labels. Hard argmax/fallback decisions are scored separately at transfer. Calibration trains on three learner seeds at two checkpoints, 24 distinct candidate histories per checkpoint, for 144 isolated fork trials. The parent model remains unchanged. The target is positive in 66 trials, negative in 78. A ridge regressor sees candidate loss, gradient norm, first-order development utility alignment and forecast uncertainty. A full variant adds two matched peer-removal features; a shuffled variant permutes them. The feature is a synthetic direct-evidence ablation, not native BPD.

Four other initialization seeds supply a prospective 16-candidate-per-seed ranking audit and matched continuation comparison. Calibration histories, candidate pools, meta-development, selection-development, ranking-audit histories and final histories are separate (exact observable histories checked). The selection-development pool contains 12 histories from the training-law generator. The six public transfer laws differ from CSM-09's laws and from the calibration distribution. Each continuation chooses one of six candidates in 48 rounds. All six selectors use 48 actual updates, 2,016 forward sequence calls and 1,440 backward sequence calls; the reinvested uniform arm uses 480 updates and 1,440 calls in each direction. These are sequence counts rather than hardware timings. Shared warm starts, meta-training, forecast audit and final scoring have additional costs. No-update has zero continuation cost.

| Local gain predictor | Pair ordering accuracy | Gain RMSE |
|---|---:|---:|
| Exact first-order alignment | .99167 | .00006045 |
| Learned basic | .97917 | .00005650 |
| Learned causal features | .97708 | .00005717 |
| Shuffled causal features | .97708 | .00005720 |
| Training loss ranking | .39583 | n/a (different units) |

| Continuation | Hard transfer macro utility | Smooth transfer macro utility |
|---|---:|---:|
| No update | .774608 | .742935 |
| Uniform | .774553 | .742931 |
| Loss | .776603 | .742686 |
| First-order alignment | .758970 | .735862 |
| Learned basic | .756182 | .734456 |
| Learned causal | .756182 | .734456 |
| Shuffled causal | .756152 | .734449 |
| Uniform reinvestment | .773219 | .742793 |

Basic and causal-feature predictors produce bitwise identical final weight arrays on all four seeds. The local ranking result provides no evidence of additional causal-feature value. The saved-weight development replay shows that causal-feature selection raises smooth selection-development utility from .780231 to .790926, while hard transfer drops from .774608 to .756182. All four seeds show that sign reversal. The smooth transfer objective declines too, so the result cannot be explained solely by hard policy thresholds. This is evidence of development-objective mismatch in this fixture, not a general impossibility theorem about gain prediction.

## CSM-06C: Multi-law calibration and robust selection

[Source](../../research/causal_self_model/csm06c.mjs), [full paired receipt](../../research/causal_self_model/csm06c_report.json).

Following the CSM-06B negative result, a separate exploratory comparison uses four new initialization seeds, new final law parameters and new histories. The candidate bank expands to include diverse development-law examples. Six development families cover independence, strong/weak/signed coupling, stale diagnostics and a hidden shift, with six roots per family; all final families use distinct parameters. Nominal alignment sees 36 training-law development roots. Other selectors receive the same number of sequence gradients from the six-family development pool. Diverse mean ranks candidates by average first-order gain. Worst-two averages gradients of the two currently lowest-utility development groups. Maximin ranks the minimum predicted improvement across all six groups. Ordinary uniform and loss controls perform the same diagnostic/gradient work without using it.

Each non-reinvesting training arm gets 36 actual updates, 2,376 forward sequence calls and 1,944 backward sequence calls. Uniform reinvestment gets 648 updates at 1,944 calls in each direction. Four seeds share each fixed public evaluation cohort (64 roots per family).

| Selector | Hard transfer macro | Mean per-seed worst-family utility | Smooth transfer macro |
|---|---:|---:|---:|
| No update | .767789 | .715182 | .738027 |
| Uniform | .768780 | .717702 | .738340 |
| Loss | .775154 | .738867 | .740328 |
| Nominal alignment | .768788 | .716452 | .736592 |
| Diverse mean | .771701 | .726178 | .738464 |
| Worst-two | .774692 | .737057 | .738975 |
| Maximin | .769755 | .717702 | .738370 |
| Uniform reinvestment | .772418 | .723132 | .740923 |

Worst-two exceeds no-update macro and worst-family utility on every seed. Mean absolute improvements are .00690 and .02188. Ordinary loss remains descriptively better in hard utility and worst-family utility; uniform reinvestment leads the smooth transfer score. The two follow-ups are different experiments, so the CSM-06C uplift cannot be attributed exclusively to the objective change: the candidate bank, roots, law parameters, seeds and budgets changed too. Within CSM-06C the arms share the same expanded bank and fixed budget, giving a meaningful internal comparison.

### Implications for the self-improvement gym

A mechanistic predictor should be evaluated for *incremental transfer value* after cheap gradients and loss are supplied. Local gain is nearly predictable by the first-order Taylor term when updates are small and a fixed smooth objective is used. A curator can exploit that fact and still select a poor curriculum for the actual transfer distribution. The evaluation problem therefore needs explicit law coverage, protected core capabilities, independent root custody, and cost-normalized competing baselines.

For the next run, keep simple loss and uniform reinvestment as mandatory controls. Measure multi-update gains, cross-family regressions, longer-depth extrapolation, and the incremental value of native BPD effects after conditioning on gradient alignment and loss. Use a distinct externally governed confirmation set with frozen effect floors and no mid-run tuning. Current evidence remains synthetic, public, unreplicated on a pretrained SLM, and unmatched in wall-clock cost. No model promotion is justified.

## CSM-06D: Finite-horizon gain, residual prediction and exact lookahead

[Executable](../../research/causal_self_model/csm06d.mjs), [meta-calibration](../../research/causal_self_model/csm06d_meta.json), [aggregate and paired audit](../../research/causal_self_model/csm06d_aggregate.json). Full seed receipts: [401](../../research/causal_self_model/csm06d_seed401.json), [409](../../research/causal_self_model/csm06d_seed409.json), [419](../../research/causal_self_model/csm06d_seed419.json), [421](../../research/causal_self_model/csm06d_seed421.json).

The target extends CSM-06B to four sequential norm-clipped SGD updates at step size .20, recomputing the supervised gradient at each successive checkpoint. Each candidate block has four distinct histories. A predictor estimates the residual between measured change in smooth verifier utility and summed first-order alignment at the initial checkpoint. Inputs are mean supervised loss, gradient norm, initial development alignment, forecast uncertainty and the norm coherence of the summed clipped gradients. Two extra features measure the signed loss effect and forecast displacement under direct peer-evidence removal. A shuffled-feature control preserves feature marginals. These are synthetic causal proxies, not native BPD factors.

Meta-calibration uses three seeds (379,383,389), two warm checkpoints per seed and twelve blocks per checkpoint, giving 72 measured blocks containing 288 distinct candidate histories. The base learner is never mutated during a fork trial. Thirty-four measured targets are positive and 38 negative. The meta warm histories, calibration histories, selection-development histories, predictive audit, continuation candidates and final evaluation histories are distinct by exact observed-history key. The calibration and selection pools each contain four histories from each of six development laws. Fresh final-law parameters differ from both development and previous CSM-06C evaluation. The four evaluation initialization seeds are 401,409,419,421. All seeds share their fixed public evaluation cohorts (64 histories per final law); there is no concealed confirmation.

The frozen continuation protocol runs twelve rounds of four candidate blocks. Every non-reinvested selector pays for all four actual candidate forks and commits only one fork in the simulation. This intentionally pads cheaper selectors, enabling a matched diagnostic comparison and an exact-development-lookahead control. Per seed and selector: 192 executed optimizer updates, 48 committed updates, 2,976 forward sequence calls, 1,440 backward sequence calls. The uniform reinvestment control uses 480 updates and 1,440 forward/backward calls each. Shared warm-up, meta-training, ranking audit and final evaluation are additional overheads. These are sequence counts, not wall-clock or FLOP matches. Exact lookahead is a local development oracle, not a transfer oracle. No actual deployment or checkpoint promotion occurs.

### Prediction audit

Sixteen new four-update blocks per evaluation seed (64 total), disjoint from continuation candidates. Mean of seed-level metrics:

| Predictor | Gain RMSE | Pearson correlation | Pairwise order accuracy |
|---|---:|---:|---:|
| Summed first order | .00227249 | .80275 | .82917 |
| Learned basic residual | .00121557 | .89143 | .79375 |
| Learned causal residual | .00121855 | .89308 | .78958 |
| Shuffled causal residual | .00119833 | .89494 | .79583 |

A fitted residual reduces numerical error by roughly 46% relative to the first-order prediction, but does not improve ranking. Correctly attributed causal features do not add resolved predictive value over the basic or shuffled control.

### Continuation and transfer

| Selector | Hard transfer macro | Mean per-seed worst-law utility | Smooth transfer macro | Selection-dev smooth utility |
|---|---:|---:|---:|---:|
| No update | .771696 | .723027 | .739399 | .758267 |
| Uniform | .769192 | .716797 | .738610 | .756988 |
| Loss | .775094 | .735983 | .739860 | .756307 |
| First-order alignment | .770017 | .711966 | .739159 | .760710 |
| Basic residual | .771028 | .716751 | .739162 | .760102 |
| Causal residual | .771033 | .717227 | .739239 | .759953 |
| Shuffled residual | .768046 | .704655 | .738368 | .760758 |
| Exact dev lookahead | .769670 | .709863 | .739052 | .761685 |
| Uniform reinvestment | .769530 | .710781 | .738350 | .759721 |

Loss selection exceeds the unchanged learner in hard transfer macro utility on all four seeds. Exact lookahead improves smooth development utility on all four seeds, yet decreases hard transfer on three; its mean smooth transfer utility also falls. The causal-minus-basic transfer differences are +.000326, 0, 0 and -.000304; two final weight vectors are exactly identical. This does not justify a mechanism-specific training claim. The ranking and cost results also do not justify replacing cheap loss selection with the expensive fork-based curator.

### Next architectural hypothesis

CSM-06B through 06D reveal an objective-transfer problem even with measured finite-horizon gain and multi-law development evaluation. Consider a checkpoint-local *generalization envelope*: candidate benefits must survive separate development subgroups and regression checks, with abstention/no-update available. Compare an independently calibrated lower-confidence bound, family-balanced loss and uniform reinvestment. Freeze the candidate bank and acceptance criteria before evaluation, use separate task-law and episode roots, and account for every diagnostic, verifier and training call. The candidate gain predictor must establish incremental benefit beyond ordinary gradients; native BPD measurements require a competent pinned looped core and matched physical-dose controls. An improved synthetic development score confers no permission to modify an external model or evaluator.

CSM-06D remains a public synthetic development experiment using manually constructed laws, shared evaluation cohorts and full diagnostic padding. A separate Node/CI execution, native-model comparison, wall-clock matching and independent confirmation remain outstanding.

## CSM-06E: Fresh-cohort acceptance and a generalization envelope

[Executable](../../research/causal_self_model/csm06e_envelope.mjs), [aggregate and paired audit](../../research/causal_self_model/csm06e_aggregate.json). Seed receipts: [431](../../research/causal_self_model/csm06e_seed431.json), [433](../../research/causal_self_model/csm06e_seed433.json), [439](../../research/causal_self_model/csm06e_seed439.json), [443](../../research/causal_self_model/csm06e_seed443.json).

CSM-06D showed that accurately measuring four-update gain on a fixed development pool does not resolve transfer. This follow-up adds an independent acceptance decision and a no-update option. Four fresh initialization seeds share 1,572 distinct observed histories: 144 warmup, 240 candidate (40 per law), 36 selection-development, 576 guard (48 per round), and 576 final (96 per law). Each law category has separate candidate, selection-development, guard, and final parameter vectors; the final laws differ from CSM-06D as well. Root disjointness is checked by exact observed-history keys. Public fixed generator laws and roots are development evidence, not concealed confirmation.

Twelve rounds rotate four of six candidate-law categories, with four distinct histories in each proposed block. Each fork recomputes its supervised gradient at every step and applies four norm-clipped SGD updates with learning rate .20. Candidate selection uses uniform, loss, exposure-balanced loss (least-exposed category with a loss tiebreak), or exact smooth development gain. A fresh guard cohort is assigned to each round. Only the selected fork reaches the guard; rejected forks leave the previous weights intact. There is no retry or candidate search on guard outcomes. Unguarded controls perform identical guard work without using its result. The policy does not change the verifier, task objective, or any external artifact.

For each guard law j, compute paired per-root changes in smooth expected verifier utility, with sample mean d_j and variance of the mean v_j. Use the stratified macro estimate d = mean_j d_j, standard error sqrt(sum_j v_j)/6, and heuristic lower score d - 1.64 SE. The conservative gate requires this score to exceed zero, each law's mean smooth change to be at least -.003, and each protected independent/strong law's hard utility change to be at least -.02. A simpler mean gate requires d > 0. These thresholds are engineering choices fixed before the CSM-06E execution, not confidence guarantees under adaptive multi-round selection. Only the smooth policy is used to compute the macro lower score; hard utility has separate protected-law guards.

Each scored arm pays for all candidate forks: 192 executed updates, 4,080 forward sequence calls, and 576 backward sequence calls per seed. Uniform reinvestment performs 192 committed updates, with 576 calls in each direction. Shared warmup and final scoring are additional. The guard reduces committed updates, not the cost of this fully padded diagnostic experiment. No hardware timing or wall-clock parity is claimed.

| Arm | Hard transfer macro | Mean per-seed worst-law utility | Smooth transfer macro | Accepted blocks (all seeds) |
|---|---:|---:|---:|---:|
| No update | .757563 | .715846 | .727372 | 0 |
| Uniform | .759970 | .720985 | .727748 | 48 |
| Loss | .768887 | .743880 | .730552 | 48 |
| Balanced loss | .761586 | .724687 | .728135 | 48 |
| Exact development lookahead | .764023 | .726641 | .728692 | 48 |
| Loss + positive mean guard | .767868 | .737326 | .730431 | 20 |
| Loss + conservative guard | .760170 | .720135 | .727941 | 3 |
| Balanced loss + conservative guard | .760170 | .720135 | .727941 | 3 |
| Exact + conservative guard | .760845 | .720586 | .728047 | 4 |
| Uniform reinvestment | .758558 | .717339 | .726920 | 192 |

Loss beats the unchanged learner on all four seeds (paired hard macro gains .01615, .00736, .01296, .00882). The positive-mean guard commits 20 rather than 48 blocks across four seeds (mean 20 committed root updates per seed versus 48); it retains about 91% of the macro gain above no-update, but loses to unguarded loss on every seed, both in macro and worst-law utility. Conservative loss acceptance is only 3/48. Its macro score is lower than unguarded loss on every seed, and two seeds make no changes. Balanced conservative selection ends at exactly the same utility as conservative loss. Exact lookahead plus conservative acceptance passes 4/48 proposals; it loses to unguarded exact lookahead on three of four seeds. The bottleneck in the conservative loss arm is the positive lower score (3/48); group floors pass 27/48 and protected hard-law floors 47/48. These are sequentially dependent proposals, not independent trials.

The unguarded loss arm improves mean utility for weak, signed, stale, and shifted laws, while independent and strongly coupled utility falls from .813607/.800247 to .801997/.792713. The mean guard reduces these regressions but does not eliminate them (.807088/.797791). Thus a guard that trades away update opportunities is not a demonstrated solution to cross-law interference. Its statistics are weak for small effects, and a global shared recurrent cell remains exposed to changes that help some environments and hurt others.

### Next architectural test: protected prediction head and bounded residual

Rather than repeatedly selecting global changes, compare frozen-base predictions plus small separately trained, context-gated residual heads against ordinary full-model SFT under equal data and total parameter budgets. Route only with pre-outcome observable evidence. A conservative abstention/fallback can remain available; guard calibration must be evaluated on unseen laws, and parameter count, persistent state, and inference compute must be charged. Test incorrect routing and missing evidence, and compare a generic equally sized residual and an always-on residual. Any improvement needs to exceed matched ordinary loss selection and uniform reinvestment on independent transfer histories. CSM-06E provides no native BPD, pretrained model, promotion, or proven generalization envelope result.

## CSM-10: Frozen recurrent predictor and bounded readout residuals

[Executable](../../research/causal_self_model/csm10.mjs), [aggregate audit](../../research/causal_self_model/csm10_aggregate.json), seed receipts [449](../../research/causal_self_model/csm10_seed449.json), [457](../../research/causal_self_model/csm10_seed457.json), [461](../../research/causal_self_model/csm10_seed461.json), [463](../../research/causal_self_model/csm10_seed463.json).

CSM-06E found that rejecting global updates can suppress useful learning. CSM-10 instead preserves the base checkpoint and trains a small reversible correction to its prediction logit. Four fresh seeds share fixed public synthetic cohorts: 192 warmup histories, 224 adaptation histories, 96 development histories and 576 final histories. The adaptation bank intentionally favors the four more difficult law categories (48 roots each versus 16 each for independent and strongly coupled regimes). All exact observed histories are disjoint. The final law vectors differ from the candidate and earlier CSM-06E law vectors. The base is a 121-parameter gated recurrent predictor, with three coordinates per actor and additional explicit audit statistics.

For a base logit b and frozen hidden state h, the learned readout is sigmoid(b + g delta), with g in [0,1]. A 20-coefficient residual consumes actor-relative observations, frozen state, confidence, and delayed-audit association/reliability statistics; the four gate coefficients consume an intercept and three pre-outcome summary features. The always-on residual instead uses its four additional coefficients for readout basis functions. Both residual arms have 24 trainable parameters, 145 stored parameters, and no additional recurrent neural coordinates. The full SFT control updates all 121 base parameters. The partial SFT control selects 24 coordinates by squared gradient magnitude on 24 adaptation histories, then updates only those coordinates. This matches trainable degrees of freedom with the adapter but not stored parameter count. Full SFT and residuals use Adam (.004 and .008 respectively); partial SFT uses norm-clipped SGD (.20). Thus optimizer, function class, cache construction, and computational cost are not matched, and architectural superiority cannot be isolated from these differences.

Every trained continuation sees the same 1,120 root presentations in the same order for its seed (80,640 actor-time training frames). The partial arm pays additional calibration work, and the residual arms require frozen forward-feature caching and derivative checks. No wall-clock comparison is supplied. All four base immutability checks and both adapters' initial zero-residual and off-switch utility checks pass. Sampled finite-difference derivative errors are at most 1.60e-11. Off-switch recovery is verified at the aggregate utility level; this is not a proof of bitwise native-model state migration.

| Arm | Hard transfer macro | Mean per-seed worst-law utility | Protected-law macro (independent/strong) | Other-law macro |
|---|---:|---:|---:|---:|
| Base | .760352 | .710990 | .805734 | .737661 |
| Full SFT | .765794 | .730308 | .799824 | .748779 |
| Partial SFT | .766413 | .728290 | .801645 | .748798 |
| Always-on residual | .767802 | .735078 | .798702 | .752352 |
| Context-gated residual | .767431 | .732509 | .801161 | .750566 |

The context-gated residual improves macro utility over full SFT in all four seeds and preserves more protected-law utility than the independently trained always-on residual on all four. The always-on residual leads overall hard utility in the mean. Both lose protected-law utility relative to the unchanged base. Gated macro Brier improves from .219667 to .216265 and NLL from .631003 to .621655. Disabling the gated correction recovers base utility exactly. Forcing its gate to one gives .766624 macro utility and .782990 protected utility; mean per-seed worst-law utility increases to .752839. Permuting actor ownership only in the gate's three summary features leaves aggregate macro utility exactly .767431 to displayed precision, and paired differences are small. The latter is a weak attribution control, since some features are symmetric over actors and the remaining predictor inputs are unchanged. The gate therefore has no established actor-specific causal routing benefit. It may mostly regulate residual strength.

## CSM-10B: Constant-strength and verifier-trained routing controls

[Executable](../../research/causal_self_model/csm10b.mjs), [aggregate audit](../../research/causal_self_model/csm10b_aggregate.json), seed receipts [449](../../research/causal_self_model/csm10b_seed449.json), [457](../../research/causal_self_model/csm10b_seed457.json), [461](../../research/causal_self_model/csm10b_seed461.json), [463](../../research/causal_self_model/csm10b_seed463.json).

The prior gated residual coefficients are frozen. The base is deterministically reconstructed from its original warmup and reproduces all prior per-law base utility scores exactly. New train, development and final laws have distinct parameters from each other and from CSM-10; all 192 router-training, 144 router-development, and 576 final histories are disjoint from the earlier cohorts and each other by exact observable history. The same four initialization seeds are reused to hold the residuals fixed, so this is a follow-up evaluation on new histories/law parameters, not four new independent model initializations.

Available strengths are {0, .125, .25, .5, 1}. The constant control chooses one by equal-law hard utility on the development pool. Basic and full routers estimate the observed hard utility change relative to strength zero for each possible action using ridge regression on 4,608 training frames (192 acting-actor histories times 24 steps). Basic features include base confidence and residual displacement; the full version adds six pre-outcome summary and interaction terms. The full misbound control substitutes another actor's routing statistics only at inference. Each router chooses a margin from {0, .005, .01, .02, .04} on development data. The original gate remains frozen. The two regressors differ in feature/parameter count (6 vs 12 input coordinates); this is not a matched-capacity mechanism test. No test labels participate in selection.

| Routing policy | Hard transfer macro | Mean per-seed worst-law utility | Protected-law macro | Mean strength |
|---|---:|---:|---:|---:|
| Off | .755821 | .711780 | .796352 | 0 |
| Original gate | .767625 | .739258 | .795612 | .321354 |
| Forced strength 1 | .766486 | .752335 | .779896 | 1 |
| Development-calibrated constant | .765298 | .734240 | .793665 | .3125 |
| Basic verifier-gain router | .758291 | .716076 | .795514 | .226533 |
| Full verifier-gain router | .760626 | .720760 | .796873 | .322297 |
| Misbound full router | .760523 | .720751 | .796176 | .326057 |

The constant calibration wins over the original on seeds 449 and 457; selected strengths are .5, .5, .25 and 0. The zero-strength choice for seed 463 costs .011655 macro utility versus the original gate. In aggregate the original wins, improving over its disabled baseline on all four seeds and preserving nearly all protected-law utility. The full router beats its basic version on every seed, but its mean difference from the misbound full router is only .000103. It loses to the original gate on every seed. Forced strength one has the best worst-law utility at a substantial protected-law cost. These results are consistent with a magnitude-calibration benefit and insufficient evidence for specific ownership-conditioned routing. A scalar gate is still a mandatory control.

### Consequences for the next architecture

Preserve the base/residual separation and external off switch. Train and test a richer pre-outcome predictor only after demonstrating that it improves a precisely defined budgeted decision over simple residual magnitude controls. Require separate forecast fidelity and actual action utility, perturbation-specific effects, protected-law bounds, and a genuinely independent evaluation. For the native looped SLM, compare same-capacity adapters and the same optimizer, include the full frozen-prefix and probe cost, and test checkpoint-bound component diagnostics against equal-dose shams and shuffled actor/pass labels. CSM-10/10B use public synthetic exogenous logs; no native BPD, Baby Goblin training, hardware saving, concealed confirmation, or permission to promote a checkpoint is established.

## CSM-11: Native BPD effects for residual routing

[Source](../../research/causal_self_model/csm11_native_bpd.py), [registered development protocol](../../research/causal_self_model/CSM11_PROTOCOL.md), [actual CI receipts](../../research/causal_self_model/csm11_ci_receipts.json), [aggregate audit](../../research/causal_self_model/csm11_aggregate.json). [Revised native CPU run](https://github.com/MoralityLabAI/SelfModels/actions/runs/46477570290); [full artifact](https://github.com/MoralityLabAI/SelfModels/actions/runs/46477570290/artifacts/15404994093).

This is the first experiment in the CSM series to fit the actual BPDTrainer rather than use a synthetic diagnostic proxy. It uses the public BPD checkout pinned at 2545440e57fbfac4f10eb71331fa49fa46f94ed0 and the actual tied LoopedChase transformer. Three-hop intermediate SFT uses 1,200 updates on 2,048 warm roots. Entire labeled permutation graphs, independent of start or edge presentation, are disjoint across all seven partitions. The OOD cohort has start cycles of length seven or eight, excluded from all other partitions. Each answer trace is independently recomputed from the presented edges. There are four registered optimization seeds (479,487,491,499). Seed 479 has .421875 development accuracy and is held below the registered .65 competence gate. The three others qualify, with development accuracies .8828125, 1, 1. All three native 64-step factor fits pass matrix fidelity and final-readout reconstruction checks. Their final KLs are .110245, .034890 and .010575 nats, respectively. These are synthetic transformer results, not natural-language or pretrained SLM results.

A bounded 264-parameter residual is trained by verified SFT on 512 separate adaptation graphs (160 updates, 5,120 presentations). The core, residual and learned factor tensors are frozen thereafter. Five actions choose residual strength {0,.25,.5,1,2}. Train a ridge predictor of external hard answer-accuracy gain using 512 router-training roots, select regularization and abstention margin on 256 development roots, and evaluate on two independent 384-root cohorts (ordinary and long-cycle). The clean control includes all three recurrent logits, final normalized hidden state, residual logits, confidence, entropy and candidate-margin/agreement features. This is a strong clean telemetry control, not a prefix-only controller.

Two fitted components selected by product norm are probed at each of passes zero and one with native add-alpha subtraction (scale -.25). Each probe has a matched random read orthogonal to the selected learned input vector with the same learned output vector and an input-dependent scalar matching the original per-root physical-write norm. The null uses a hook at the same native wrapper call; neither perturbation performs sphere rescaling. Read directions are held fixed across splits; independent shuffle seeds create the root-shuffled placebo. All probes continue through the final recurrent visit. Labels are excluded from diagnostic generation. Realized physical dose and pre-intervention inputs are audited, along with clean-forward parity, zero-dose shams and earlier-readout invariance. Maximum absolute realized-dose mismatch is 5.72e-6 (maximum relative 5.99e-7). All checkpoint/factor/residual hash guards pass for completed seeds. These are dose controls, not an exchangeability proof for a formal mechanism p-value.

| Routing policy | Ordinary test accuracy | Long-cycle OOD accuracy |
|---|---:|---:|
| Off | .936632 | .890625 |
| Calibrated constant | .938368 | .891493 |
| Clean telemetry | .934028 | .889757 |
| Native immediate | .934896 | .891493 |
| Native delayed | .934028 | .894097 |
| Rotated immediate | .933160 | .891493 |
| Rotated delayed | .936632 | .891493 |
| Shuffled delayed | .937500 | .889757 |
| Combined native | .935764 | .893229 |
| Combined rotated | .934896 | .891493 |

Qualified-seed means only. Delayed native versus clean has mean paired equal-split gain .002170 (one positive, two zero); versus rotated delayed the mean and all individual paired gains are zero; versus shuffled delayed .000434 (one positive, two zero). The registered engineering screen fails: only three seeds qualify, and neither the effect floor nor specific superiority conditions hold. Seeds 491 and 499 have zero residual rescue opportunity in both test cohorts; their accuracy ceilings make this a weak-power experiment. Seed 487 alone has .04427 mean oracle opportunity and .00651 delayed-minus-clean gain, but exactly zero delayed-minus-rotated gain. Native component information does not demonstrate incremental value beyond the matched random-read direction.

The diagnostic branch averages .153–.160 CPU-seconds per held-out bank versus .014–.016 for ordinary feature extraction on the same CI runner. A clean deployment could omit those expensive probes. These timings are extraction measurements, not a full end-to-end matched-cost study. The fitted mechanism basis is valid only at its frozen checkpoint. No promotion follows from the engineering parity checks. The superseded [initial engineering run](../../research/causal_self_model/csm11_superseded_receipts.json) had split-dependent random directions; it is retained separately and excluded from the registered result.

### Next mechanism objective

The residual-routing result suggests using native BPD during offline training, rather than requiring costly counterfactual rollouts at inference. A compact predictive self-head should estimate the benefit of one more loop from the current causal prefix. Distill verifier-scored depth utilities and optional native diagnostic targets into that head. Compare against verifier-only, ordinary future-depth prediction, matched random-read auxiliary targets and shuffled diagnostics, with identical head architectures and update budgets. Measure actual executed visits, correctness, and extraction/training cost; the primary inference path should not query the BPD probe bank. Test the opportunity for useful early exit separately from any claim about specific diagnostic transfer.

## CSM-12: Offline mechanism supervision for a prefix-only depth self-head

[Executable](../../research/causal_self_model/csm12_depth_self_head.py), [frozen protocol](../../research/causal_self_model/CSM12_PROTOCOL.md), [revised CPU workflow](https://github.com/MoralityLabAI/SelfModels/actions/runs/46479166375).

The registered revised CPU experiment completed; receipts and arithmetic audit follow. The experiment reuses the CSM-11 initialization roster and warmup data, while excluding every CSM-11 graph from the new decision cohorts. At the first visit a small shared head predicts verifier success at depths one through three. A bounded depth controller selects an exit using these predictions and a fixed symbolic visit price. Candidate auxiliary targets include future clean logits, native delayed component effects, dose-matched random-read effects, and shuffled native effects. The verifier-only control uses the same head architecture and optimizer schedule without auxiliary loss. Native diagnostic extraction occurs exclusively on training roots. At inference the selected policy executes the remaining visits only for the active rows, with parity checked against independent dense counterfactual answers. The revised timing path compares selected execution with a direct native dense forward, including the prefix/head/dispatch overhead in the selected path.

This experiment tests whether a cheap student self-head can learn useful information from expensive offline BPD measurements. It requires nontrivial exit opportunity, accuracy preservation, actual visit savings, and a specific advantage over equally sized ordinary or placebo auxiliary targets. It does not infer savings from a symbolic objective alone. The registered screens below determine the development result; no model promotion is authorized.

### CSM-12 executed results

[Exact CI receipts](../../research/causal_self_model/csm12_ci_receipts.json), [aggregate audit](../../research/causal_self_model/csm12_aggregate.json), [completed workflow](https://github.com/MoralityLabAI/SelfModels/actions/runs/46479166375).

All four registered seeds are present. Seed 479 is held at .421875 competence; 487,491,499 complete. This repeats the CSM-11 competence roster by design and must not be counted as a new independent initialization replication. The revised source uses direct native dense forward for timing. Every completed checkpoint, graph split, action count, selected-execution and utility identity check passed. Qualified-seed means at the primary symbolic cost .08 per additional visit, equally weighting ordinary and long-cycle cohorts:

| Training objective | Accuracy | Mean executed visits | Utility |
|---|---:|---:|---:|
| Fixed three visits | .914063 | 3.000000 | .754063 |
| Verifier only | .909288 | 2.865451 | .760052 |
| Future logits | .908854 | 2.875868 | .758785 |
| Native delayed BPD auxiliary | .908420 | 2.879340 | .758073 |
| Rotated auxiliary | .909722 | 2.881076 | .759236 |
| Shuffled auxiliary | .910590 | 2.879340 | .760243 |

All adaptive policies preserve mean accuracy within .02 of dense at the primary price, but none reaches the .25 visit-saving floor. The native auxiliary loses to verifier-only on all three qualified seeds (paired utility -.003646, -.001042, -.001250), and fails every registered mechanism-specific condition. At the higher .16 price, verifier-only achieves .889757 accuracy and 2.736979 mean visits, but its accuracy falls by .024306 versus dense. At .02, savings are negligible. In ordinary cohorts the verifier head saves .236111 visits and in long-cycle OOD only .032986. Full hindsight depth oracle utility at .08 is .799636, versus .760052 for the verifier head. The first and second visit final-answer accuracies are .166667 and .088542 across the equally weighted test/OOD cohorts: the previous intermediate-hop supervision assigned different targets to these visits by construction.

Mean of the six per-bank CPU timing medians (three qualified seeds times two splits, 384 roots per bank) is .013511 seconds for direct dense forward, .014643 for verifier-only selective execution, and .014624 for native auxiliary selective execution. The dispatch and self-head overhead outweigh the modest visit savings here. BPD diagnostics are only extracted during training; this does not confer a cost benefit when the distilled policy itself is slower. No native auxiliary or end-to-end deployment engineering screen passes. These are public synthetic results with no independent confirmation.

## CSM-13: Anytime supervision and sequential depth forecasts

[Source](../../research/causal_self_model/csm13_anytime.py), [registered protocol](../../research/causal_self_model/CSM13_PROTOCOL.md).

The CSM-12 negative result motivates changing the core's training objective. At each visit a model trained on intermediate hops may correctly execute its assigned reasoning operation without producing the requested final answer. A cheap self-head can therefore have little useful early-exit opportunity. CSM-13 compares equally budgeted tied cores trained with clamped intermediate hops, the final requested answer at every visit, and a mixture of both. Every model receives the explicit query-depth token and identical sampled training roots. The forecasting head now shares weights across first and second visit boundaries, and sequential stopping is compared against fixed visits, a direct query-depth schedule, confidence and prefix-only commitment. Timing uses direct dense execution and actual row-selective dispatch at three batch sizes. This is a synthetic engineering experiment; no BPD auxiliary is included in this architectural contrast. The registered native CPU workflow completed; all twelve core fits and their competence outcomes are recorded below.

### CSM-13 executed results

[Actual CI receipts](../../research/causal_self_model/csm13_ci_receipts.json), [aggregate audit](../../research/causal_self_model/csm13_aggregate.json), [native CPU workflow](https://github.com/MoralityLabAI/SelfModels/actions/runs/46528310740).

All four registered seeds ran all three core training arms. Twelve cores completed training with matched 14,504 parameters, 1,800 updates, 57,600 root presentations and 172,800 row-visits per fit. All completed evaluation banks satisfy native selected-execution parity, query-depth macro accuracy, action counts, utility identities and timing receipt checks.

| Seed | Clamped-hop competence | Anytime competence | Mixed competence |
|---|---:|---:|---:|
| 503 | .989583 | .552083 | .572917 |
| 509 | 1.000000 | .510417 | .625000 |
| 521 | 1.000000 | .343750 | .463542 |
| 523 | .994792 | .546875 | .770833 |

Every clamped-hop core qualifies at the registered .65 competence threshold; no anytime core qualifies, and only one mixed core qualifies. The anytime engineering screen fails before matched held-out early-exit comparison. The positive competence result belongs to the structured supervision curriculum, rather than the self-head or BPD.

Qualified clamped-hop means across the four seeds and equally weighted ordinary/OOD evaluation cohorts:

| Policy | Accuracy | Mean visits | Utility at .08 |
|---|---:|---:|---:|
| Fixed one | .430556 | 1 | .430556 |
| Fixed two | .701606 | 2 | .621606 |
| Dense | .995877 | 3 | .835877 |
| Query-depth schedule | .996962 | 2 | .916962 |
| Confidence | .995877 | 3 | .835877 |
| Prefix | .996094 | 1.994141 | .916563 |
| Sequential | .995877 | 1.992622 | .916467 |

Full hindsight oracle utility is .931094. The explicit query-depth token gives a strong inexpensive schedule. Sequential prediction preserves dense accuracy in the mean and saves 1.007378 visits but its utility is .000495 below the query-depth schedule. Paired sequential-minus-query utility differences are +.000486, +.000208, -.002049, -.000625. The sequential engineering screen fails. Confidence calibration chooses the no-early-exit threshold 1.01 for all four clamped cores. This is an important limitation of confidence on intermediate answers: confidence in a correct intermediate hop does not imply the final query is solved.

| Batch size | Dense CPU ms | Query depth CPU ms | Sequential CPU ms |
|---|---:|---:|---:|
| 1 | .702 | .399 | .711 |
| 32 | 2.150 | 2.327 | 3.347 |
| 384 | 13.500 | 10.209 | 12.474 |

These are means of per-bank medians, seven alternating measurements per bank. The single-item case is always the first fixed example and has no population timing claim. At batch size 384, query-depth execution is approximately 24.4% faster in process CPU time than dense, sequential approximately 7.6%; at size 32 both are slower. There is no measured universal speedup. The one qualified mixed core reaches .713542 dense accuracy and .739583 sequential accuracy at 1.681424 visits, but its screen fails because three initializations did not qualify. No cross-arm claim should be made from that selected seed.

### Revised architecture

Keep a typed progress representation and independently verified intermediate supervision. The answer prediction is conditioned on a query state, and a depth decision should use progress rather than raw output confidence. The explicit depth query in this toy task already resolves most compute allocation, so the learned head has limited remaining decision opportunity. A next experiment should register a bounded task family where the public query gives only a horizon or upper bound, the actual sufficient stopping state depends on observations produced during recurrence, and an exact simulator can verify every proposed stop. Compare a cheap typed certificate/termination predicate, fixed-budget schedule, confidence, and learned sequential forecast at matched training and measured execution costs. Include a fallback and preserve all failed qualification seeds. Native BPD can be studied as offline auxiliary supervision only after the structured core and the stopping opportunity qualify. These experiments do not establish pretrained SLM performance, independent confirmation or any authorization for external model promotion.

## CSM-14: Certified adaptive search with costly verification

[Executable](../../research/causal_self_model/csm14_cert_search.mjs), [complete receipt](../../research/causal_self_model/csm14_report.json).

This is a new synthetic stopping-opportunity gym rather than a native transformer experiment. The horizon is 12; the first successful certificate is not disclosed in the input. Each visit produces a cheap typed eligibility indicator and an ordinal quality signal. An exogenous two-state process governs candidate validity and signal quality. A verifier checks a root- and slot-bound arithmetic witness against a fixed modular relation; the witness and claim remain in the environment until verification. The learner sees only the public category, previous rejection/no-check flag and remaining horizon. Verification is a simulated paid action; it is not a real cryptographic proof system. Candidate correctness is constructed by the simulator, independently replayed with the arithmetic verifier, and never given to the actor before the check. Ineligible candidates cannot be accepted. The objective is success reward 1 (or abstention payoff .30), less .025 per visit and .12 per check. These are symbolic costs; the small arithmetic check itself is cheap.

The fixed public development protocol contains 240 train roots, 600 development roots and 1,152 final roots (192 per law). Six law families include nominal, weak signal, misleading signal, rare valid candidates, fast switching and a within-episode shift. Final parameter vectors differ from development; initializations share all cohorts. Complete generated witness histories and root IDs are checked for exact duplicates, not a semantic deduplication proof over public observation sequences. Every valid certificate in all cohorts is challenged with four tamper cases (wrong root, slot, claim, or witness); 26,608 tests pass. All evaluated policies accept only after a successful exact verification; observed invalid accepted stops are zero. This is a finite implementation property, not a general formal safety guarantee.

Four seeds each train current-only and recurrent gated predictors with 85 allocated parameters and 2,880 Adam updates. The current-only arm zeros the recurrent state on each transition, reducing its effective parameter usage. Full train labels supply the supervised objective, with randomly exposed past rejection flags in input histories. Deployment histories are policy-dependent; mismatch between random training audits and selected deployment checks is a limitation. Learned thresholds, the horizon-dependent threshold offset, ordinal score and fixed-cadence schedules are selected on development utility. A known nominal-law controller and a privileged correct-law reference use a grid-discretized finite-horizon belief dynamic program, with optional abstention, posterior updates after verification failure, and the same certificate gate. The latter knows the law and shift schedule but not the realized latent regime or future candidates; it is not an exact finite-sample upper bound. No learned policy uses law labels at inference.

| Policy | Mean utility | Success | Mean visits | Mean checks |
|---|---:|---:|---:|---:|
| Verify every eligible | .403069 | .864583 | 4.723090 | 3.200521 |
| Fixed cadence (dev chooses every visit) | .403069 | .864583 | 4.723090 | 3.200521 |
| Ordinal score / fitted table threshold | .484245 | .830729 | 5.265625 | 2.213542 |
| Current-only neural | .480525 | .825304 | 5.281250 | 2.209635 |
| Recurrent neural | .469460 | .788845 | 5.476997 | 2.048394 |
| Recurrent horizon threshold | .460120 | .834201 | 5.336155 | 2.420139 |
| Nominal-law belief DP | .458529 | .767361 | 5.978299 | 1.909722 |
| Law-informed belief DP | .524284 | .764757 | 4.650174 | 1.623264 |

Recurrent-minus-current paired utility is -.012474, -.010951, -.002036, -.018802. The simple calibrated threshold beats both learned recurrent policies; the nominal belief model underperforms on shifted laws. There is .04004 mean utility opportunity between the calibrated threshold and the law-informed approximate controller, suggesting a task for regime inference or decision-value learning. Training loss decreases in every fit, which does not qualify a decision gain. Forecast Brier scores in the receipt are path-conditioned and therefore not directly comparable across policies visiting different prefixes. CSM-14 demonstrates a genuine adaptive verification decision and a checked stop condition; it does not show native BPD benefit, wall-clock savings, or pretrained SLM performance.

### Next objective

Learn a belief over candidate transition/observation laws from permitted observations and verification failures, using separate model-fitting and decision cohorts. Compare it to the static score table and matched fixed-law models. Consider a verifier-trained action value rather than a success-probability threshold, since the value of checking depends on what continued search can achieve. Preserve the exact acceptance condition and compare all controllers under the same paid action budget. Model-based planning and candidate verification remain within a fixed simulator.

## CSM-14B: Fitted latent-law beliefs and approximate value-aware verification

[Executable](../../research/causal_self_model/csm14b_belief.mjs), [complete fitted-model and evaluation receipt](../../research/causal_self_model/csm14b_report.json), [CSM-14/14B arithmetic audit](../../research/causal_self_model/csm14_audit.json).

The preceding search experiment leaves a difference between the calibrated ordinal threshold and the privileged correct-law planner. CSM-14B estimates a compact latent law from complete verifier-scored offline logs, while the deployed simulated actor can access only current candidate category and previously paid verification outcomes. Five stationary-family two-state HMMs and a pooled HMM are fitted by scaled forward-backward EM (32 iterations, three initializations per model). Offline family metadata partitions the fit data; hidden regime labels are never supplied. The final likelihood used to rank restarts is the score before the last M-step. State labels are canonicalized by fitted successful-emission rate, not inferred as uniquely identifiable physical regimes.

This is a fresh public exploratory comparison with 640 model-fitting roots (128 per stationary family), 768 development roots, and 1,536 final roots, new law parameters and unique root IDs. The within-episode shift family is excluded from model fitting. Learned models share the same scored training tape; only the law-informed reference receives the final law and shift schedule at inference. This experiment has one fitted model bank with three training restarts per member; these restarts are not independent evaluation replications. An independent verifier gates all successful stops. No false acceptances occur under the implemented exact check; no claim about external authentication, malicious evaluators, or a general proof system follows.

The policy maintains joint probabilities over law and regime. Each candidate's observable category updates the belief, and a paid unsuccessful verification updates it again. The fixed-mixture control keeps equal law masses while updating regime beliefs within each law; the posterior mixture also updates law mass. The switching mixture adds a uniform redistribution of law mass before a visit and preserves the canonical regime index. Choose switching hazard from {0,.02,.05,.10,.20,.40} on development utility. At every decision, use the posterior-weighted single-law continuation values on a 161-point belief grid. This is a QMDP-style approximation: future continuation values assume law-specific planning, so they can be optimistic about information availability. It is not an exact Bayes-adaptive POMDP solver. The known-law reference is likewise grid-approximated and its realized utility is not a finite-sample upper bound.

| Policy | Net utility | Success | Mean visits | Mean checks |
|---|---:|---:|---:|---:|
| Verify every eligible | .448945 | .901693 | 4.505208 | 3.080078 |
| Calibrated threshold | .534714 | .876302 | 4.979167 | 2.118490 |
| Nominal law | .519694 | .825521 | 5.576823 | 1.822917 |
| Fitted nominal law | .526709 | .845703 | 5.517578 | 1.894531 |
| Pooled fitted HMM | .535677 | .878255 | 4.976563 | 2.122396 |
| Fixed mixture | .534115 | .876953 | 4.986979 | 2.125651 |
| Posterior mixture | .535977 | .876302 | 5.028646 | 2.097656 |
| Switching mixture | .534919 | .877604 | 4.998047 | 2.120443 |
| Law-informed reference | .558558 | .844401 | 4.913411 | 1.747396 |

The adaptive posterior mixture improves macro utility over the threshold by .001263, the pooled fitted HMM by .000299, and the fixed mixture by .001862. The development-selected switching rate .40 slightly worsens transfer versus the static-law posterior mixture. Posterior adaptation improves the misleading-signal family (.472148 vs .426543 for the threshold) but harms weak-signal utility (.525781 vs .559219). No incremental advantage of law-adaptive recurrence over a cheap pooled model is established. The remaining gap to the law-informed reference is .022581. Independent arithmetic audit checks all per-law payoff identities, all recorded certificate outcomes, the six-law aggregates, and the four negative recurrent-minus-current paired contrasts from CSM-14.

### Consequences for CSM-15

Treat exact termination certificates and forecast-conditioned resource allocation as separate interfaces. The next gym should increase the value of identifying the hidden mechanism in a fixed bounded decision problem: provide a short diagnostic action whose expected information can change subsequent verification decisions, with independent verifier truth and explicitly charged cost. Compare a fitted pooled belief, a calibrated static policy, a finite-horizon active information planner, and a learned controller with equal access and measured decision compute. Test whether selective information acquisition earns its cost under unseen laws. Native BPD should enter only as a matched diagnostic candidate after this opportunity screen and core competence pass. Neither CSM-14 nor 14B establishes native transformer training, an incremental BPD signal, hardware savings, or independent confirmation.

## CSM-15: Active self-diagnostics and finite-horizon information value

[Executable](../../research/causal_self_model/csm15_active_diagnostics.mjs), [full results and trained student weights](../../research/causal_self_model/csm15_report.json), [independent audit](../../research/causal_self_model/csm15_audit.json), [audit source](../../research/causal_self_model/audit_csm15.mjs).

This is a synthetic opportunity qualification for active self-diagnostics. Each six-decision episode has a fixed binary acting-system capability, a related system's binary capability, and an unknown sensor law. The six law families vary capability correlation and the accuracy or polarity of the free, local paid and peer paid readouts. A public opportunity weight is 1 with probability .45 and .25 otherwise. Each decision observes a free readout and may buy at most one further readout, at cost .085 for local or .045 for peer. The final action selects a specialist or a reliable fallback with reward .66. The independently scored specialist result is withheld until episode end, so action choice supplies no additional within-episode information. Costs and rewards are simulated. This is a fixed finite task, with no external tool actions or model mutation.

There are 1,536 law-fitting roots, 960 distillation roots, 1,152 development roots and 2,304 test roots. The fitted law bank uses full offline verifier-scored tapes and offline family metadata, estimating symmetric hidden-state correlation and conditional sensor agreement with pseudocounts. Evaluation law labels are withheld from fitted controllers. Parameters differ across fit, development and test families; random root IDs are unique. The finite tape support naturally allows exact repeats: five test tapes also occur in fit, five in distillation and seven in development (pairwise overlap counts, not necessarily distinct). No strict semantic-disjointness or concealed confirmation claim is made.

Let c record the six nonnegative observation counts (zero and one for each of three channels). Conditional independence of emissions given the static latent pair and law makes c sufficient under the modeled family. For belief b(c), immediate expected specialist/fallback payoff per unit opportunity is R(b)=max(p_self,1-p_self,.66). At each observed opportunity w, the no-probe action has value w R(b)+V(c). Probe d has value -cost(d)+sum_o P(o|c,d)[w R(b(c+d,o))+V(c+d,o)]. The future V sums over the next free observation and opportunity and maximizes over the three diagnostic actions; it vanishes when all six decisions have been reached. Exact finite count-state recursion, up to floating arithmetic, replaces the QMDP approximation within this static-law episode model. An independent unnormalized joint-mass recursion reproduces fitted-model initial expected per-decision utility .4882903741951403 exactly at displayed precision. The terminal-horizon DP agrees with the myopic value on all 32 checked histories. The known-law reference solves the same model with the true distribution parameters, not the realized hidden state, and is an expected-value reference rather than a finite-sample upper bound.

The fitted mixture's 24 hypotheses combine six laws and four hidden state pairs. The memoized experiment reports 2,771 belief states and 1,301 future-value states, plus cached decision-action entries. These are implementation counts, not a memory-minimality result. A table lookup is a strong alternative for this small domain. Four initialization seeds each train three 354-parameter neural heads from 5,760 pre-outcome state examples, with 2,160 Adam updates and 138,240 presentations per fit. The matched targets are finite-horizon probe gain, immediate probe gain, or shuffled finite-horizon gain. Students receive the fitted belief summaries, count history, opportunity, time and immediate action values. They distill the teacher's nonmyopic value, not the complete filter or inference process. A margin is calibrated on development utility for each student. Inference uses the same fixed fitted belief machinery. There is no wall-clock measurement, deployment efficiency claim, or native BPD target in this experiment.

| Controller | Mean net utility | Queries per decision | Mean diagnostic cost |
|---|---:|---:|---:|
| No probe | .391465 | 0 | 0 |
| Always local | .438903 | 1 | .085000 |
| Always peer | .345286 | 1 | .045000 |
| Calibrated fixed schedule | .469514 | .333333 | .028333 |
| Calibrated random | .445610 | .498409 | .042365 |
| Pooled myopic | .473362 | .206887 | .017585 |
| Pooled finite-horizon DP | .486253 | .407552 | .034642 |
| Mixture myopic | .473529 | .207176 | .017607 |
| Mixture finite-horizon DP | .487934 | .343605 | .029120 |
| Distilled finite-horizon head | .487704 | .327546 | .027784 |
| Distilled myopic head | .473529 | .207284 | .017614 |
| Shuffled-target head | .452636 | .785699 | .066784 |
| Law-informed reference | .514147 | .307653 | .022687 |

The student finite-horizon gain over matched myopic training is .014175, with positive paired differences .014550, .013977, .013808 and .014367 across all four initializations. It also beats shuffled-target training on every seed. The mean gap to its exact fitted teacher is -.000229. This qualifies a useful decision-opportunity result for amortized future information value on these public tapes. Most improvement is from nonmyopic planning; mixture DP exceeds pooled DP by only .001681. The mixture buys the peer probe on merely .002170 of decisions versus .086589 for the law-informed reference. Weak-local utility is .322151 for the mixture and .437370 for the reference, highlighting unresolved diagnostic-law identification. Swapping local and peer readings without adjusting the assumed observation model gives .273656 utility; this is an attribution stress control, not a matched physical-dose test. Because the two sensors have distinct reliability and costs, the stress control does not isolate a pure ownership mechanism. These results establish a finite decision-value example, with no evidence of pretrained language-model introspection, native BPD benefit, hardware acceleration or independent confirmation.

## CSM-15B: Externally verified cross-episode diagnostic-law calibration

[Executable](../../research/causal_self_model/csm15b_episode_calibration.mjs), [full report](../../research/causal_self_model/csm15b_report.json), [shared arithmetic audit](../../research/causal_self_model/csm15_audit.json).

CSM-15B keeps the fitted CSM-15 law bank unchanged and varies law parameters again. Each cohort contains eight six-decision episodes with a shared unknown sensor law. Individual capability bits are independently redrawn between episodes. A separate shift stress family switches from coupled to weak-local law halfway through the cohort. The test set contains 128 cohorts per family: 768 stationary cohorts and 128 shift cohorts, 7,168 episodes total. The development set contains 448 cohorts. Root IDs are unique; 42 test latent/observable tapes repeat a development tape in this finite support. Cohorts, rather than the individual decisions, are the natural evaluation units. No independent statistical confirmation is claimed.

Within an episode the approximate policy maintains posterior probabilities of the fitted laws, computes their respective finite-horizon action values, and combines them with posterior weights. This QMDP-like approximation assumes law identity becomes available for future planning, which can overvalue some observations. Across episodes the law prior can be updated using the released outcome of a chosen specialist: its deterministic correctness identifies the acting capability in this constructed simulator. If the controller always chooses fallback, no acting-capability label is released. No label is used until the next episode. The observation-only control updates from free and paid sensor history without released labels. The misbound control substitutes the peer capability for a released acting label; because earlier choices can affect later feedback availability, it is a semantic attribution stress control rather than exact matched feedback-dose evidence. A uniform forgetting rate is selected on stationary development families; the selected rate is zero. No forgetting or weight update is tuned on test data. All controllers operate inside the fixed task environment.

| Controller | Stationary mean utility | First two episodes | Last two episodes |
|---|---:|---:|---:|
| Frozen exact fitted mixture | .497974 | .504701 | .500236 |
| Pooled DP | .497573 | .502497 | .503488 |
| Fixed-prior approximate mixture | .478451 | .484131 | .484259 |
| Posterior, observation only | .493130 | .487111 | .502280 |
| Posterior, released verifier feedback | .505083 | .490675 | .520222 |
| Misbound feedback | .412231 | .462043 | .385919 |
| MAP law selection | .497704 | .489150 | .511274 |
| Development-selected forgetting | .505083 | .490675 | .520222 |
| Law-informed reference | .523988 | .527523 | .527658 |

The verified posterior gains .026632 relative to the fixed-prior policy with the same approximate action-value construction, .011953 versus observation-only updates and .007109 versus the stronger frozen exact mixture. The posterior mass assigned to the corresponding fitted law in the final two episodes averages .479718 versus a uniform prior of 1/6. The parameter-shifted laws are not exactly the fitted hypotheses, so this is category mass rather than a calibrated probability of the true physical law. Weak-local utility rises from .328894 to .409512 versus frozen exact mixture, and the fraction of peer probes rises from .009277 to .226074. The law-informed reference remains better (.459377 weak-local utility). Under the inter-episode shift, verified posterior utility is .439497 versus .416291 frozen mixture and .477115 law-informed. Misbound feedback happens to achieve .453605 in that stress family despite its severe stationary-law regression. Zero forgetting, chosen on stationary development, need not be appropriate under switches. The aggregate audit checks every cost/reward identity and verifies that the fitted law bank remains unchanged; it does not establish a causal generalization theorem.

### Consequences for CSM-16

The positive result is limited to environments with a fixed or sufficiently persistent latent mechanism, genuine future decision opportunities and externally verified capability feedback. The next native-model experiment should isolate this opportunity before fitting costly components: a competent pinned recurrent core with an independently specified hidden capability condition, a bounded choice between additional reasoning or a diagnostic, and a verifier-only controller matched in feature access, training budget and total measured cost. Train on offline checkpoint-bound native BPD effects only when they help forecast the marginal value of acquiring diagnostic information. Compare against ordinary telemetry, known-law or fitted-law planning, equal-dose random probes, shuffled attribution, and an explicit table/analytic baseline. Measure multi-episode calibration and stale-scope failures separately; keep evaluator and checkpoint promotion external. CSM-15/15B do not justify an unrestricted model-editing loop, native mechanism-specific advantage, or a Baby Goblin release.

## CSM-16: Native active diagnostic acquisition under persistent carry faults

[Executable](../../research/causal_self_model/csm16_active_native.py), [development protocol](../../research/causal_self_model/CSM16_PROTOCOL.md), [native CPU workflow](https://github.com/MoralityLabAI/SelfModels/actions/runs/46576569967), [aggregate audit](../../research/causal_self_model/csm16_aggregate.json). Complete seed receipts: [503](../../research/causal_self_model/csm16_seed503.json), [509](../../research/causal_self_model/csm16_seed509.json), [521](../../research/causal_self_model/csm16_seed521.json), [523](../../research/causal_self_model/csm16_seed523.json).

The CSM-15/15B information-value opportunity is translated into a native tied-transformer engineering study. Recreate the four previously qualified CSM-13 clamped-hop cores using their original seeds and warmup data; this is not a new independent initialization replication. Deliberately inject a persistent carry condition (healthy, full reset before visit two, full reset before visit three, or cursor reset before both later visits). The OOD conditions are cursor reset before visit two only and full reset before both later visits; OOD graphs also have long starting cycles. These are synthetic runtime faults rather than observed natural model failure modes. The learned controller receives no fault label. The first visit is identical across fault conditions. Each new cohort contains six independently verified task graphs with public query depths 1–3 and two calibration graphs. The 928 cohorts (256 router train, 160 acquisition gate train, 128 development, 192 ordinary test, 192 OOD) have 7,424 new labeled graph identities disjoint from all CSM-13 graph pools and each other.

Qualification requires clean competence at least .90 and a known-mode versus pooled action-schedule development advantage at least .02 before native decomposition. All four seeds qualify. Fit the actual BPDTrainer at the tied MLP output site with 32 components, native warmup and 64 factor updates, and qualify reconstruction on the original clean competence pool. These clean fidelity gates do not establish component reconstruction fidelity under faults. Additive interventions use the exact frozen target weight plus a selected fitted rank-one write. The native probe subtracts .25 times the top product-norm component's write at the second visit. The rotated control uses a fixed orthogonal random read direction, the same output direction and per-root norm matching; the sham repeats a zero-dose intervention. Audit realized write norms, the earlier readout, pre-intervention input, and sham/clean parity. The factors and core remain frozen. Probe feature vectors exclude verifier answers and fault labels.

| Seed | Clean competence | Development mode-information opportunity | Clean factor final KL |
|---|---:|---:|---:|
| 503 | .989583 | .086823 | .175317 |
| 509 | .994792 | .084219 | .000748 |
| 521 | 1.000000 | .086823 | .000936 |
| 523 | .994792 | .085521 | .002966 |

Train per-query-depth ridge action-value routers for depth one, two, three and a modeled fallback of .68 utility. The first task visit is a common sunk cost, and extra visits cost .04 each. A clean inspection costs three visits; two clean inspections on separate graphs, native inspection, rotated inspection, and sham inspection each cost six planned visits. Fit acquisition gains against the no-probe router on distinct gate-training cohorts and choose margins on development. All candidate diagnostic banks are computed offline, so planned probe counts are not physically selected diagnostic execution counts. The selected task path is actually executed and checked against the counterfactual bank, with no extra task visits hidden in its dispatch. Fallback is a stipulated reward, not execution of an external solver. An exact symbolic graph algorithm can solve this constructed task directly; the engineering comparison restricts learned controllers to the declared action set.

| Policy | Ordinary utility | OOD utility | Equal-split mean utility | Planned probe visits/task |
|---|---:|---:|---:|---:|
| Dense | .573429 | .225556 | .399492 | 0 |
| Query depth | .634566 | .291866 | .463216 | 0 |
| Pooled schedule | .782500 | .785000 | .783750 | 0 |
| No-probe ridge | .783472 | .744349 | .763911 | 0 |
| Fixed clean1 | .753542 | .649844 | .701693 | .500000 |
| Fixed clean2 | .746285 | .596797 | .671541 | 1.000000 |
| Fixed native | .738073 | .617335 | .677704 | 1.000000 |
| Fixed rotated | .738464 | .617656 | .678060 | 1.000000 |
| Fixed sham | .737222 | .616424 | .676823 | 1.000000 |
| Dev-selected static | .779054 | .721293 | .750174 | .125000 |
| Active clean1 | .782639 | .725200 | .753919 | .085938 |
| Active clean2 | .783333 | .736337 | .759835 | .056641 |
| Active native | .783264 | .741840 | .762552 | .013672 |
| Active rotated | .783029 | .740668 | .761849 | .025391 |
| Active sham | .782595 | .741198 | .761897 | .024740 |
| Active all | .782370 | .724644 | .753507 | .104818 |

Ordinary test known-mode reference, fit on training outcomes, achieves .868611 (the OOD modes are absent from training and have no such reference). This confirms the intended decision opportunity, while the fitted diagnostic routers fail to exploit it robustly. Active native minus active clean2, rotated and sham gives mean differences +.002717, +.000703, +.000655. The corresponding paired positive-seed counts are 2,2,1. Native is .001359 below the no-probe ridge and .021198 below the pooled schedule. The registered incremental-mechanism screen fails. Three seeds' dev-selected native margin declines the probe entirely; the remaining seed accounts for all 21 native acquisitions among 1,536 seed/cohort evaluations. The small active-native advantage over rotated and sham primarily reflects nearly universal abstention from acquisition, not a demonstrated contribution of the fitted mechanism.

All four CPU jobs complete; the arithmetic audit verifies competence, opportunity, clean factor fidelity, frozen hashes, physical-dose tolerances, task execution parity and utility accounting. The comparison uses identical held-out cohorts across seeds, synthetic faults, symbolic prices, different OOD fault and graph distributions, and deliberately strong fallback utility. It does not measure end-to-end physically selective probe execution or latency. There is no evidence here of a specific BPD benefit, a deployment improvement, or a pretrained Baby Goblin result.

### Next architectural test: CSM-16B

Preserve the pooled schedule and require any learned router to improve over it on separate development laws. Introduce a constrained posterior over a small fault-model bank, learned from label-free probe features and released verifier outcomes. Compare analytic per-mode action tables with learned ridge action values; distinguish classifier calibration error from utility loss. Use a held-out family of fault mechanisms crossed with ordinary and long-cycle graphs so that mechanism generalization and task-law transfer can be separated. Test the value of a one-visit calibration feature, the exact cost of a paired component probe and cohort-length amortization. Reuse no final outcomes for training or margin selection. Physically execute only the chosen probes and count all work including the acquisition head, fallback and task verification, before making hardware claims. These are bounded research directions, with checkpoint replacement and external promotion remaining separate.

## CSM-16B: Calibrated fault posterior and physically selective acquisition

[Source](../../research/causal_self_model/csm16b_posterior.py), [protocol](../../research/causal_self_model/CSM16B_PROTOCOL.md), [CPU workflow](https://github.com/MoralityLabAI/SelfModels/actions/runs/46579157279), [aggregate audit](../../research/causal_self_model/csm16b_aggregate.json). Compact seed receipts: [503](../../research/causal_self_model/csm16b_seed503.json), [509](../../research/causal_self_model/csm16b_seed509.json), [521](../../research/causal_self_model/csm16b_seed521.json), [523](../../research/causal_self_model/csm16b_seed523.json). Complete cohort-level data are in the workflow artifacts.

CSM-16B replaces the unconstrained action-value ridge with a four-mode posterior and beta-smoothed accuracy tables indexed by mode, query depth and selected answer depth. Four recreated clamped-hop core initializations qualify, with clean competence .989583, 1, 1, .994792 and development mode-information opportunity .089201 for each. The native factor training and clean fidelity screens pass. These are repeated core initializations, not independent model-seed replications.

The 832 new cohorts each contain twelve task graphs and two calibration graphs, 11,648 labeled graph identities in total. The generator excludes 13,248 earlier CSM-13/16 graph identities and enforces disjointness among new cohorts. Training has 160 cohorts; likelihood fitting has 96; development includes 96 short-cycle and 96 long-cycle cohorts with known modes. Four 96-cohort final cells cross seen/unseen injected carry faults and short/long starting cycles. Evaluation at length six uses the first six tasks of the length-twelve cohort, not an independent sample.

Each probe's ridge classifier uses offline simulator mode labels. A separate likelihood cohort calibrates a four-category observation distribution. The policy updates a four-mode posterior from the selected probe and from each subsequent chosen specialist's independently verified correctness. Fallback supplies no mode evidence. A temperature and uniform shrinkage are selected on posterior-only development; acquisition margins and fixed probe choice are then selected on development. The one-probe acquisition value integrates the fitted observation likelihood and the greedy expected future task values, less the probe price. It ignores later feedback's information value. The posterior excludes the two unseen fault modes, and the task-outcome independence model is an approximation.

Actual live execution dispatches only the selected inspection trajectory or pair and the selected specialist visits. Audit banks are computed separately and are excluded from timed paths. Six-visit native, rotated, zero-dose sham and independent clean-pair probe classifiers have matched feature dimensions. The native probe reuses the pinned BPD factors and injects one selected fitted write at visit two; the rotated control matches its physical write norm per row. Core and factor hashes remain frozen. All 688 recorded policy rows satisfy action counts, actual task/probe visit counts, reward and utility accounting, and the applicable timing and dose checks. Maximum observed absolute dose error is 9.54e-7. The initial arithmetic audit used an overly tight 1e-9 net-utility tolerance; direct inspection found at most 1.788e-9 error from float32 scalar visit-price multiplication. The audit tolerance was revised to 1e-8, leaving all substantive thresholds unchanged.

| Probe classifier | Calibration accuracy |
|---|---:|
| One clean visit | .278646 |
| Two clean visits | .489583 |
| Three clean visits | .479167 |
| Two independent clean graphs | .437500 |
| Native paired probe | .515625 |
| Rotated paired probe | .518229 |
| Zero-dose sham | .513021 |

The first visit is unaffected by the injected carry condition, so its approximately chance classifier provides a useful negative control. The paired native classifier has no resolved advantage over the rotation control. In all four seeds and both cohort lengths, the calibrated active policies decline every probe. The calibrated posterior uses the pooled specialist/fallback schedule. All final cells have the following length-twelve pooled and active-native utilities:

| Final cell | Pooled | Active native | Mode-informed training table |
|---|---:|---:|---:|
| Seen faults, short cycle | .784167 | .784167 | .873741 |
| Seen faults, long cycle | .795278 | .795278 | .873542 |
| Unseen faults, short cycle | .783889 | .783889 | n/a |
| Unseen faults, long cycle | .789722 | .789722 | n/a |

Equal-cell, equal-seed length-twelve means:

| Policy | Utility | Task visits per task | Probe visits per task |
|---|---:|---:|---:|
| Dense | .419240 | 3 | 0 |
| Public query-depth schedule | .482066 | 1.990885 | 0 |
| Pooled | .788264 | 1 | 0 |
| Posterior without probe | .788264 | 1 | 0 |
| Fixed two-visit clean | .782075 | 1.003255 | .166667 |
| Fixed three-visit clean | .778301 | 1.008898 | .25 |
| Fixed native | .768464 | 1.008898 | .5 |
| Fixed rotated | .768264 | 1 | .5 |
| Fixed sham | .768329 | 1.008681 | .5 |
| Active native | .788264 | 1 | 0 |
| Active rotated | .788264 | 1 | 0 |
| Active all | .788264 | 1 | 0 |

The length-six pooled and active-native utilities both equal .788750. All paired gains for the primary posterior and active-native comparisons are exactly zero. Both engineering screens fail. The pooled policy answers one-hop tasks and uses modeled fallback on about 66.17% of tasks at length twelve, with .338325 correct-specialist fraction. This policy sees almost no useful fault evidence: faults affect later recurrence, while first-visit execution is shared and fallback yields no diagnostic outcome. The true-mode reference still has substantial value on the seen modes. That gap is not a measured benefit of the fitted probe or posterior controller.

Mean of CPU process-time bank medians over the four seeds and four cells:

| Cohort length | Pooled CPU ms | Posterior-only CPU ms | Active native CPU ms | Active all CPU ms |
|---|---:|---:|---:|---:|
| 6 | 15.128 | 16.073 | 26.663 | 26.789 |
| 12 | 28.706 | 31.296 | 44.654 | 44.629 |

Each bank contains 96 cohorts and each median uses three live repetitions with offline audit work omitted. These timings include actual selected recurrence and policy computation, including evaluation of candidate acquisition values, but the fallback is still a modeled reward with no external solver. The fixed-probe controls actually execute their inspections; the active policies execute zero selected probe visits. The negative speed result shows that declining information can itself incur overhead in the current implementation. No end-to-end service acceleration or pretrained SLM improvement is claimed.

## CSM-16C: Exact finite-horizon feedback-planning audit

[Executable](../../research/causal_self_model/csm16c_feedback_planning.mjs), [four-table receipt](../../research/causal_self_model/csm16c_planning_report.json).

This retrospective model-based audit asks whether the failure to acquire useful evidence follows from greedy action choice. It uses the four fitted CSM-16B conditional accuracy tables, not the held-out native task outcomes. A uniform prior over the four known modes and a given six-query sequence determine a finite decision problem. The three specialist depths provide a Bernoulli verifier result with fitted mode-conditional probability and cost .04 times the additional visits. Fallback yields .68 without an observation. Conditional independence given the fixed mode is assumed. The recursive state is the query position and counts of successes/failures for each of the nine query/action pairs. A joint-mass recursion evaluates all legal actions, with exact expectation under the fitted finite model up to floating-point arithmetic. The optimal and greedy-feedback policies are independently evaluated in the same recursion. Pooled and known-mode expected values bound the computed policies.

| Six-query sequence | Pooled/greedy | Optimal feedback planning | Known-mode reference | Optimal minus greedy |
|---|---:|---:|---:|---:|
| 1,2,3,1,2,3 | .785629 | .785629 | .870186 | 0 |
| 2,3,2,3,2,3 | .680000 | .693071 | .806835 | .013071 |
| 2,2,2,2,2,2 | .680000 | .778887 | .877018 | .098887 |
| 3,3,3,3,3,3 | .680000 | .680000 | .736652 | 0 |

All four fitted tables show the same qualitative result. For repeated depth-two queries the planner selects a two-visit specialist on the first query, while the greedy policy selects fallback. The first specialist answer is informative about which later answer depth is useful. That exploratory decision raises modeled expected utility by approximately .099 per task. The hard alternating sequence shows a smaller positive opportunity; the balanced and all-depth-three sequences do not. These are model-based expectations from fitted tables and selected illustrative schedules, not new native test execution, a held-out forecast calibration result, or a generalization claim.

### Consequences for the next native experiment

The next controller should explicitly value the information supplied by selected task actions, rather than use a posterior solely to optimize immediate success. Predeclare a cohort distribution with independently varied query compositions, evaluate exact small-horizon planning against approximations, and preserve cheap pooled/fallback baselines. Distill the planner into a compact policy with separate training and untouched native evaluation graphs; test whether an exploratory reasoning visit beats paid calibration probes after measured execution cost. Compare BPD only when it adds value beyond such task feedback and clean probes. Keep the finite legal action set, fixed verifier, frozen checkpoint and independent review. No external model changes or promotion follow from CSM-16B/16C.

## CSM-17: Native execution of finite-horizon task-feedback exploration

[Source](../../research/causal_self_model/csm17_native_exploration.py), [registered protocol](../../research/causal_self_model/CSM17_PROTOCOL.md), [CPU workflow](https://github.com/MoralityLabAI/SelfModels/actions/runs/46583364675), [aggregate audit](../../research/causal_self_model/csm17_aggregate.json), [audit source](../../research/causal_self_model/audit_csm17.py), [previous-checkpoint model preflight](../../research/causal_self_model/csm17_preflight.json). Compact receipts: [503](../../research/causal_self_model/csm17_seed503.json), [509](../../research/causal_self_model/csm17_seed509.json), [521](../../research/causal_self_model/csm17_seed521.json), [523](../../research/causal_self_model/csm17_seed523.json). Full cohort-level receipts are in the linked workflow artifacts.

The CSM-16C fitted-model expectation is tested through actual selected native task execution. Four previously used CSM-13 clamped-hop seeds are recreated; clean competence is .989583, 1, 1, .994792 respectively. Each run refits conditional task accuracy and diagnostic classifiers/likelihoods on the original CSM-16B training and likelihood cohorts, so the old checkpoint hashes and tables are not assumed to transfer. All four clean competence and BPD reconstruction screens pass. New evaluation uses 16 cells crossing four fixed six-query schedules with familiar/unseen injected carry faults and short/long starting cycles. Each cell contains 48 cohorts of six task graphs and two calibration graphs, totaling 6,144 distinct labeled graph identities. The generator excludes all 24,896 CSM-13, CSM-16 and CSM-16B graph identities, enumerates remaining permutations, and reserves long-cycle graphs first. Both query composition and mode balance are fixed by design; these public synthetic schedules were motivated by CSM-16C rather than sampled from a representative deployment workload. The same evaluation cohorts are shared across seeds.

The controller's legal actions choose one, two, or three reasoning visits or a modeled fallback of .68. One visit is a common sunk cost and subsequent visits cost .04. Only a selected specialist's independently verified correctness becomes a new observation. In the fitted decision problem, conditional task outcomes are independent Bernoulli variables given a persistent mode and query/action pair. An unnormalized joint-mass Bellman recursion compiles a count-state policy for the public query sequence, with three specialist actions and an observation-free fallback. At decision t, for mode masses w and query k, a specialist action a has value

```text
sum_m w[m] * (p[m,k,a] - price*a)
  + V(t+1, count+failure(k,a), w*(1-p[:,k,a]))
  + V(t+1, count+success(k,a), w*p[:,k,a]).
```

The fallback returns .68 times the total mass plus the unchanged-belief continuation. The terminal value is zero. Counts are packed into an integer key; exact fitted-model expectations satisfy the pooled and known-mode value bounds. The planner can select a negative-immediate-value task to gain future information. An optional initial inspection is chosen by expected optimal feedback value over its fitted discrete classifier likelihood, less its full visit cost; subsequent choices are optimal within the fitted finite model, conditional on the acquired category. This permits one initial probe only, and does not claim optimal unrestricted active sensing. The known-mode comparison uses the training-fitted table and receives the true mode only on familiar-mode cells.

An independent preflight on the previous CSM-16B tables predicts that a two-visit clean inspection is preferred for the balanced, alternating hard and repeated depth-two schedules, and no inspection for repeated depth three. Recreated-core fits make the same active-all selection in all four seeds. Native, rotated, sham and independent-clean-pair probes execute six visits each. Native and rotated perturbations are qualified against the same per-root physical write norm on the pinned BPD site. All four runs pass frozen hashes, selected task parity against a separately evaluated full trajectory, and actual task/probe visit counts. The audit covers 1,056 policy rows, maximum utility identity error 3.56e-16 and maximum observed absolute physical-dose error 9.54e-7. Full counterfactual audit work is excluded from live timing. The factor fitting remains an offline clean-core qualification; no claim of reconstruction fidelity under unseen faults follows.

### Live native task results

| Schedule | Greedy (either mode family) | Exact fitted-model policy, seen | Exact fitted-model policy, unseen | Active two-visit clean, seen | Active two-visit clean, unseen |
|---|---:|---:|---:|---:|---:|
| Balanced | .786667 | .786667 | .786667 | .791753 | .684531 |
| Alternating hard | .680000 | .691944 | .562674 | .708733 | .560330 |
| Repeated depth two | .680000 | .783663 | .443281 | .800035 | .492465 |
| Repeated depth three | .680000 | .680000 | .680000 | .680000 | .680000 |

All means weight the relevant graph cells and four shared initialization seeds equally. Repeated depth-two seen-mode utility improves by .103663 over greedy. Paired seed gains are .108403, .101528, .102778, .101944, so the registered feedback engineering screen passes. This realized gain is close to CSM-16C's earlier fitted-model expectation of .098887, although they are different quantities. A fixed first depth-two exploratory task followed by greedy belief updates achieves .762188 on this schedule; active two-visit clean inspection plus optimal feedback reaches .800035. The seen-mode reference achieves .880000. The first exploratory reasoning action is therefore a useful source of feedback in this constructed stationary family. The optimal fitted-model planner is not universally best on actual shifted data.

| Controller | Seen mode mean | Unseen mode mean | Equal-cell macro | Mean task visits | Mean probe visits |
|---|---:|---:|---:|---:|---:|
| Pooled / greedy | .706667 | .706667 | .706667 | 1 | 0 |
| First depth-two exploration | .727504 | .620260 | .673882 | 1.216960 | 0 |
| Optimal feedback (no probe) | .735569 | .618155 | .676862 | 1.273817 | 0 |
| Fixed clean two-visit inspection | .742010 | .596016 | .669013 | 1.371094 | .333333 |
| Fixed native paired inspection | .712652 | .552747 | .632700 | 1.449273 | 1 |
| Active clean two-visit inspection | .745130 | .604332 | .674731 | 1.325412 | .25 |
| Active clean pair | .736259 | .613958 | .675109 | 1.289876 | .125 |
| Active native | .733754 | .614036 | .673895 | 1.293945 | .25 |
| Active rotated | .733863 | .613520 | .673691 | 1.295139 | .25 |
| Active sham | .735373 | .607977 | .671675 | 1.305013 | .125 |
| Active all | .745130 | .604332 | .674731 | 1.325412 | .25 |

The optimal planner improves all four seen-mode means relative to pooled (mean +.028902) but harms all four unseen-mode means (mean -.088511). The equal-cell aggregate is consequently worse than pooled. On repeated depth-two unseen-mode tasks, the loss is particularly severe: -.236719 versus fallback. This identifies an open-set decision problem: the fitted posterior excludes two injected runtime conditions, and exact planning within that closed model need not control regret outside it. The feedback engineering screen was restricted to the registered seen-mode hypothesis; it does not license deployment on the unseen modes. The simple pooled baseline receives a favorable stipulated fallback payoff and answers only the one-hop tasks in this schedule mix (overall specialist correct fraction .083333, fallback .916667). It is a strong risk-averse controller under the experiment's specified utility.

The native incremental diagnostic screen fails. Active native minus active rotated is only +.000204, versus active clean pair -.001213, versus sham +.002220 and versus no-probe optimal -.002967. Active-all always selects the cheaper clean inspection when any inspection is purchased. This result favors studying verified task feedback and inexpensive clean observations before adding mechanism-specific probes.

### Measured computation

Each seed compiles 256,893 memoized count-state entries across the four schedules and all probe-output priors; CPU compilation costs are 2.013, 3.576, 1.996 and 1.864 seconds. Cached policy execution is measured separately using three live repetitions per cell, with 48 cohorts per batch, offline full-trajectory audit omitted.

| Controller | CPU ms per 48-cohort six-task bank |
|---|---:|
| Pooled | 8.572 |
| Greedy | 8.614 |
| First depth-two exploration | 10.936 |
| Optimal feedback | 10.414 |
| Fixed native probe | 21.301 |
| Active all | 13.367 |

Means of per-bank process-time medians across all 16 cells and four seeds. Compilation and diagnostic fitting are additional offline costs. There is no measured acceleration over the pooled baseline. The fallback remains a modeled utility, rather than a physically executed external solver. Conditional native recurrence and selective probes really execute, but the test is not a complete inference-service latency measurement.

### Consequences for CSM-18

A useful next test is an open-set predictive self-model with a protected fallback and explicit residual uncertainty about execution laws. Distinguish epistemic uncertainty about which known model applies from model misspecification itself. Fit a bounded unknown-mode likelihood or ambiguity envelope using separate development faults, then evaluate posterior-predictive surprise, fallback gating and robust feedback planning against pooled and ordinary closed-model planning on untouched fault mechanisms. Calibrate cumulative evidence and the value of costly exploration independently; preserve the seen-mode opportunity while bounding losses under novel modes. Treat the negative native BPD control as an important baseline. Only bounded externally verified actions are in scope, with no modification of the evaluator, no uncontrolled checkpoint edits or promotion. No CSM-17 pretrained Baby Goblin result or independent statistical confirmation is established.

## CSM-18: Open-set predictive self-model and pathwise exploration budgets

[Source](../../research/causal_self_model/csm18_open_set.py), [registered protocol](../../research/causal_self_model/CSM18_PROTOCOL.md), [native CPU workflow](https://github.com/MoralityLabAI/SelfModels/actions/runs/46586231004), [aggregate audit](../../research/causal_self_model/csm18_aggregate.json), [independent envelope audit](../../research/causal_self_model/csm18_envelope_audit.json). Compact receipts: [503](../../research/causal_self_model/csm18_seed503.json), [509](../../research/causal_self_model/csm18_seed509.json), [521](../../research/causal_self_model/csm18_seed521.json), [523](../../research/causal_self_model/csm18_seed523.json). Full per-cohort receipts are available as workflow artifacts.

CSM-17 showed that exact finite-horizon planning over a closed fitted mechanism bank can profit from verified task feedback under familiar faults while incurring substantial regret under novel faults. CSM-18 adds a finite open-set proxy bank and a separate model-independent admissibility constraint. Recreate the four previously used native tied-core initializations, refit the known-mode accuracy table on the CSM-16B fitting set, and require .90 clean competence. All four qualify. Their competence scores are .994792, 1, 1, .994792. The recreated checkpoint need not match the earlier checkpoint byte for byte. CSM-18 does not fit or acquire native BPD probes.

New graph sampling excludes the 31,040 labeled graph identities consumed by CSM-13, CSM-16, CSM-16B and CSM-17. Of the remaining 9,280 permutations, 8,802 have at least one eligible short-cycle start and 907 have at least one eligible long-cycle start; these support counts overlap. Reserve long-cycle graphs first, then sample without replacement. The experiment introduces 3,456 new graph identities: 1,536 final task graphs in sixteen cells with 16 six-task cohorts each, 1,152 development task graphs in eight cells with 24 cohorts each, and 768 graphs in 128 proxy-fitting cohorts. The two earlier unseen carry conditions (cursor-once reset and reset-both) supply proxy accuracy tables on fresh fitting graphs. The two new final-only conditions are token-position carry displacement and sign reversal before visits two and three. Final novel faults and graphs are excluded from proxy fitting and policy selection. These are deliberately injected native runtime faults, not an estimate of natural deployment fault prevalence. Four reused initialization seeds share the same public graph cohorts; this is development evidence, not independent statistical confirmation.

### A model-independent regret envelope

The reference pooled schedule chooses a one-visit specialist for query one and modeled fallback for queries two and three. This action identity is checked from the fitted training table before qualification. Set reward units to integers: success 25, fallback 17, and cost one per extra visit. For a hard query, specialist action a in {0,1,2} has a+1 actual reasoning visits and realized net reward 25*y-a, where the independent verifier supplies y in {0,1}. Define cumulative hard-query debt D as the sum of the fallback reward minus each chosen hard-query reward. Then

```text
fallback:       D' = D
specialist a:   D' = D + 17 + a - 25*y
admissibility:  D + 17 + a <= B.
```

Easy-query actions are constrained to equal the reference. Starting at D=0, the displayed inequality implies D'<=B for either verifier outcome; fallback leaves D unchanged. Induction proves the prefix debt bound for every possible outcome sequence, independent of the estimated fault likelihood. For a fixed horizon L, terminal mean utility on the same tape is at least pooled utility minus B/(25*L). This is a pathwise comparator bound in the specified simulator, not a claim about a real fallback solver, unknown verifier reliability, action-dependent future tasks, or external service costs. It requires the specified protected easy actions and fixed reward/cost units.

The independent integer-state enumeration checks 770, 1,171 and 1,524 reachable state transitions at budgets 19, 38 and 57 respectively. No violation occurs; the upper debt bound is tight on abstract legal hard-query sequences at each budget. The bound applies to the constrained policies by construction, including under novel fault conditions. It does not apply merely because an unconstrained policy empirically incurs small debt.

### Open-set policy construction

The fitted closed model uses four known-mode Bernoulli accuracy tables indexed by query/action depth. An expanded finite mixture adds the two proxy tables, with total proxy prior mass rho in {.10,.25,.50}. This approximates open-set uncertainty; posterior proxy mass is not a calibrated probability that any arbitrary unknown mechanism is present. The surprise-gate family restricts hard actions to fallback whenever proxy posterior mass exceeds a threshold (.35,.50,.75; initial proxy mass .25). This is a heuristic likelihood-ratio decision, distinct from the deterministic pathwise regret guard.

An exact fitted-model count-state Bellman recursion considers all legal actions under each policy's constraint. The integer code determines observation counts and hard-query debt. Compile budgets .76,1.52,2.28 absolute utility units per cohort, proxy priors, combined constraints and surprise gates. Check constrained expected values against unrestricted model values. The fixed first-failure comparator starts with depth-two exploration and switches to hard fallback after a hard failure; it has no formal budget guard.

Development selection requires preserving at least half of the unrestricted closed planner's repeated depth-two known-mode gain and seen-mode mean utility at least pooled minus .005, then maximizes equally weighted known/proxy development utility. If no candidate qualifies, choose pooled. All four seeds select budget .76, open prior .25, combined prior .25 with budget 2.28, and surprise threshold .75, with the surprise policy selected across families. The fixed .25 open model, fixed .76 combined guard and selected surprise policy produce identical aggregate observed utilities on final cells. Consequently, the final gain cannot be attributed specifically to adding the surprise gate or the debt guard beyond including proxy hypotheses. The fixed combined policy has the additional explicit pathwise guarantee, even though its observed utility equals the heuristic policy here.

### Native results

All four CPU jobs complete. The independent arithmetic audit covers 832 policy rows, including 256 budgeted rows, with zero count or budget violations and maximum utility identity error 1.74e-16. The displayed maximum prefix debt field is float32 rounded; its error relative to the exact 1/25-unit value is at most 2.87e-8. The actual native policy checks integer debt at each decision and against packed counts. The independent arithmetic aggregation reconstructs the integer debt display rather than interpreting floating display noise as a budget violation. Actual selected recurrent execution is compared with separately evaluated full counterfactual banks; no unchosen outcome informs the live policy.

| Controller | Familiar faults | Novel faults | Equal-cell macro | Worst cell | Maximum observed prefix debt |
|---|---:|---:|---:|---:|---:|
| Pooled / greedy | .706667 | .706667 | .706667 | .680000 | 0 |
| Closed planning | .737526 | .619219 | .678372 | .442604 | 1.48 |
| First-failure control | .728607 | .620638 | .674622 | .562917 | .72 |
| Fixed budget .76 | .732357 | .648854 | .690605 | .562917 | .72 |
| Open prior .25 | .728854 | .677487 | .703171 | .562917 | .72 |
| Open prior .25 + budget .76 | .728854 | .677487 | .703171 | .562917 | .72 |
| Selected surprise gate | .728854 | .677487 | .703171 | .562917 | .72 |

The fixed budget alone reduces novel-mode regret by .029635 relative to closed planning. The open prior recovers .058268 novel-mode utility relative to closed planning, with .008672 lower familiar-mode utility. Overall utility .703171 remains .003496 below pooled, within the registered .005 tolerance. Novel-mode utility remains .029180 below pooled. The result is a reduction in the cost of model misspecification, not an elimination of it.

| Six-query schedule | Pooled | Closed, seen | Closed, novel | Selected, seen | Selected, novel |
|---|---:|---:|---:|---:|---:|
| Balanced | .786667 | .786667 | .786667 | .786667 | .786667 |
| Alternating hard | .680000 | .694010 | .565469 | .680000 | .680000 |
| Repeated depth two | .680000 | .789427 | .444740 | .768750 | .563281 |
| Repeated depth three | .680000 | .680000 | .680000 | .680000 | .680000 |

The chosen open-set policy retains .088750/.109427 = 81.10% of the closed planner's familiar depth-two gain. The hard alternating policy declines the exploration whose fitted closed-model expected gain is small. On repeated depth-two novel faults, open-set protection limits but does not eliminate the loss; it still falls below fallback. The average of per-cell 10th-percentile cohort utilities improves from .617708 (closed) to .676667 (selected), versus .706667 pooled. These are descriptive averages of cell quantiles, not a global tail quantile or a formal confidence guarantee.

All six registered engineering conditions pass: four qualified cores; familiar repeated depth-two improvement >=.05; at least half of closed-model gain retained; familiar macro >= pooled; novel improvement >=.03 with at least three positive paired seeds; overall utility >= pooled-.005. The four novel-minus-closed gains are .059688, .060000, .058177 and .055208. These are paired across reused core initializations on common cohorts and do not constitute independent confirmation. No promotion follows.

### Measured computation

The complete candidate plan bank compiles about 100,200 count-state entries per seed, taking .726–1.125 CPU-seconds in these CI runs. The following timings average per-cell medians over four seeds and sixteen cells, each containing 16 six-task cohorts; each median uses three live repetitions and excludes offline full-trajectory audit and compilation.

| Policy | Mean actual visits/task | CPU ms per bank |
|---|---:|---:|
| Pooled | 1.000000 | 6.906 |
| Closed | 1.276855 | 8.347 |
| Fixed budget .76 | 1.165853 | 8.060 |
| Open prior .25 + budget .76 | 1.099121 | 7.539 |
| Selected surprise gate | 1.099121 | 6.839 |

Timing differences between implementations are workload-specific; no robust hardware acceleration over pooled follows from these small differences. The fallback is a stipulated utility, not executed external solving, and the verifier comparison is a synthetic graph check. Native BPD is not a factor in this positive result.

### Consequences for CSM-19

Retain the model-independent budget as an external execution constraint, separate from the learned posterior. The prior proxy model addresses the observed misspecification more effectively than the regret guard alone, but still loses on repeated hard queries outside the bank. The next question is whether a bounded discovery action or an ambiguity-aware planner can distinguish the benefit of learning an execution law from short-term confidence in a proxy hypothesis. Evaluate budget-calibrated robust priors and explicit rejection of the fitted model on new task distributions; include no-change and the identical-utility fixed open+budget controller as strong comparators. For larger horizons, compare compact amortized value prediction against exact planning on small cases while preserving the integer admissibility check outside the predictor. The finite 8-node permutation support is nearly exhausted; further graph-disjoint experiments should use a new task family or independently controlled larger graph support rather than quietly reusing prior test identities. These are bounded research directions, with independent evaluation and any checkpoint promotion remaining separate.

## CSM-19: Ten-node ambiguity-aware planning and amortized value heads

[Source](../../research/causal_self_model/csm19_amortized.py), [registered protocol](../../research/causal_self_model/CSM19_PROTOCOL.md), [CPU workflow](https://github.com/MoralityLabAI/SelfModels/actions/runs/46591048968), [aggregate audit](../../research/causal_self_model/csm19_aggregate.json), [independent root-value audit](../../research/causal_self_model/csm19_root_audit.json). Compact seed receipts: [601](../../research/causal_self_model/csm19_seed601.json), [607](../../research/causal_self_model/csm19_seed607.json), [613](../../research/causal_self_model/csm19_seed613.json), [617](../../research/causal_self_model/csm19_seed617.json). Complete cohort vectors are available in the workflow artifacts.

CSM-19 expands the native graph universe to ten-node labeled permutations (10! identities). Four fresh model seeds train one physically tied LoopedChase block of width 48 with four attention heads, using three visits and clamped intermediate-hop supervision. Each 31,354-parameter core receives 3,200 AdamW updates and 153,600 graph presentations. All four reach perfect clean final-answer accuracy on the 384-graph competence set. The fitted pooled schedule qualifies with one-visit specialists on depth-one queries and fallback on depths two and three. No eight-node core or graph is reused. All seeds share the public cohorts.

The experiment allocates 20,160 distinct graph identities: 4,800 warmup, 384 competence, 3,456 table-fitting, 2,304 development and 9,216 final task graphs. Each known/proxy mode contributes 192 fitting graphs per requested depth. The 20 final cells cross five public query sequences with familiar/novel faults and short/long cycles. There are 64 cohorts per cell, with six tasks in four schedules and twelve tasks in the repeated-depth-two schedule. Long cycles have length nine or ten at the start node. The new final-only faults are partial even-position carry reset and a one-time two-position carry displacement at the third visit. These faults are excluded from the fit and development sets. They turn out to be less adverse to exploratory reasoning than CSM-18's novel faults. Public fixed cohorts are not concealed confirmation.

### Fitted planning and distillation

Use four known-mode and two proxy Bernoulli accuracy tables with beta smoothing. The seventh, synthetic stress hypothesis uses minimum fitted accuracy, halved for hard queries and clamped to [.005,.995]. Its mass is selected from zero, .10 and .25 with .25 total proxy mass and the remainder assigned uniformly across known modes. Exact finite-horizon joint-mass Bellman recursion uses the query schedule, prior and count-state feedback. All planned policies match pooled on easy queries. The closed planner has no hard-debt restriction. Every open/stress policy and every student uses the CSM-18 integer guard with budget 19 units (.76 absolute utility), independent of the policy model. The external guard permits a hard specialist of depth a+1 only when D+17+a<=19, with success 25, fallback 17, extra visit cost 1. It retains the pathwise comparator bound under the same modeled fallback and fixed-tape assumptions. Novel-mode likelihoods are not fitted. The prior-selection rule maximizes worst known/proxy development group gain subject to retaining at least half the open-budget familiar depth-two-six gain and a known-mode nonregression tolerance. Every seed selects the fixed open-budget prior (zero stress mass) and passes the development retention condition. The stress-.10 arm happens to give identical observed final utilities. These are finite mixture and prior-selection experiments, not a minimax theorem.

Distillation uses at most 512 enumerated teacher count states per time index and schedule. Each seed produces 5,567 training states, and both six- and twelve-task schedules contribute. Three equally sized heads per seed use 52 input coordinates, 24 tanh hidden units and four outputs (1,372 parameters), 1,200 AdamW updates, and 76,800 presentations. Full-value targets are conditional finite-horizon action values centered at fallback (or the forced easy action). Myopic targets remove continuation value. The shuffled control permutes full targets within remaining-horizon and legal-mask buckets. All students retain the exact fitted posterior update, remaining query sequence, debt, immediate action values and external legality mask. Only the action-value mapping is amortized. The horizon-twelve comparison is not zero-shot length extrapolation. The exact teacher's root action and conditional continuation are also recomputed independently from stored tables.

All native decisions actually execute their selected task visits; the verifier releases only the selected specialist outcome. A full-trajectory audit bank checks answer parity independently and does not enter timed inference. The fallback remains a stipulated reward, with no actual external solver. The arithmetic audit covers 720 policy rows, including 560 guarded rows; all integer guard and execution-count checks pass. Maximum utility identity error is 2.05e-16. The full student reaches the exact 19-unit budget on at least one prefix, while the open-budget teacher's largest observed prefix debt is 18 units. The legal mask overrides 4,286 raw full-head proposals across the evaluated seed/cell rows (including forced easy-query actions and restricted hard actions). This is a count of proposals changed by the mask, not 4,286 actual unsafe actions. Actual guarded budget violations are zero.

### Native transfer results

| Policy | Familiar faults | Novel faults | Equal-cell macro | Mean actual visits/task |
|---|---:|---:|---:|---:|
| Pooled | .701268 | .701333 | .701301 | 1 |
| Closed planner | .753707 | .824576 | .789141 | 1.491536 |
| Open + budget (selected) | .739642 | .801217 | .770430 | 1.303158 |
| Stress .10 | .739642 | .801217 | .770430 | 1.303158 |
| Stress .25 | .723460 | .751165 | .737312 | 1.148958 |
| Full-value student | .722378 | .734061 | .728219 | 1.141650 |
| Myopic student | .701268 | .701333 | .701301 | 1 |
| Shuffled student | .659910 | .700773 | .680342 | 1.166032 |

The selected teacher improves macro utility over pooled by .069129 and familiar repeated-depth-two-six utility by .080911. Its novel macro is .023358 lower than closed, so the ambiguity-transfer screen fails despite the positive pooled comparison and valid regret envelope. The closed planner's maximum observed prefix hard debt is 38 units, exceeding the declared 19-unit budget; it is not subject to that budget. Its higher empirical utility is therefore a risk/utility comparison, not a violation of the protected policies' guarantee.

| Schedule | Pooled, seen | Selected, seen | Full student, seen | Selected, novel | Full student, novel |
|---|---:|---:|---:|---:|---:|
| Balanced six | .786341 | .786341 | .786341 | .786667 | .786667 |
| Alternating hard six | .680000 | .680000 | .680000 | .680000 | .680000 |
| Repeated depth two six | .680000 | .760911 | .680000 | .930260 | .680000 |
| Repeated depth three six | .680000 | .680000 | .680000 | .680000 | .680000 |
| Repeated depth two twelve | .680000 | .790957 | .785547 | .929160 | .843639 |

The full-value student outperforms the matched myopic and shuffled heads on all four seeds. Its mean gain is .026919 over myopic and .047878 over shuffled. The corresponding registered paired-gain conditions pass, but the complete student engineering screen fails: macro utility is .042210 below the teacher and the familiar six-task exploration gain is zero. The familiar twelve-task gain retains approximately 95.1% of the teacher's improvement over pooled, with worse transfer to the novel faults. Teacher-action agreement on the student's own visited histories is .928613 (myopic .800000; shuffled .671794). This high aggregate agreement does not establish decision fidelity at important early exploration states. Every full-value head misses the useful six-task opportunity on the familiar cohorts. Training state sampling is balanced by time within schedule but not by probability of visiting a state or the downstream regret of choosing its wrong action.

The independent root-value recomputation agrees with the four fitted teachers to 2.23e-16 maximum error. All choose a two-visit specialist at the initial state of both repeated-depth-two schedules. The mean conditional total-return advantage over immediate fallback followed by optimal continuation is .102838 at six tasks and .103217 at twelve. The two margins are similar; the teacher's short-horizon opportunity has not disappeared. These are modeled conditional Q margins, not realized native utility differences. The receipt-level diagnosis motivates auditing critical states and training a decision-sensitive objective. It does not establish which particular optimization or representation defect caused the student error.

### Computation and limitations

Core training takes 39.85–57.86 process CPU seconds per seed. The full candidate bank compiles 77,664 memo entries per seed in .794–1.227 CPU-seconds; each student fit uses .699–1.477 CPU-seconds. Per-bank medians of three live repetitions, averaged equally over the four seeds and 20 cells of 64 cohorts, are 14.889 ms for pooled, 26.041 ms for the selected cached exact planner and 30.718 ms for the full-value student. The cached teacher avoids online recomputation, while the student still updates the exact posterior and performs mask and feature construction. Neither policy demonstrates acceleration over pooled; the student does not accelerate the cached teacher. A small fixed schedule table is a strong control in this domain. No native BPD factor training, natural-language or pretrained-model improvement, service latency, independent confirmation or promotion follows.

### CSM-19B direction

Distill decision-critical advantages, not only global value MSE. Give equal access to the teacher states and match optimization steps while comparing ordinary MSE, weighted action-gap regression, teacher-policy classification and joint value/policy losses. Measure critical first-decision agreement and regret per schedule and horizon, including histories generated by the student itself, on disjoint development and final graphs. Consider an exact cached lookup or a sparse structured surrogate as a cheaper baseline. Preserve the external integer guard and the independently verified outcome. Use genuinely adverse final-only fault conditions to test ambiguity benefits rather than assuming that a novel fault must be harmful. Include the unrestricted closed planner, pooled fallback and fixed open-budget teacher. No claim about a learned replacement for the protected policy follows until these comparisons qualify.

## CSM-19B: Decision-sensitive distillation and sparse exact policy compilation

[Native implementation](../../research/causal_self_model/csm19b_decision_distill.py), [registered protocol](../../research/causal_self_model/CSM19B_PROTOCOL.md), [native CPU workflow](https://github.com/MoralityLabAI/SelfModels/actions/runs/46592451800), [receipt audit](../../research/causal_self_model/audit_csm19b.py).

CSM-19's full-value head missed the useful six-task exploration action while learning the twelve-task policy. CSM-19B registers a matched comparison of seven 1,372-parameter heads: uniform value MSE, teacher-occupancy-weighted MSE, occupancy and best/runner-up-gap weighted MSE, weighted teacher-action cross entropy, joint value/policy loss, myopic MSE, and shuffled-target MSE. All receive the same state sample and 1,200 optimizer updates. Teacher-reachable states are retained before sampling other legal states. The shared sampler and per-row loss normalization differ from CSM-19; the within-study uniform MSE is the relevant control. Critical states are defined by a conditional best/runner-up total-return difference of at least .05 among two or more legal actions. Actual decision regret and action agreement are recorded along visited histories. The external integer debt check remains authoritative for every head.

The native study recreates the four CSM-19 initialization seeds and fits the same known/proxy tables using only their original fitting roots. The open-budget prior remains fixed at total proxy mass .25, with no additional stress mass. Planned evaluation excludes all 20,160 earlier labeled graph identities and introduces 17,280 new decision graphs, including sign-reversed and sequence-position-reversed carry faults as final-only stress cases. Their actual adverse effect must be measured; novelty alone does not imply difficulty. Two repeated-depth-two initial schedule lengths (8 and 10) are omitted as training schedule names, though their suffixes can occur in training. This is not strict unseen-state generalization. No native BPD is fitted. The complete CPU experiment is registered and queued at this revision; no neural qualification, new native execution or timing result is asserted.

### Exact policy compilation on archived fitted tables

[Independent compiler](../../research/causal_self_model/csm19b_automaton_preflight.mjs), [preflight receipt](../../research/causal_self_model/csm19b_automaton_preflight.json), [checkpoint-bound archived policy bundle](../../research/causal_self_model/csm19b_archived_policy_bundle.json), [guarded interpreter](../../research/causal_self_model/csm19b_policy_interpreter.mjs), [interpreter audit](../../research/causal_self_model/csm19b_policy_interpreter_audit.json).

A finite policy compiled for a fixed initial query schedule can eliminate runtime belief inference without approximating its chosen actions. Let a teacher state be (t,c), where t is the task index and c is the chosen specialist-outcome count state. Its action is a(t,c). Starting at the teacher's root, retain the two successors corresponding to failure and success for a specialist, or one successor for an observation-free fallback. Define a terminal sentinel, and recursively intern the triple (action, failure-child, success-child). Nodes whose actions and continuation triples are equal have identical future action sequences for every feasible sequence of feedback bits. A fallback has identical children. This is an exact finite DAG representation of the chosen policy under its fixed initial schedules and checkpoint-bound fitted tables; it is not a general new-schedule planner. Equality follows by induction from terminal histories and the shared action/child representation. The independent compiler additionally checks each reachable history against the fitted Bellman solution and recomputes its expected value by unnormalized joint-mass traversal.

Before reading any CSM-19B native outcomes, compile seven schedules from each archived CSM-19 open-budget table. These tables belong to the archived checkpoint digests, rather than presumed identical newly recreated core weights. The preflight independently reproduces the prior teacher's reported model values on the five original schedules and checks both outcome branches of every selected specialist. All packed-state legality and integer debt constraints hold.

| Archived seed | All-legal teacher states | Teacher-reachable states | Interned nodes incl. terminal | Compact policy JSON bytes |
|---|---:|---:|---:|---:|
| 601 | 19,114 | 215 | 48 | 547 |
| 607 | 19,114 | 215 | 48 | 547 |
| 613 | 19,114 | 215 | 48 | 547 |
| 617 | 19,114 | 215 | 52 | 585 |

All-legal states are the enumerated conditional planning states across seven schedules for a single open-budget prior, rather than the complete candidate bank from CSM-19. The reduction is 367.6–398.2x relative to all-legal states and 4.13–4.48x relative to reachable teacher states. These are state-count ratios, not measured memory savings; the serialized policy byte count includes nodes and schedule roots only, excluding checkpoint metadata, verifier, schedule definitions, fitted table, and interpreter. All archived automata choose the two-visit specialist at the root of repeated depth-two schedules of lengths 6, 8, 10 and 12. The alternating hard and repeated depth-three schedules choose fallback at the initial state. The archive establishes exact policy compression for these fitted decision problems; the registered live automaton engineering screen additionally requires native execution parity and remains pending.

The independent interpreter checks the supplied checkpoint identifier, schedule, node topology, current action, and feedback transaction before advancing. Every specialist outcome must be binary and match the outstanding task/action; fallback supplies no outcome. The external admissibility check applies D+17+a<=19 before a hard specialist, and updates debt in integer units after verification. It never delegates authority to a learned predictor. The archived interpreter audit traverses 2,172 outcome-tree edges and 660 terminal paths across the four archived seeds and seven schedules. It rejects 141 invalid cases, including stale identifiers, wrong schedules, duplicate proposals, incorrect feedback indices or types, and an invalid cyclic node. Invalid acknowledgments leave interpreter state unchanged. This is a local simulator contract check, not cryptographic attestation: the caller must actually authenticate the checkpoint, policy bundle and verifier correctness. A supplied matching digest string alone cannot prove the current model is the bound checkpoint. No native core, external fallback solver or service is executed by this audit.

The exact sparse policy is a particularly strong comparator for amortized neural heads on a small finite schedule bank. Its online state transitions need neither posterior evaluation nor neural value approximation, while the external debt guard still runs. Actual native process-time comparisons and the effects of decision-sensitive losses remain unverified until the registered CPU receipts are reviewed. No independent confirmation, pretrained SLM benefit, native BPD result or checkpoint promotion is established by the archived-table preflight.
