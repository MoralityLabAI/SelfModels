# AMS-04: within-state action preferences

Reproduce: `node research/ams04/ams04.mjs ams04-results`. Node 18+, no dependencies, CPU only.

## Protocol

Continuation of AMS-03. 160 train, 80 dev, 192 confirmation, 144 structural roots; each root evaluated at tariffs 1/2/3. Fresh seeds 1210000+, 1310000+, 1410000+, 1510000+, disjoint from earlier AMS campaigns. Eight familiar families; four structural transformations (staggered cross shares, late poison, mixed drift, asymmetric decoy). Only train roots enter fitting.

Fit a single 74-feature linear action scorer using weighted within-state logistic preferences between the highest rollout utility action and inferior alternatives with gap > .025. Weight each comparison by the utility gap and normalize within state. Two rounds, disjoint parity-based train root cohorts, 10 SGD epochs per fit; each tariff variant stays in its root cohort. First-round continuation mixture uses heuristic/depth/greedy, second round substitutes the previous masked learned policy for greedy. Training labels use hidden-world simulation but continuation and evaluation policies only see public states. Prior model is used to collect second-round behavior on a fraction of roots. No cross-fitted calibration claim: the two rounds are train-only policy improvement, not an independent calibration experiment.

Productive-link mask permits communication only when observed shares can yield a new candidate and enough budget remains to verify. A separate arm forces productive links and verifies derived top candidates. No change to learned weights between these inference ablations. The mask may exclude useful anticipatory links. Utility = exact success - .035 * spend.

## Results (first pilot, descriptive)

43,200 passed runtime assertions. 3,383 train states, 38,361 counterfactual action labels in memory. Report and all 480 masked-policy train episodes exported (444 verified; 36 unsuccessful). Fitting labels themselves are not exported.

| Policy | Train /480 | Dev /240 | Confirm /576 | Confirm mean spend | OOD /432 | OOD mean spend |
|---|---:|---:|---:|---:|---:|---:|
| Single |285|156|354|6.276|180|6.417|
| Broadcast |335|167|398|8.691|116|9.653|
| Heuristic |399|198|458|7.274|189|9.056|
| Depth |393|215|490|7.965|237|9.356|
| Greedy |399|198|458|6.873|189|8.750|
| Relative |432|213|509|6.556|238|8.678|
| Relative masked |444|221|521|6.545|241|8.678|
| Relative masked forced |441|219|513|6.648|241|8.595|

Masked vs unmasked: confirm 12 wins/0 losses, OOD 3 wins/0 losses. Masked vs heuristic confirm 86 wins/23 losses; OOD 93 wins/41 losses. Masked vs depth OOD 102 wins/98 losses. Tariff repetitions within a root are dependent. No independent significance claim.

Masked confirmation per family (72 episodes): independent 63, shared trap 66, complementary 72, specialist 72, drift 69, deceptive 69, delayed share 38, poisoned share 72. OOD (108 each): staggered cross 108, late poison 25, mixed drift 99, asymmetric decoy 9. Late observations remain the main failure. The mask improves results but structural generalization is still limited.

## Handoff

Train-only episodes, public observation/action pairs, outcome after action, separate receipt with root seed/family/tariff. Seeds reconstruct target and must never enter input. Retain failures. Independent target draw and shared-engine replay audit included. No LDT or real LLM fitting. The first syntactically invalid execution attempt failed before any write; this file is the corrected successful pilot.

Next: exact finite-prior planning eval in ../ams_eval. A new calibrated advantage learner and comparison to exact Bayesian planning can be pursued on that evaluator, with new sealed instances for external validity.
