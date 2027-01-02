# AMS-02: cue-free adaptive organizational control

Continuation of [AMS-01](../ams01/README.md), inspired by https://agent-sciences.org/blog/ams/.

## Run (Node.js 18+, no dependencies or model calls)

```sh
node research/ams02/ams02.mjs /tmp/ams02
node research/ams02/audit.mjs /tmp/ams02
```

## Frozen pilot protocol

- 32 possible targets, four agents, four hints per agent. Probe, verify and isolate cost one unit; pair linkage and broadcast cost 1, 2 or 3 public units. Budget 10, early stop on verified success.
- No family cue, generator ID, seed, future hint or target is passed to any policy. Every policy receives an isolated public history view; the verifier can access the target. The manager observes agent hints and ranks candidates centrally; pair/broadcast linkage is required by the environment to turn matching shares into a candidate. Links can also induce copying of current group hypotheses.
- Six known generator families, 360 train roots, 216 dev roots, 432 confirmation roots. Four withheld generator families, 288 structural OOD roots: cross-pair shares, delayed shares, a randomly positioned specialist, and one poisoned XOR group. Each tariff occurs equally often within each family and split; seed ranges are disjoint.
- Learned action policy: 29 public action/state features, linear scorer, greedy legal-action selection. Deterministic gradient-free train-only optimization (73 weight vectors; six generations of 12 mutations plus the initial vector; retain four elites; maximize successes then minimize total spend). A second policy is trained with communication disabled. A third ablation disables communication at inference using the learned full-policy weights.
- Static and heuristic controls use the same evidence, legal action set and budget, except explicitly communication-disabled arms. Static policies follow fixed exploration phases and use available legal actions; some stop early if their specified probes and candidates are exhausted. All costs are simulated, not token-, FLOP- or wall-time calibrated.
- Report the fraction exactly verified, mean budget spent, mean links, and same-wrong-answer pairs conditional on eligible pairs. The last metric has differing denominators by policy.
- Hindsight policy oracle: best outcome over the nine evaluated policies, then minimum spend. This is a restricted upper envelope and cannot be deployed. It is not an exact all-action sequential optimum.
- Initial pilot, not a preregistered independent replication. The OOD families and tariffs were authored in the same implementation as the training families; the actual fitting function evaluates training roots exclusively. Future tuning on these OOD results requires a new structural holdout.

## Initial execution

The pure JS core executed successfully with 58,324 assertions (budget, verifier soundness, deterministic replay, public input keys, and explicit fixtures). Results below are descriptive. Independent receipt audit is separate.

| Policy | Train /360 | Dev /216 | Confirm /432 | Confirm cost | OOD /288 | OOD cost |
|---|---:|---:|---:|---:|---:|---:|
| Single |255|155|320|6.074|114|6.556|
| Independent |267|156|315|7.690|109|8.740|
| Broadcast |235|137|270|8.738|233|8.208|
| Fixed AMS |249|148|286|8.565|211|8.375|
| Heuristic |313|183|358|7.046|237|7.424|
| Initial linear |40|24|48|9.778|75|9.653|
| Learned |343|206|406|5.678|217|6.781|
| Learned, comm disabled |299|183|361|6.225|111|8.306|
| Trained without comm |311|190|375|5.530|126|8.476|
| Hindsight policy oracle |360|216|432|3.933|275|5.448|

Learned vs heuristic confirmation: 63 paired wins, 15 losses (+11.11 pp). OOD: 4 wins, 24 losses (-6.94 pp). Communication-disabled inference ablation: 45 net fewer successes on confirm, 106 net fewer on OOD. Independently trained no-communication control: 31 net fewer on confirm and 91 fewer on OOD.

| OOD family (72 each) | Learned | Heuristic | Broadcast | Learned, comm disabled | Policy oracle |
|---|---:|---:|---:|---:|---:|
| Cross-share |72|72|72|15|72|
| Delayed-share |17|38|47|7|60|
| Moving specialist |66|65|42|66|71|
| Poisoned-share |62|62|72|23|72|

Learned links on average 0.167/episode on confirm and 0.691 on OOD. Confirm success is 137/144, 132/144, 137/144 at tariffs 1,2,3 respectively. OOD success is 82/96, 71/96, 64/96 respectively. Tariff groups are different roots, so these are stratified descriptive results, not paired causal price sensitivity estimates.

The delayed-share family is the largest learned-policy failure. Its decoy early signals reward excessive exploitation or repeated verification before complementary evidence becomes available. This interpretation requires trajectory-level diagnostic follow-up.

## DataGoblin / LDT handoff

343 successful on-policy training episodes in `train_verified.jsonl` (schema `ams02-controller-v1`). Each step contains the public pre-action observation, action label and resulting event. For controller imitation, use only `steps[k].observation` as input and `steps[k].action` as label. Never serialize `receipt` or the step outcome into a pre-action input. The receipt seed reconstructs the hidden target; keep it in a separate audit sidecar. History in observations includes prior outcomes and is allowed. This is success-selected synthetic policy data, not an unbiased behavioral distribution or neural LDT training result. Include unsuccessful episodes in subsequent offline RL or calibration work. Export training only. GitHub Actions artifacts carry the report and train receipts.

The independent audit reconstructs each training world from the receipt seed using a separate implementation, checks all observed hints, copy behavior, candidate rank, legal links, public state transitions, XOR evidence, operation costs, and target verification. It also checks frozen pilot aggregate regression counts. It does not independently re-fit the linear controller or validate all dev/confirm/OOD trajectories.

## Follow-up registration

Run a fresh structural holdout after adding state features for repeated failed verification, delayed complementary observations, expected value of an unobserved private probe, and value of information relative to verification cost. Include paired tariff counterfactuals on identical roots, a randomized action control, and an independently seeded optimizer comparison. Integrate existing SelfModels LDT and DataGoblin adapters only after preserving the public-state boundary. Use local Inky Mini for actual model rollouts and report tokens, verifier work, and model calls separately.

Limitations: synthetic copying, visible share tags, a centralized manager, oracle-perfect verification and hand-designed action features. The learned linear policy is neither a neural LDT nor an empirical replication of AMS on LLMs. An unchanged policy on unseen families is the scientific comparison here.
