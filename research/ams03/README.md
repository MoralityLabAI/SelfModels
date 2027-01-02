# AMS-03: learned continuation value (negative result)

Continuation of AMS-02. Reuses its public-state simulator through an optional environment-only factory, preserving the previous default campaign.

## Reproduce (Node 18+, CPU only)

```sh
node research/ams03/ams03.mjs /tmp/ams03
node research/ams03/audit.mjs /tmp/ams03
```

## Protocol

- Eight training generator families: the six AMS-02 familiar families, delayed shares, poisoned shares. Fresh split seeds: train 810000+, dev 910000+, confirm 1010000+, OOD 1110000+. 192 train, 96 dev, 192 confirmation, 144 OOD distinct roots. Each root is cloned at tariff 1/2/3 with identical hidden evidence, target, copying susceptibility. Thus 624 unique roots, 1,872 tariff-conditioned episodes per arm.
- Four structural holdouts: asymmetric share depth, late cross-pair shares, mixed specialist/share evidence, double-decoy poisoned shares. These are simulator-level transformations authored before the pilot ran. They are not unseen by the experiment designer; no holdout roots enter fitting.
- Ten-unit budget. Utility = verified success minus 0.035 * spend. Training rollout labels enumerate every legal first action at each visited training state, followed by an equal-weight mixture of the AMS-02 heuristic and a depth-aware heuristic. Both continuations see public observations only. The training label generator can access the hidden world to simulate each branch. No hindsight maximum over continuations.
- Fit 32 depth-two gradient boosted trees, learning rate 0.2, separately per action type (probe/verify/link/isolate). Features are 33 binned public statistics, including rank/support, depth, rejection history, unresolved shares, tariff and action-specific features. Identical training states and model capacity for the immediate-reward control. The continuation learner acts greedily on its fitted estimates.
- 4,251 behavior-policy training states and 48,121 action labels. Behavior mixture is heuristic, depth-aware heuristic and randomized legal actions. Learning uses train only. No iterative on-policy relabeling, uncertainty estimate, calibrated action-class comparison or exact sequential oracle.
- Restricted oracle is the hindsight success-first/minimum-spend envelope of the eight evaluated policies. It is not the exact attainable optimum. Same-root tariff outcomes are paired; statistical intervals should cluster at the root level. Do not treat three tariffs as independent roots.

## Initial pilot execution

64,272 runtime assertions passed. The model failed to beat the heuristics. Preserve all results and use a fresh holdout for subsequent policy selection.

| Policy | Train /576 | Dev /288 | Confirm /576 | Confirm spend | OOD /432 | OOD spend |
|---|---:|---:|---:|---:|---:|---:|
| Single |357|177|324|6.328|153|6.319|
| Broadcast |384|196|392|8.679|141|9.424|
| Heuristic |478|234|450|7.483|189|8.806|
| Depth |464|218|423|8.174|169|9.155|
| Greedy |478|234|450|6.899|189|8.063|
| Myopic learned |405|198|366|6.984|192|8.035|
| Continuation value |368|179|339|7.469|191|9.044|
| Continuation no communication |369|180|343|7.458|185|9.039|
| Policy oracle |567|285|556|5.328|260|5.771|

Confirmation learned utility 0.3271, myopic 0.3910, greedy 0.5398. OOD learned utility 0.1256, myopic 0.1632, greedy 0.1553. Learned vs heuristic: confirm 68 wins/179 losses, OOD 59 wins/57 losses (tariff-conditioned comparisons; cluster by root). Learning from continuation targets did not repair delayed evidence.

| Confirmation family (72 tariff episodes) | Depth | Greedy | Myopic | Continuation |
|---|---:|---:|---:|---:|
| Complementary |72|72|6|4|
| Delayed share |69|33|36|23|
| Poisoned share |27|57|15|7|
| Deceptive |27|33|72|72|

The greedy fitted Q model rarely links (confirm mean 0.047 links/episode vs greedy heuristic 0.349); disabled communication marginally improves familiar-family accuracy. Probe/verify/link training MSEs 0.1577/0.1617/0.1873. These are training residuals, not held-out calibration. Separately fitted action classes, unbalanced counterfactual action counts, continuation-policy mismatch and distribution shift under the greedy learned policy are plausible failure mechanisms. Require action-conditional diagnostics before attributing cause.

## Paired tariff intervention

On identical confirmation roots, changing link cost from one to three units:
- AMS-02 heuristic: 163/192 to 131/192; 0 gained and 32 lost, mean spend +0.5521. This is a paired causal intervention within the synthetic simulator and fixed policy, not a real-world token-cost estimate.
- Depth-aware heuristic: 142/192 to 139/192; 0 gained and 3 lost.
- Learned continuation: 111/192 to 117/192; 6 gained and 0 lost, with links decreasing from 0.109 to zero per episode. Its poor communication decisions make price effects hard to generalize.

The fresh OOD families are hard even for the restricted oracle (260/432). In particular, double-decoy is solved on only 21/108 by that oracle. This can reflect the policy library and the ten-unit horizon rather than intrinsic unsolvability.

## DataGoblin handoff

The workflow uploads four generated outputs:
- report.json, models.json (fitted trees and pilot metrics).
- train_episodes.jsonl: all 576 learned training episodes, 368 accepted and 208 unsuccessful. Input is public pre-action observation; action label and outcome are separate. Include failures for calibration rather than success-only imitation.
- train_q.jsonl: 1,712 public training states from the first three reached steps of those episodes; each legal action receives immediate and continuation reward labels. This export is a post-fit train-only sample, distinct from the 48,121 fitting labels. No test export.

Receipt seeds and hidden family must stay separate from model inputs; the seed reconstructs the target. The separate audit validates root custody, reconstructs the target independently, replays all training episodes using the AMS-02 engine, and recomputes every exported action value using the shared transition engine, AMS-02 heuristic and separately expressed depth heuristic. It is not an independent simulator or model refit.

## Follow-up hypothesis

Use train-only action-class calibration and within-state pairwise advantages instead of absolute independently fitted Q scores. Add information-preserving link masks (allow a link when it can derive a new candidate, with an explicit ablation for exploratory links), train iterative policy improvement with fresh behavior rollouts, and report a cross-fitted per-state action ranking error. Compare on new seeds and new structural families, with exact bounded planning where feasible. Also retain the successful depth heuristic as a baseline. No LDT fitting or Inky Mini rollout was performed.
