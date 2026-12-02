# AMS-01: finite-world organizational control

Research prototype inspired by the Agent Management Science article:
https://agent-sciences.org/blog/ams/

## Reproduce

Requires Node.js 18+; no dependencies, network, GPU, or model API.

```sh
node research/ams01/ams01.mjs /tmp/ams01
node research/ams01/audit.mjs /tmp/ams01
```

The generator emits `report.json` and `train_verified.jsonl`. Keep generated outputs out of Git. The workflow uploads them as a run artifact when available.

## Experimental contract

- 32 candidate values; four agents, four private hints per agent; exactly eight available operations per episode.
- Six equally weighted families: independent signals, shared false leads, complementary XOR evidence, a specialist, temporal drift and deceptive early evidence.
- One tick for a probe, broadcast, pair link, restore or verification. Stop on verified success. The verifier accepts only the hidden target and only proposals already in the evidence pool.
- A noisy public cue identifies the generating family with probability 0.8. Controllers have no hidden target or family access; cue-based policies are fitted on training only.
- Shared topology changes probe behavior through modeled copying. Pair coupling can combine two observed shares. Restore rolls back the communication topology; evidence, costs and rejected answers persist.
- Common seed-paired worlds for every arm; 384 train, 288 dev, 576 confirmation roots; disjoint integer seed ranges. Confirmation shares the generator families, so this is seed holdout, not structural OOD.
- Single, independent, broadcast, fixed AMS, adaptive heuristic, train-evolved schedule, train-fitted cue-to-schedule table, and hindsight optimum over the ten registered schedules (including one evolved schedule). The oracle is restricted to that finite protocol class, not an optimal sequential POMDP policy.
- Primary endpoint: exact verified success. Secondary: actual operation count and same-wrong-answer pair rate among agents with observed candidate proposals; denominator varies by arm.
- Evolution searches schedule mutations on training only. The learned controller is a small categorical lookup policy, not a trained neural LDT.
- The central verifier and candidate ranking have global visibility. The synthetic copying, XOR clues, cue accuracy and operation prices are design assumptions. The experiment tests the simulator, not the empirical effect size of AMS on language models.

## Initial execution

Executed the same pure JavaScript core used by the CLI, with 50,304 passing assertions (including deterministic replay, budget, soundness, coverage, and three fixtures). This is a first pilot, not a preregistered independent replication. The complete protocol and test are frozen in the branch; future variants need fresh confirmation seeds.

| Arm | Train (384) | Dev (288) | Confirm (576) | Confirm mean ticks |
|---|---:|---:|---:|---:|
| Single | 272 | 199 | 406 | 6.418 |
| Independent | 191 | 150 | 285 | 7.109 |
| Broadcast | 130 | 102 | 216 | 7.731 |
| Fixed AMS | 203 | 157 | 295 | 7.229 |
| Heuristic | 302 | 240 | 477 | 6.821 |
| Learned | 341 | 259 | 505 | 6.248 |
| Evolved | 288 | 208 | 431 | 7.505 |
| Protocol oracle | 381 | 286 | 574 | 5.451 |

The learned controller selects fixed AMS for the complementary cue, late verification for the specialist cue, and the single schedule for four other cues. Against fixed AMS, it wins 246 paired confirmation roots and loses 36, for +36.46 percentage points. It is 4.86 points above the hand-coded heuristic and 17.19 above the single reasoner. Treat comparisons as descriptive pending a fresh registered campaign.

| Confirmation family (96 each) | Single | Independent | Broadcast | Fixed AMS | Heuristic | Learned | Evolved |
|---|---:|---:|---:|---:|---:|---:|---:|
| Independent |82|74|52|62|72|84|78|
| Shared trap |85|85|16|71|86|84|76|
| Complementary |24|0|96|96|78|81|11|
| Specialist |29|85|30|31|88|76|92|
| Drift |92|21|11|17|72|88|89|
| Deceptive reward |94|20|11|18|81|92|85|

Broadcast's same-wrong-pair rate is 62.36%; independent's is 26.70%. These rates condition on eligible pairs and the simulated copying rules; they are not LLM measurements.

## DataGoblin handoff

Each line of `train_verified.jsonl` is `ams01-controller-v1` with:
- `input`: public cue and budget (the only controller features).
- `label`: offline hindsight-selected schedule and its actions. This is oracle-supervised imitation data, not on-policy model-generated data.
- `verified`, `work_ticks`, `trajectory`: accepted outcome and step receipts.
- `receipt`: root ID, seed, hidden family and restricted-oracle scope. Keep this metadata and trajectory out of pre-decision controller inputs. The seed regenerates the answer.
- Training only; 381 qualifying rows. Do not export dev/confirm into supervised training.

The audit reconstructs each target independently from the receipt seed, checks that verified proposals were actually observed or derived from matching XOR shares, validates split, schedule prefix, and budget. The audit is narrower than full independent simulator reimplementation.

## Next registered experiment

Freeze new seed ranges; compare a cue-free observation-conditioned controller, randomized cue ablation, longer horizons, multiple operation prices, sensitivity to copying and cue reliability, and structural OOD families. Then add adapters for existing Boolean-world, pointer-chase, BPD nullspace, Lean and Storyworld environments. Use local Inky Mini for any LLM rollouts and charge input/output tokens and verifier calls separately. The present implementation uses zero model calls, and contains no LDT or Inky integration.
