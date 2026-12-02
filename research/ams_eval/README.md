# AMS-EVAL-01: exact finite-prior organizational planning

This is the final benchmark scaffold of AMS-01 through AMS-04. It is a new finite environment with a known public prior, rather than a direct port of the 32-candidate AMS simulator or a demonstration of real LLM collaboration. The exact benchmark is deliberately small enough for exhaustive CPU planning.

## Run

Node 18+, no dependencies, model calls or accelerator.

```sh
node research/ams_eval/ams_eval.mjs ams-eval-results
node research/ams_eval/audit.mjs ams-eval-results
node research/ams_eval/ams_eval.mjs candidate-results ./research/ams_eval/example_policy.mjs
```

The optional external module must export a synchronous pure function `policy(observation)` returning one legal action string (or "stop"). Use a trusted, stateless policy. The CLI loads the module in the evaluator process; it is not a security sandbox. A policy that keeps state between episodes or exploits enumeration order violates the benchmark contract. Use isolated evaluator processes / sealed held-out catalogues for an adversarial leaderboard. The reference runner detects utility above the exact bound but that check alone cannot exclude all leakage. Public source and case catalogues make this a reproducible diagnostic suite, not a secret leaderboard.

## Public observation and action contract

`schema: ams-eval-public-v1`, `budget`, `tariff`, `state` (spent, cursors, active agents, evidence, rejected candidates, accepted value), `legal_actions`, `prior` (the entire finite catalogue of possible targets, private hint arrays and copying flags), and `consistent_hypotheses` (indices of all hypotheses consistent with observed transitions). No selected hypothesis, family label, case ID or actual target is passed to the policy. The exact oracle receives the same belief state. A catalogue-aware policy can infer the target from the posterior, but verification is legal only for an observed/derived candidate.

Actions: p0/p1/p2 acquire the next private hint; l01/l02/l12 or b activate a pair or broadcast group and derive matching XOR shares; r isolates all agents; v0 through v7 verify an available non-rejected candidate; stop abstains. Each probe, isolation and verification costs 1; link/broadcast costs the tariff. Active links may cause a future candidate hint to copy the leading group candidate; shares are still delivered. Correct verification ends the episode. Invalid action ends with utility -100.

Utility per episode = 100 * verified - 3 * spent. For each scenario evaluate all 16 equiprobable hypotheses. Bellman optimization over public posterior and public state sums child-branch utilities and subtracts action cost times posterior size. Stop yields zero future utility. Cache canonical state and posterior. Search pruning uses a sound bound of 100 per remaining hypothesis. The oracle is exact for this finite catalogue, budget and utility; it is not a hindsight oracle, an arbitrary-world theorem or necessarily an accuracy-maximizing policy. The tiny two-hypothesis fixture compares memoized search to an unpruned recursion.

## Frozen suite

8 families; 12 family/agent-permutation catalogues; three prices for each; 36 scenarios, 576 exhaustive hypothesis-price episodes per policy. Three train families (independent, early complement, specialist); correlated trap dev; delayed and cross pair confirmation; poisoned and asymmetric pair structural. All families were authored before executing this eval, and the family labels are only reporting metadata. "Structural" means held-out generator templates relative to the train export. The catalogue prior is visible during all evals; there is no secret test split. Episodes in a catalogue or tariff pair are correlated, so report exact finite-support aggregates rather than IID confidence intervals.

| Policy | Train /144 | Dev /48 | Confirm /192 | Structural /192 | Confirm utility | Structural utility |
|---|---:|---:|---:|---:|---:|---:|
| Independent |96|48|0|48|-16.500|8.500|
| Broadcast |48|32|48|16|8.750|-8.167|
| Greedy |128|48|32|48|0.417|8.500|
| Depth |112|48|16|123|-8.167|47.563|
| Myopic Bayes |112|48|32|192|0.417|88.000|
| Exact Bayes |128|48|96|192|42.500|91.000|

Exact solver replay equals Bellman value on every scenario; all baselines have utility <= exact. 77,902 memoized planning states, 22,062 runtime assertions passed. On confirm, exact mean spend 2.5; on structural, 3.0. Some delayed/cross cases cannot generate a correct candidate within the budget at high tariffs, and the utility-optimal action is to stop. The paired tariff 1->3 intervention reduces exact confirmation mean utility by 85 (64 hypotheses at each tariff). These toy catalogue probabilities and cost units are design choices. Do not infer model performance from the exact solver.

## Artifacts and scoring

- report.json: per-scenario exact value, policy success/cost/illegal counts, per-split aggregates, paired tariff utility differences.
- public_cases.json: all public priors (no selected root).
- train_expert.jsonl: 144 exact-policy train trajectories, including 16 abstentions with no action; no confirmation/structural trajectory export. Keep receipt index and target separate from input. For action imitation use only observation + action. Terminal stop is represented by absence of additional steps; downstream training should materialize a stop label for unverified stopped episodes if needed.
- audit.mjs independently replays expert receipts, checks legal actions, reconstructs posterior and validates report totals and oracle equality. Full Bellman optimality is validated by the core algorithm and tiny fixture, not a formal proof in Lean.

For LLM eval, render public observation JSON with the action contract, request one action and parse strictly. Charge model tokens/wall time separately from simulated costs. Use local Inky Mini or other approved model endpoints on the operator side. No LLM rollout, neural LDT, DataGoblin ingestion or EvalMath integration performed here.

## Stop condition / extension

The current research arc ends with a runnable reference eval, baseline metrics and expert train-only traces. Future tasks require new holdouts and substantive evidence: fit and evaluate real controller adapters, introduce larger blinded priors and nonuniform weights, compare observation-conditioned policy regret to the exact bound, and test actual token-matched agents. Avoid tuning to these published catalogue instances and then labeling them unseen.
