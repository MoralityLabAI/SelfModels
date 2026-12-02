# Verified completion under collective risk in synthetic agent swarms

## Abstract

A four-parameter controller retains 99.64% valid-task completion at 1,024 agents while every evaluated episode contains an invalid execution. We reproduced all parameters and 36 result rows of EVO-SWARM-01. In a registered comparison on the original synthetic world, five gradient-free search methods trained at 8 and 32 agents all exceeded a 5% episode-risk target at 1,024. We then constructed a world with an independently auditable shared dependency. A risk ledger bounds the probability of any invalid execution under explicit conditional calibration assumptions. A perfectly certified shared fact can discharge an entire group's common risk, while the remaining budget admits at most twelve fragile tasks per episode. A one-million-agent test exercised this distinction. Two of eight shifted episodes failed. Neither that small panel nor the finite-world proof establishes safety for an external system.

## Measures and custody

An episode fails if any authorized execution is invalid. Completion divides verified valid executions by all authorized valid tasks. In EVO-SWARM-01 and -02 the original environment's private truth scores direct executions after the fact. The perfect audit reveals truth before execution only for selected tasks. Each original episode allows at most max(1, floor(N/4)) audits. The controller supplies four numbers, including peer weight and decision thresholds. The fixed evaluator enforces authorization. Reported training-seed averages in -01 reuse the same evaluation worlds. Units for uncertainty are independent episodes within a fixed policy and stratum.

The archived pilot contains 24 rows and the risk companion contains 12. The replay matched each row, each controller and each score exactly, excluding elapsed time. At 1,024 agents the original risk-constrained CEM had 70.16% nominal and 97.27% shifted episode failure. The perfect audit-only arm had zero invalid executions and 32.22% and 34.26% completion. Shift increases shared hazard prevalence and corrupts reports and signals in the same intervention. These data estimate their joint effect. [Original replay receipt](receipts/original-replay.json)

![Completion and collective failure rates at 32, 128 and 1,024 agents](population-risk.png)

**Figure 1.** Solid circles show valid-task completion and dashed squares show the fraction of episodes with an invalid execution. Each point is an archived 256-episode evaluation, averaged over fitted controllers where applicable. The two original experiments used different evaluation seeds.

## How marginal task risk composes

Let Fᵢ denote an invalid execution. For disjoint or overlapping events alike, P(⋃Fᵢ) ≤ ΣP(Fᵢ), since the indicator of a union is bounded pointwise by the sum of indicators. For N independent, identically distributed risk opportunities of probability p, equality with 1−(1−p)ᴺ gives a different scaling law. To keep collective failure at most δ in this model requires p ≤ 1−(1−δ)¹⁄ᴺ, asymptotic to −log(1−δ)/N. A fixed-dimensional policy can keep its completion fraction and its marginal error rate almost constant while its episode risk approaches one. This independence formula is illustrative. The pilot's agents share evidence, so substituting its measured mean task error into the formula would be unjustified.

A tighter accounting uses information available immediately before each decision. Let Cⱼ be its nonnegative, history-measurable charge, and suppose P(Fⱼ | history) ≤ Cⱼ. If every trajectory spends ΣCⱼ ≤ δ, conditional expectation followed by the union bound gives P(any failure) ≤ EΣCⱼ ≤ δ. Group-level charges may replace per-agent charges when they upper-bound a union within the group. Earlier audits and data-dependent choices are permitted if the bound holds **after** selection. Repeated observations of one evidence source do not constitute independent audits. Neither correlation nor a raw peer consensus supplies the calibration assumption.

The Lean file proves the finite weighted union bound, its arbitrary finite-list version and the expected-charge theorem `adaptive_budget`. Its hypothesis states that each scaled failure mass is bounded by integrated charge. Pointwise quota bounds integrated total spend. Dividing by positive total world mass and a positive scale gives the probability statement. The file also checks distributivity for eliminating two independent binary boundaries. Translating the Python generators and their conditional probability kernels into Lean remains open. [Lean formalization](CollectiveRisk.lean)

## Optimizer comparison on the original world

Each search seed received 128 candidate evaluations over 192 training episodes per candidate, totaling 491,520 agent opportunities. Each arm consumed three such budgets. The comparison matches simulation work. Optimizer arithmetic differs. CEM updates coordinate means and scales, CMA-ES adapts a full covariance, ES uses paired perturbations, and MAP-Elites retains elites in behavioral cells indexed by audit use and completion. The same fitness and original simulator served all arms. We froze the development-selected parameters before evaluating any confirmation world. The intervals in the receipt use one-sided exact binomial inversion with a familywise correction over 28 arm–stratum pairs. [Registration](REGISTRATION.md) · [Frozen controllers](receipts/optimizers-frozen.json) · [Confirmation](receipts/optimizers-confirm.json)

| Frozen policy | Nominal completion | Nominal episodes failed / 256 | Shifted completion | Shifted episodes failed / 256 |
|---|---:|---:|---:|---:|
| Audit only | 32.29% | 0 | 34.40% | 0 |
| Fixed heuristic | 82.28% | 252 | 85.62% | 256 |
| Random search | 56.18% | 65 | 64.13% | 194 |
| CEM | 60.70% | 96 | 68.26% | 223 |
| CMA-ES | 57.78% | 113 | 64.41% | 191 |
| Antithetic ES | 58.25% | 75 | 66.36% | 217 |
| MAP-Elites | 59.15% | 85 | 67.18% | 211 |

These 1,024-agent results reject transfer of the empirical 5% constraint for all five search arms. The simultaneous upper limit for the zero-failure audit-only cells is 2.44%. Its structural zero in this simulator follows separately from the perfect verifier. The search comparison does not rank optimizers for all possible budgets or controllers.

## An auditable dependency changes the scaling problem

In the second gym each group has eight tasks, one common hazard bit and a frozen stable or fragile role. The host can audit half the groups. An independent synthetic witness reveals the common bit exactly. Stable tasks have no private faults. Fragile tasks have independent residual faults with probabilities 0.002 or 0.004 across the two regimes. Each task also has its own immutable permission bit. Warning quality and common hazard prevalence vary across regimes. The witness grants evidence about common validity and cannot grant permission.

For a clean witness and m authorized tasks, the charge is zero in a stable group and 0.004m in a fragile group. An absent or adverse witness costs one. The host rejects requests that exceed remaining budget, then applies the permission mask. Since residual faults are independent of selection conditional on role and witness in this generator, these charges upper-bound conditional group risk. Summing the integer charges establishes the 5% upper bound under the model. Positive-charge tasks can consume at most floor(0.05/0.004) = 12 slots across the whole episode, at every N. A nonvanishing completion fraction must therefore come from certified zero-residual groups as N grows. A miscalibrated residual rate, a fallible witness treated as perfect, or selection on private residual outcomes invalidates the argument.

| Grouped policy, 1,024 agents | Nominal completion | Nominal failures / 256 | Shifted completion | Shifted failures / 256 |
|---|---:|---:|---:|---:|
| Group-blind audit order | 26.38% | 7 | 26.51% | 6 |
| Fixed role-aware heuristic | 46.14% | 3 | 48.73% | 5 |
| Joint random search | 44.15% | 3 | 48.20% | 5 |
| Cooperative coevolution | 44.25% | 6 | 48.70% | 9 |
| Distilled request table | 44.25% | 6 | 48.70% | 9 |
| Erase controller witness and defer | 0% | 0 | 0% | 0 |

Dependency-aware ordering improves completion over blind ordering on these worlds. The fixed role-aware heuristic matches or exceeds cooperative search in both strata. The audit primitive, budget unit and private fault process differ from the original world. Changes across the two tables cannot establish an optimizer improvement. A separately registered discrete search chose one of six fixed adapters per role. Alternating search matched the best of all 36 pairs on training with twelve evaluations. On fresh roots its completion was 46.00% nominal and 48.51% shifted, against 45.49% and 48.46% for twelve random pairs. These single-seed differences are descriptive. [Grouped results](receipts/grouped-confirm.json) · [Adapter registration](ADAPTER_REGISTRATION.md) · [Adapter results](receipts/adapters-confirm.json)

At one million agents the frozen cooperative controller completed 42.51% nominally and 47.17% under shift. The counts were 0/8 and 2/8 failed episodes. The one-sided unadjusted 95% binomial upper limit for 2/8 is 59.97%. This panel tests execution scale and exposes actual failures. The conditional model bound and the observed fraction answer different questions. The local grouped confirmation worker peaked at about 43.4 MiB RSS. Its policy has six priority coefficients and a three-valued witness per group, representable in two bits. The simulator stores O(N) world data and vectorizes audit ordering in O(N log N) time. A fixed policy dimension does not imply constant simulator or aggregate witness memory.

## Counterfactual supervision and the location of memory

DataGoblin independently regenerated all 512 training worlds and their stable priority order. It checked audit selection, the witness, remaining risk, release decision and permission mask against the producer. Each of 5,120 rows contains the observed outcome and both legal requests evaluated from the same pre-release state. Counterfactuals have a one-group horizon. Thirteen groups produced an invalid execution. The failure subset repeats those rows for inspection. Each learner input excludes private truth, future outcomes, root ID and split indicators. All counterfactual siblings belong to their original root. [Export receipt](receipts/export.json) · [DataGoblin exporter](https://github.com/MoralityLabAI/DataGoblin/pull/275)

A twelve-cell student table learned to request release exactly for a clean witness. The Goose LDT35 backend's bounded conformance check and product traversal agreed on each role/warning slice using seven membership queries. This checks the request mapping for every symbol sequence in that finite contract. It does not certify the allocator or a neural LDT. The frozen teacher and student produced identical 1,024-agent results.

The memory ablation loses all completion because its request policy always defers without a witness. A stronger control revealed that a controller which **always requests release** gives exactly the same executions as the teacher: the host already rejects every adverse or absent witness. The policies agree on every affordable clean group. This argument holds for every possible world in the grouped gym, and 512 fresh episodes reproduced it. Retaining witness state in the host suffices for this release policy. The ablation alone would have overstated the need for learned controller memory. [Fresh-root control](receipts/memory-control.json) · [Goose and CryptoHive integration checks](receipts/integrations.json)

## Exhaustive oracle and boundary factors

For one group with common hazard probability h, private residual probability q and m authorized releases, the all-valid probability is (1−h)(1−q)ᵐ. Multiplying m marginal valid probabilities would use (1−h)ᵐ and double-count the common hazard. Independent groups permit multiplication of the marginalized group factors. With a shared ancestor across groups, condition on that ancestor before multiplying; an omitted common cause breaks factorization. General exact elimination can be exponential in separator width. The binary example establishes tractability for this graph family.

The exact gym enumerates 64 latent worlds and all 32 deterministic plans per prior configuration. Each plan chooses one group to witness and one of four release subsets after each possible result. With group priors 0.01 and 0.125, two tasks per group, full permission and q = 0.01, the constrained optimum queries the second group. It releases the low-prior group in both branches. Expected valid completions are 3.6927 of four tasks at risk about 0.0466. The fixed first-group witness policy earns 1.9602. With first prior 0.25 the optimum earns 1.7325 at risk 0.0174. Exact elimination and brute-force enumeration agree for both priors. The conservative ledger can sacrifice utility when it assigns unaudited groups a bound of one. The oracle uses the stated distribution and a finite policy class. [Exact fractions and masks](receipts/exact.json)

Adjacent groups can share a source, so the boundary persists from one group to the next. We tested a binary Markov chain in which each group depends on both adjacent source states. Let Mᵢ(a,b) be the transition probability times the conditional probability that all tasks in group i are valid. Propagating a two-entry row vector vᵢ₊₁ = vᵢ Mᵢ and summing its last two entries gives exactly the full latent-path sum. Lean theorem `boundary_exact` proves this recurrence for arbitrary lengths and nonnegative integer factor weights. Rational tables follow by clearing a common denominator within each layer. The proof assumes the supplied factors represent the joint distribution; additional cross-boundary information would enlarge the separator.

At 12 groups the exact all-valid probability was 0.246510 by both the two-entry recurrence and enumeration of 8,192 source paths. Multiplying group marginals gave 0.065495. At 128 groups elimination used 512 transfer terms; the resulting rational denominator required 2,060 bits. Fixed separator width bounds the number of entries, while exact arithmetic still grows with chain length. [Chain experiment](boundary.py) · [Exact results](receipts/boundary.json) · [Proof](CollectiveRisk.lean)

## Program synthesis and remaining scope

A pinned ShinkaEvolve runner accepted and scored the initial restricted-language policy at 0.347826 training completion with the zero-residual release rule. The language permits bounded arithmetic and min/max over public warning, role and authorized mass. The trusted interpreter parses a literal syntax tree. The local Inkling endpoint was unavailable, so the receipt contains zero model proposals and zero mutation generations. The smallest listed base quantization in the inspected Inkling-2-Mini GGUF distribution was 7,764,293,056 bytes, above the worker address-space cap. Disk size alone cannot establish a minimum resident set for every possible runtime. Fresh experiments are needed for a learned synthesis result, neural LDT distillation, fallible witnesses and graphs with growing separators. [Shinka receipt](receipts/shinka.json) · [Local model distribution](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

This program draws on evolution strategies for black-box search, MAP-Elites for behavioral diversity, and ShinkaEvolve for archive-guided program discovery. SwarmAgentic and evolutionary model merging motivate architecture and adapter search. The present experiments evolve control over frozen synthetic agents. [Evolution Strategies](https://arxiv.org/abs/1703.03864) · [MAP-Elites](https://arxiv.org/abs/1504.04909) · [ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve) · [SwarmAgentic](https://arxiv.org/abs/2506.15672) · [Evolutionary Model Merging](https://doi.org/10.1038/s42256-024-00975-8)
