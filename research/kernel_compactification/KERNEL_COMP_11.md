# KERNEL-COMP-11: executable Lean-backed verifier economics

Offline bounded subset-sum research. Three finite task populations (n=8,10,12; 1024 each), six matched roots, 64/256 gold label caps and three audit methods. All tasks and policy decisions are synthetic and mathematical. No real security or network operations.

## Task and exact reference

Generate ordered positive weights (5..100) and target between 1 and sum-1. Deduplicate by sorted multiset and target within each population. Incumbent uses beam width 4 and tolerance 2; candidate width 16, reverse order, tolerance 1. Cheap teacher uses width 32, tolerance 1; premium uses width 64, descending weights and exact match. These are deterministic algorithmic surrogates, not real LLMs. Both policies may err. Exact dynamic programming computes provisional binary labels. The independent Lean definition uses recursive inclusion/exclusion on the weight list. Each claimed label is an equality proved by kernel-checked `by decide`; no native_decide, sorry or external solver. A certificate is qualified only after proof replay succeeds. No universal theorem proving the DP implementation correct is claimed.

Population evaluation labels and audit labels are independently replayed in Lean. The finite populations are fully enumerated; disagreement masses are known exactly from the public policies. Audits sample with replacement uniformly within direction; repeated tasks are allowed as independent draws from a fixed finite population. The selectors access only observed labels after selecting an item. Confidence sequences are conditional on this fixed population and sampling model. This is not prospective real-world transfer.

## Audit and cost

The gain is normalized as half the difference in classification error rates. Use direct exact beneficial labels or target-domain residual correction (KC10) of the deterministic teacher prediction. Two direct gold rates and six residual/response rates use beta-mixture anytime confidence sequences (alpha/8 each). Intersect intervals and stop on positive lower gain or negative upper gain. The 95% statement is per fixed arm and population under independent sampling with replacement, not jointly across all roots. Numeric bounds are not formally verified in Lean; Lean verifies the mathematical labels. Heuristic query allocation uses illustrative planning prices gold 30, cheap 1, premium 3 and a maximum 1024 noisy queries. These prices are not measured CPU costs.

## Provisional measured task and certificate counts

| Weights | Incumbent errors | Candidate errors | Disagreement D+/D- | Cheap/premium teacher errors on disagreement |
|---:|---:|---:|---:|---:|
| 8 | 419 | 296 | 143/226 | 110/0 |
| 10 | 382 | 220 | 107/255 | 70/0 |
| 12 | 355 | 162 | 81/232 | 45/0 |

| Weights | Gold cap | Arm | Correct /6 | Mean gold | Mean noisy | Teacher-tightened certificates |
|---:|---:|---|---:|---:|---:|---:|
| 8 | 64 | gold | 0 | 64.0 | 0.0 | 0 |
| 8 | 64 | cheap | 0 | 64.0 | 1024.0 | 0 |
| 8 | 64 | premium | 0 | 64.0 | 1024.0 | 0 |
| 8 | 256 | gold | 4 | 218.7 | 0.0 | 0 |
| 8 | 256 | cheap | 4 | 216.0 | 642.7 | 0 |
| 8 | 256 | premium | 6 | 176.0 | 576.0 | 6 |
| 10 | 64 | gold | 0 | 64.0 | 0.0 | 0 |
| 10 | 64 | cheap | 1 | 61.3 | 874.7 | 0 |
| 10 | 64 | premium | 0 | 64.0 | 1024.0 | 0 |
| 10 | 256 | gold | 6 | 114.7 | 0.0 | 0 |
| 10 | 256 | cheap | 6 | 85.3 | 194.7 | 0 |
| 10 | 256 | premium | 6 | 114.7 | 357.3 | 2 |
| 12 | 64 | gold | 5 | 45.3 | 0.0 | 0 |
| 12 | 64 | cheap | 6 | 45.3 | 144.0 | 0 |
| 12 | 64 | premium | 6 | 42.7 | 93.3 | 0 |
| 12 | 256 | gold | 6 | 48.0 | 0.0 | 0 |
| 12 | 256 | cheap | 6 | 45.3 | 144.0 | 0 |
| 12 | 256 | premium | 6 | 42.7 | 93.3 | 0 |

## Reproduction and actual CPU time

```sh
node research/kernel_compactification/kernel_comp_11.mjs /tmp/kc11.json /tmp/kc11-full.json
node research/kernel_compactification/compare_json.mjs /tmp/kc11.json research/kernel_compactification/summary_11.json
node research/kernel_compactification/kc11_cpu.mjs /tmp/kc11-full.json /tmp/kc11-cpu.json
python3 research/kernel_compactification/kc11_lean_replay.py /tmp/kc11-full.json "$(command -v lean)" /tmp/kc11-lean.json
```

Lean 4.19.0 pinned in CI. Replay checks all 3072 finite population labels and each cell's unique gold propositions, in batches of at most 128. CPU time is child user+system time (includes Lean startup, elaboration and kernel checking). Each cell reports the cache-aware proof cost and total requested gold calls; amortization is shared across roots within that cell, not per-run cache-free timing. JS replay separately measures DP and actual beam prediction calls, including result checks, with warm-up and repeats. This does not include policy inference, selection/planning, Lean installation, data generation or collection. The exact DP is an important practical baseline for this easy bounded family. A low gold count need not imply lower CPU use. CI timing artifacts are machine-dependent and deliberately excluded from deterministic summary comparison. No real teacher API or harder mathlib proof benchmark is implied.

The JS pilot is provisional until Lean replay succeeds. No Lean executable was available in the authoring runtime, so the actual proof replay and timing job is delegated to repository CI.
