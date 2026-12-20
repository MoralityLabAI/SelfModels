# KC27: certified abstraction refinement and universal eventual observation entry

Final numerical experiment. Reuse the frozen KC25 affine fits trained on 32 observations, four seeds in each of six families. Partition the complete 256-state domain into contiguous buckets of widths 256/64/16/4/1. Verify either a symmetric error radius or signed minimum/maximum error for every bucket from every exact transition. Construct the finite nondeterministic relation of every clipped integer successor consistent with these intervals. No extrapolation from sampled errors is used: every calibration requires all 256 reference labels per model, apart from already available observations. Logical metadata counts are 8 bits per symmetric radius or 18 bits per pair of signed endpoints; exclude the learner, code, indexing, checker and computation.

Compute the greatest closed monochromatic region by synchronous elimination, as in KC26. Then compute the least fixed point of universal eventual entry: a state gets label l at depth t+1 when every possible successor already has label l at depth <=t. Closed stable regions begin at depth zero. This is an exact finite-domain abstract interpretation: an assigned label is guaranteed at that depth and all later depths, under all allowed abstract paths. Unassigned states abstain. The signed singleton-bucket abstraction is exactly the known true transition table and must recover the exact oracle. Validate every admitted root against N+1 subsequent true states and check that abstract entry never precedes the exact oracle. The experiment compares earliest safe *mathematical depth*, not inference time. Precomputation can itself answer the observation from the root, at the cost of a complete finite reference scan and fixed-point computation; no savings relative to a known exact simulator are asserted.

| Family | Bucket width | Mode | Certified at depth 256 /1024 | Mean entry depth | Calibration metadata bits |
|---|---:|---|---:|---:|---:|
| fast-interior | 256 | symmetric | 1024 | 1.313 | 8 |
| fast-interior | 256 | signed | 1024 | 1.313 | 18 |
| fast-interior | 64 | symmetric | 1024 | 1.313 | 32 |
| fast-interior | 64 | signed | 1024 | 1.313 | 72 |
| fast-interior | 16 | symmetric | 1024 | 1.313 | 128 |
| fast-interior | 16 | signed | 1024 | 1.313 | 288 |
| fast-interior | 4 | symmetric | 1024 | 1.313 | 512 |
| fast-interior | 4 | signed | 1024 | 1.313 | 1152 |
| fast-interior | 1 | symmetric | 1024 | 1.313 | 2048 |
| fast-interior | 1 | signed | 1024 | 1.313 | 4608 |
| slow-interior | 256 | symmetric | 1024 | 5.686 | 8 |
| slow-interior | 256 | signed | 1024 | 5.512 | 18 |
| slow-interior | 64 | symmetric | 1024 | 5.305 | 32 |
| slow-interior | 64 | signed | 1024 | 5.207 | 72 |
| slow-interior | 16 | symmetric | 1024 | 5.245 | 128 |
| slow-interior | 16 | signed | 1024 | 5.207 | 288 |
| slow-interior | 4 | symmetric | 1024 | 5.234 | 512 |
| slow-interior | 4 | signed | 1024 | 5.207 | 1152 |
| slow-interior | 1 | symmetric | 1024 | 5.223 | 2048 |
| slow-interior | 1 | signed | 1024 | 5.207 | 4608 |
| alternating | 256 | symmetric | 1024 | 1.371 | 8 |
| alternating | 256 | signed | 1024 | 1.371 | 18 |
| alternating | 64 | symmetric | 1024 | 1.371 | 32 |
| alternating | 64 | signed | 1024 | 1.371 | 72 |
| alternating | 16 | symmetric | 1024 | 1.371 | 128 |
| alternating | 16 | signed | 1024 | 1.371 | 288 |
| alternating | 4 | symmetric | 1024 | 1.371 | 512 |
| alternating | 4 | signed | 1024 | 1.371 | 1152 |
| alternating | 1 | symmetric | 1024 | 1.371 | 2048 |
| alternating | 1 | signed | 1024 | 1.371 | 4608 |
| threshold-near | 256 | symmetric | 1024 | 3.289 | 8 |
| threshold-near | 256 | signed | 1024 | 3.289 | 18 |
| threshold-near | 64 | symmetric | 1024 | 3.289 | 32 |
| threshold-near | 64 | signed | 1024 | 3.289 | 72 |
| threshold-near | 16 | symmetric | 1024 | 3.289 | 128 |
| threshold-near | 16 | signed | 1024 | 3.289 | 288 |
| threshold-near | 4 | symmetric | 1024 | 3.289 | 512 |
| threshold-near | 4 | signed | 1024 | 3.289 | 1152 |
| threshold-near | 1 | symmetric | 1024 | 3.289 | 2048 |
| threshold-near | 1 | signed | 1024 | 3.289 | 4608 |
| drifting | 256 | symmetric | 1024 | 72.375 | 8 |
| drifting | 256 | signed | 1024 | 72.375 | 18 |
| drifting | 64 | symmetric | 1024 | 72.375 | 32 |
| drifting | 64 | signed | 1024 | 72.375 | 72 |
| drifting | 16 | symmetric | 1024 | 72.375 | 128 |
| drifting | 16 | signed | 1024 | 72.375 | 288 |
| drifting | 4 | symmetric | 1024 | 72.375 | 512 |
| drifting | 4 | signed | 1024 | 72.375 | 1152 |
| drifting | 1 | symmetric | 1024 | 72.375 | 2048 |
| drifting | 1 | signed | 1024 | 72.375 | 4608 |
| extrapolation-shift | 256 | symmetric | 0 | n/a | 8 |
| extrapolation-shift | 256 | signed | 0 | n/a | 18 |
| extrapolation-shift | 64 | symmetric | 0 | n/a | 32 |
| extrapolation-shift | 64 | signed | 0 | n/a | 72 |
| extrapolation-shift | 16 | symmetric | 0 | n/a | 128 |
| extrapolation-shift | 16 | signed | 1024 | 1.020 | 288 |
| extrapolation-shift | 4 | symmetric | 0 | n/a | 512 |
| extrapolation-shift | 4 | signed | 1024 | 0.996 | 1152 |
| extrapolation-shift | 1 | symmetric | 0 | n/a | 2048 |
| extrapolation-shift | 1 | signed | 1024 | 0.984 | 4608 |

240 fitted-model/abstraction configurations, 54272 admitted root/configuration pairs (repeated across budgets/abstractions), 13947904 future-observation comparisons, zero mismatches. Stronger local error information trades metadata and validation cost for better coverage; a signed interval can represent systematic bias that a symmetric radius cannot. KC27 is a finite mathematical abstraction experiment, not a new LLM, actual kernel policy, or deployment. The general certificate theorem composes KC26 checked invariants with bounded universal preimage entry. The JS algorithm is not itself mechanized.

Reproduce: node research/kernel_compactification/kernel_comp_27.mjs /tmp/kc27.json; cmp /tmp/kc27.json research/kernel_compactification/summary_27.json. Add --full to export every per-root entry time and label.

## Full-domain concrete receipt

KC27Extrapolation.lean freezes the 32-observation fit at seed 20271, signed error buckets of width 16, checks inclusion of every actual transition in the interval relation, and checks a sequence of preimage certificates with layer sizes 64, 186, 256. The final theorem states that every initial state in 0..255 has bin label 2 after 2 steps and every later actual path, without enumerating histories. This is one representative complete-domain proof, not a formal replay of all 240 configurations. Qualification requires the pinned Lean workflow.
