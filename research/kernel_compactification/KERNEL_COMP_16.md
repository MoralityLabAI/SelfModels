# KERNEL-COMP-16: exact nonlinear behavioral quotients

KC15's backward cone is sufficient for all permitted finite continuations. KC16 tests whether a nonlinear encoding can identify different cone projections with identical behavior.

## Definition and minimality

For a remaining horizon k, output O(m) is the vector of query bits. The behavioral signature at horizon 0 is O(m); at horizon k+1 it is (O(m), signatures at k of advance(a,m) for all a in A in fixed order). The equivalence relation is equality of these signatures. Induction proves that equality is equivalent to equality of every query answer after every permitted continuation of length <=k. Any exact deterministic horizon-indexed encoding that preserves outputs and transitions must refine this equivalence: equal codes imply equal observable behavior by induction. Thus the number of equivalence classes is the minimum possible state count for the fixed layered finite domain. This is an exact state-count theorem, not a theorem about optimal physical storage, computation, arbitrary horizons, or a learned neural realization.

Lean formalizes cone refinement, behavioral soundness/completeness, the equivalence with bounded continuations, and the encoding-refinement implication. It also proves strictness on attainable supports: [2] and [1,2] have different bit 1 but agree on query 2 both initially and after adding weight 1. Thus cone coordinates need not be minimal among general encodings. The finite cardinality counting argument is stated in this report, not formalized in Lean.

## Executed finite experiment

Seven domains: two exhaustive arbitrary Boolean mask spaces (including unreachable masks), three attainable multiset families (all lists in nondecreasing order up to the stated maximum length from a small alphabet, deduplicated by truncated support), and two sampled KC15-style root populations (24 lists each before deduplication). All masks are truncated at the largest query because nonnegative additions cannot move high bits down. For each horizon 0/1/2/4/6, construct all reachable masks at every depth from the fixed root domain and permitted actions. Backward partition by current output and vector of child classes. Each layer has its own code space; horizon is external/shared state. Exact signature uniqueness and state coverage are checked, and every state is checked against its class output and every transition. Cone projections are verified to refine the behavioral partition. For layers with <=16,384 distinct class pairs, check a distinguishing continuation for every pair; otherwise check 2,048 deterministic sampled pairs (including neighboring classes). Minimality relies on exact recursive signatures and closure, not on sampling those witnesses.

Compare raw cone bits, dictionary-coded distinct cone projections, and minimal behavioral class-ID bits. The shared quotient table stores output bits and child class IDs, using ideal fixed-width fields; this excludes metadata, root encoding map, computation, byte padding, horizon representation, and runtime object overhead. No speed or end-to-end memory improvement is asserted. The encoding is tied to the root set, action alphabet, query set and horizon. A novel state outside the finite layered domain requires a new class computation or a fallback. The arbitrary-mask spaces make no attainability assumption. Sampled populations are not estimates of all reachable supports.

## Results

| Domain | Horizon | Raw cone bits | Distinct cone projections | Behavioral classes | Projection dictionary bits | Quotient ID bits | Shared table bits |
|---|---:|---:|---:|---:|---:|---:|---:|
| all-mask-small | 0 | 2 | 4 | 4 | 2 | 2 | 8 |
| all-mask-small | 1 | 6 | 64 | 25 | 6 | 5 | 158 |
| all-mask-small | 2 | 9 | 512 | 72 | 9 | 7 | 1022 |
| all-mask-small | 4 | 9 | 512 | 72 | 9 | 7 | 1850 |
| all-mask-small | 6 | 9 | 512 | 72 | 9 | 7 | 2132 |
| all-mask-wide | 0 | 3 | 8 | 8 | 3 | 3 | 24 |
| all-mask-wide | 1 | 8 | 256 | 85 | 8 | 7 | 789 |
| all-mask-wide | 2 | 11 | 2048 | 231 | 11 | 8 | 4572 |
| all-mask-wide | 4 | 11 | 2048 | 273 | 11 | 9 | 8018 |
| all-mask-wide | 6 | 11 | 2048 | 273 | 11 | 9 | 9419 |
| attainable-small | 0 | 2 | 4 | 4 | 2 | 2 | 8 |
| attainable-small | 1 | 6 | 39 | 19 | 6 | 5 | 122 |
| attainable-small | 2 | 9 | 72 | 29 | 7 | 5 | 388 |
| attainable-small | 4 | 9 | 72 | 29 | 7 | 5 | 750 |
| attainable-small | 6 | 9 | 72 | 29 | 7 | 5 | 876 |
| attainable-sparse | 0 | 3 | 8 | 8 | 3 | 3 | 24 |
| attainable-sparse | 1 | 7 | 62 | 33 | 6 | 6 | 321 |
| attainable-sparse | 2 | 11 | 121 | 50 | 7 | 6 | 917 |
| attainable-sparse | 4 | 16 | 213 | 77 | 8 | 7 | 2425 |
| attainable-sparse | 6 | 19 | 282 | 95 | 9 | 7 | 4471 |
| attainable-clustered | 0 | 5 | 29 | 29 | 5 | 5 | 145 |
| attainable-clustered | 1 | 8 | 111 | 88 | 7 | 7 | 1915 |
| attainable-clustered | 2 | 11 | 221 | 155 | 8 | 8 | 6400 |
| attainable-clustered | 4 | 17 | 308 | 214 | 9 | 8 | 18360 |
| attainable-clustered | 6 | 23 | 341 | 244 | 9 | 8 | 29604 |
| sampled-clustered | 0 | 16 | 11 | 11 | 4 | 4 | 176 |
| sampled-clustered | 1 | 19 | 11 | 11 | 4 | 4 | 629 |
| sampled-clustered | 2 | 22 | 11 | 11 | 4 | 4 | 887 |
| sampled-clustered | 4 | 28 | 11 | 11 | 4 | 4 | 1012 |
| sampled-clustered | 6 | 34 | 11 | 11 | 4 | 4 | 1044 |
| sampled-sparse-high | 0 | 8 | 9 | 9 | 4 | 4 | 72 |
| sampled-sparse-high | 1 | 32 | 16 | 12 | 4 | 4 | 360 |
| sampled-sparse-high | 2 | 80 | 21 | 13 | 5 | 4 | 875 |
| sampled-sparse-high | 4 | 223 | 24 | 13 | 5 | 4 | 3051 |
| sampled-sparse-high | 6 | 362 | 24 | 13 | 5 | 4 | 7213 |

Repeated across nested horizons: 81984 state-output checks, 134671 state-transition checks, 81984 projection-refinement checks, 141889 distinguishing continuations (125505 exhaustive, 16384 sampled), maximum witness length 6. No observed failure. Counts are deterministic checks, not independent statistical trials.

## Reproduce

```sh
node research/kernel_compactification/kernel_comp_16.mjs /tmp/kc16.json
cmp /tmp/kc16.json research/kernel_compactification/summary_16.json
cat research/kernel_compactification/KC13SubsetSum.lean research/kernel_compactification/KC15Cone.lean research/kernel_compactification/KC16Behavior.lean > /tmp/KC16.lean
lean /tmp/KC16.lean
```

Pinned Lean qualification is required for theorem claims. No real-world security authorization or actual recurrent-model training is part of this experiment.
