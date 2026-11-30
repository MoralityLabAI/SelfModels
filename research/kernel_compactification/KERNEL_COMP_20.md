# KERNEL-COMP-20: bounded compositional operator synthesis

Offline synthetic mathematical research. KC19 assumed a correct shift operator family. KC20 searches a bounded instruction library instead. Six/eight-bit masks, thirteen fixed primitive operations, programs of length 0–3. Primitives: orL1, orL2, orR1, xorL1, xorR2, andL1, andR1, shL1, shR2, rotL1, rotL2, invert, evenMask. Evaluate every finite input for each enumerated program and deduplicate by exact truth table. Enumeration is breadth-first by length, with fixed library order, so the first representative is shortest within the enumerated grammar. No claim of global shortest programs or open-world discovery.

## Protocol

Fourteen frozen targets: twelve specified compositions (including identity and length-three targets), and two out-of-library functions (increment, two-bit conjunction broadcast). Determine minimum grammar depth by exhaustive semantic enumeration; special functions must be absent from depth-three library. Compare nested depth limits 1,2,3. Natural probes are attainable truncated subset-sum masks from nondecreasing weights 1..6, length <=4. Other arms can probe every finite mask; many are unattainable as subset-sum supports. Four matched query-order seeds per target/depth/width. Maximum 16 distinct full-vector observations; stop if no candidate or one semantic class remains, or pool exhausts.

- Natural/uniform passive sample without replacement from the corresponding pool.
- Basis-first queries zero and singleton masks then remaining masks in random order. General nonlinear operators are not determined by their singleton images.
- Natural/full active select an unqueried input minimizing sum of squared predicted-output bucket counts, equivalent to minimizing expected surviving version-space size under a uniform prior on semantic classes. Tie break by seeded input order; no access to the target before requesting a label.

Every observation filters the finite bank. At termination choose the first remaining shortest representative. Separate exhaustive verification scans every unqueried mask in increasing order, using previously paid labels for already queried masks. Stop on first counterexample, or certify only after all inputs agree. A singleton is a conditional identification result, not an unconditional certificate. Full finite verification charges exactly 2^w labels for a successful certificate including identification calls; the active method reduces identification effort, not the cost of this unstructured exhaustive audit. Empty version space certifies inconsistency with the enumerated bank only. All counts refer to exact deterministic simulator labels; no actual teacher or proof oracle price is implied. Active planning records candidate-output evaluations, not runtime.

## Results

| Width | Max depth | Programs enumerated | Distinct functions | Natural observation classes | Basis observation classes |
|---:|---:|---:|---:|---:|---:|
| 6 | 1 | 14 | 14 | 14 | 12 |
| 6 | 2 | 183 | 154 | 152 | 100 |
| 6 | 3 | 2380 | 1521 | 1476 | 792 |
| 8 | 1 | 14 | 14 | 14 | 12 |
| 8 | 2 | 183 | 154 | 152 | 100 |
| 8 | 3 | 2380 | 1526 | 1482 | 798 |

| Width | Depth | Arm | Certified in-bank / total | Unique in-bank / total | Mean labels to unique (conditional) | Out-of-bank empty | Out-of-bank counterexample | Out-of-bank false certificates |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 6 | 1 | natural-passive | 24/24 | 24/24 | 1.29 | 25 | 7 | 0 |
| 6 | 1 | uniform-passive | 24/24 | 24/24 | 1.25 | 30 | 2 | 0 |
| 6 | 1 | basis-first | 24/24 | 24/24 | 3.54 | 27 | 5 | 0 |
| 6 | 1 | natural-active | 24/24 | 24/24 | 1.00 | 28 | 4 | 0 |
| 6 | 1 | full-active | 24/24 | 24/24 | 1.00 | 28 | 4 | 0 |
| 6 | 2 | natural-passive | 40/40 | 40/40 | 2.42 | 11 | 5 | 0 |
| 6 | 2 | uniform-passive | 40/40 | 40/40 | 3.48 | 11 | 5 | 0 |
| 6 | 2 | basis-first | 40/40 | 40/40 | 8.15 | 10 | 6 | 0 |
| 6 | 2 | natural-active | 40/40 | 40/40 | 1.70 | 9 | 7 | 0 |
| 6 | 2 | full-active | 40/40 | 40/40 | 1.70 | 10 | 6 | 0 |
| 6 | 3 | natural-passive | 48/48 | 44/48 | 3.91 | 6 | 2 | 0 |
| 6 | 3 | uniform-passive | 48/48 | 48/48 | 4.00 | 6 | 2 | 0 |
| 6 | 3 | basis-first | 48/48 | 46/48 | 8.74 | 7 | 1 | 0 |
| 6 | 3 | natural-active | 48/48 | 44/48 | 2.61 | 8 | 0 | 0 |
| 6 | 3 | full-active | 48/48 | 48/48 | 2.69 | 7 | 1 | 0 |
| 8 | 1 | natural-passive | 24/24 | 24/24 | 1.33 | 24 | 8 | 0 |
| 8 | 1 | uniform-passive | 24/24 | 24/24 | 1.38 | 26 | 6 | 0 |
| 8 | 1 | basis-first | 24/24 | 24/24 | 3.88 | 25 | 7 | 0 |
| 8 | 1 | natural-active | 24/24 | 24/24 | 1.00 | 28 | 4 | 0 |
| 8 | 1 | full-active | 24/24 | 24/24 | 1.00 | 30 | 2 | 0 |
| 8 | 2 | natural-passive | 40/40 | 40/40 | 2.45 | 12 | 4 | 0 |
| 8 | 2 | uniform-passive | 40/40 | 40/40 | 2.92 | 12 | 4 | 0 |
| 8 | 2 | basis-first | 40/40 | 38/40 | 9.00 | 10 | 6 | 0 |
| 8 | 2 | natural-active | 40/40 | 40/40 | 1.60 | 8 | 8 | 0 |
| 8 | 2 | full-active | 40/40 | 40/40 | 1.60 | 9 | 7 | 0 |
| 8 | 3 | natural-passive | 48/48 | 44/48 | 3.50 | 8 | 0 | 0 |
| 8 | 3 | uniform-passive | 48/48 | 48/48 | 3.63 | 8 | 0 | 0 |
| 8 | 3 | basis-first | 47/48 | 43/48 | 10.07 | 7 | 1 | 0 |
| 8 | 3 | natural-active | 48/48 | 44/48 | 2.20 | 8 | 0 | 0 |
| 8 | 3 | full-active | 48/48 | 48/48 | 1.94 | 8 | 0 | 0 |

Total 1680 deterministic target/seed/depth/arm evaluations. Independent Lean source defines the DSL and exhaustive finite checker, proves soundness and completeness of finite checking, and includes 24 distinct positive program-equivalence obligations and 45 distinct counterexample receipts (three concrete equalities/inequality checks each). Positive obligations compare the selected program with the target definition over every bounded input. Negative receipts verify exact candidate and target outputs at a recorded distinguishing input. Lean does not verify JS enumeration completeness, search optimality, deduplication or every training trace. The formal replay and CI status must pass before claiming Lean qualification.

This is bounded synthesis and verification, not an unrestricted program-synthesis or complexity result. The library is a strong prior and the targets were designed from it; out-of-library rejection covers two synthetic special functions and under-depth compositions. Natural probes can alias different semantic functions. The finite exhaustive verifier is deliberately expensive; future work should exploit algebraic structure and compositional proof certificates to avoid full truth-table queries. No kernel, security deployment, sensitive data, real LLM or network operations.

## Reproduce

```sh
node research/kernel_compactification/kernel_comp_20.mjs /tmp/kc20.json
node research/kernel_compactification/kernel_comp_20.mjs /tmp/kc20-full.json --full
node research/kernel_compactification/compare_json.mjs /tmp/kc20.json research/kernel_compactification/summary_20.json
cat research/kernel_compactification/KC20Finite.lean research/kernel_compactification/KC20Receipts.lean > /tmp/KC20.lean
lean /tmp/KC20.lean
```

Committed summary retains aggregate metrics and target metadata; --compact exports candidate programs, first crossings and checkpoint counts, and --full includes every observation. Lean 4.19.0 pinned in CI.
