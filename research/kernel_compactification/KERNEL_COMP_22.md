# KERNEL-COMP-22: checked structural bounds and shared rank certificates

Offline synthetic mathematical operators. KC21's degree-bounded reconstruction required justified degree/dependency metadata. KC22 independently checks each normalized polynomial term against the supplied width, dependency mask and Hamming-weight degree cap in Lean. The polynomial_dependency theorem proves that deleting bits outside the checked dependency mask preserves every output. The checked degree is defined on monomial masks; the separate recursive KC21Degree.HasDegree predicate is not used in this certificate and no equivalence between the two is asserted.

## Rank certificate

For each output bit, define an admissible monomial dictionary as the union of the downward-closed degree/dependency dictionaries for both source programs. On an input mask x, its feature row consists of the evaluations of all admissible monomials. An output polynomial is a linear functional of that feature row over GF(2). Select a shared set of vector-valued probes with full column rank for every output dictionary. An explicit witness for each dictionary monomial lists queried rows whose XOR isolates that coordinate. This proves rank without trusting Gaussian elimination. The Lean checker independently checks each witness against all dictionary terms and checks membership of every witness row in the paid probe set. It additionally checks both programs' normalized terms against their degree and dependency metadata, and checks that the normalized difference is supported on the dictionary and its head does not repeat. For any nonempty such difference, the head-isolation witness would force some observed difference to be nonzero. Thus equality on probes implies equality on all inputs. This is an alternative mechanized algebraic sufficiency theorem, using checked monomial support rather than the recursive finite-difference degree theorem.

The dimension lower bound on the number of shared vector-valued probes is the largest per-output dictionary size: fewer rows cannot have full rank for that dictionary. This is a lower bound for identifying arbitrary polynomials in the stated independent per-output model class, not for checking one specific known equal pair. When the constructed probe count attains this bound, it is minimal for that full-rank requirement. Otherwise the greedy solution is only a sufficient design. The lower-bound counting argument is not formalized in Lean.

## Executed results

Five widths, seven fixed source pairs per width (five equal and two unequal). Construct metadata from instruction dependencies and conservative degree propagation. Independently obtain exact coefficients via complete truth-table Mobius inversion and check all coefficients lie within metadata and dictionaries. Generate three seeded greedy rank designs (stop early at the dimension lower bound), use a candidate pool of local dictionary masks, zero, all ones and 128 random masks, choose inputs with maximum simultaneous rank gain, prune redundant rows and retain the best design. The local dictionary itself provides a sufficient candidate pool. All isolation witnesses are explicitly rechecked, and probe equality matches full truth-table equivalence in all cases. The target and candidate source are known; probe counts are conditional on that source-derived structure, not a claim about arbitrary hidden functions.

| Width | Pair | Degree bound | Global probes | Local probes | Dimension lower bound | Rank probes | Minimal by dimension |
|---:|---|---:|---:|---:|---:|---:|---|
| 6 | double-complement | 1 | 7 | 7 | 2 | 2 | yes |
| 6 | rotation-square | 1 | 7 | 7 | 2 | 2 | yes |
| 6 | union-shift-commute | 4 | 57 | 32 | 16 | 16 | yes |
| 6 | union-intersection | 4 | 57 | 32 | 16 | 16 | yes |
| 6 | three-composition | 4 | 57 | 46 | 31 | 31 | yes |
| 6 | union-vs-xor | 2 | 22 | 12 | 4 | 4 | yes |
| 6 | intersection-direction | 2 | 22 | 12 | 6 | 6 | yes |
| 8 | double-complement | 1 | 9 | 9 | 2 | 2 | yes |
| 8 | rotation-square | 1 | 9 | 9 | 2 | 2 | yes |
| 8 | union-shift-commute | 4 | 163 | 48 | 16 | 17 | no |
| 8 | union-intersection | 4 | 163 | 48 | 16 | 17 | no |
| 8 | three-composition | 4 | 163 | 76 | 31 | 34 | no |
| 8 | union-vs-xor | 2 | 37 | 16 | 4 | 4 | yes |
| 8 | intersection-direction | 2 | 37 | 16 | 6 | 7 | no |
| 10 | double-complement | 1 | 11 | 11 | 2 | 3 | no |
| 10 | rotation-square | 1 | 11 | 11 | 2 | 3 | no |
| 10 | union-shift-commute | 4 | 386 | 64 | 16 | 19 | no |
| 10 | union-intersection | 4 | 386 | 64 | 16 | 19 | no |
| 10 | three-composition | 4 | 386 | 106 | 31 | 41 | no |
| 10 | union-vs-xor | 2 | 56 | 20 | 4 | 4 | yes |
| 10 | intersection-direction | 2 | 56 | 20 | 6 | 7 | no |
| 12 | double-complement | 1 | 13 | 13 | 2 | 3 | no |
| 12 | rotation-square | 1 | 13 | 13 | 2 | 3 | no |
| 12 | union-shift-commute | 4 | 794 | 80 | 16 | 21 | no |
| 12 | union-intersection | 4 | 794 | 80 | 16 | 21 | no |
| 12 | three-composition | 4 | 794 | 136 | 31 | 42 | no |
| 12 | union-vs-xor | 2 | 79 | 24 | 4 | 5 | no |
| 12 | intersection-direction | 2 | 79 | 24 | 6 | 7 | no |
| 16 | double-complement | 1 | 17 | 17 | 2 | 3 | no |
| 16 | rotation-square | 1 | 17 | 17 | 2 | 3 | no |
| 16 | union-shift-commute | 4 | 2517 | 112 | 16 | 24 | no |
| 16 | union-intersection | 4 | 2517 | 112 | 16 | 24 | no |
| 16 | three-composition | 4 | 2517 | 196 | 31 | 49 | no |
| 16 | union-vs-xor | 2 | 137 | 32 | 4 | 6 | no |
| 16 | intersection-direction | 2 | 137 | 32 | 6 | 8 | no |

## Lean CPU benchmark

The separate workflow checks the general theorems, then compares three fixed positive pairs at each width using the same Lean header: exhaustive finite check (widths <=12 only), source normalization, and checked rank probes. The rank arm splits obligations per output bit for memory control, and its source includes witness rows. Counts are logical unique input queries across each pair; the proof checker can repeat computation across output checks. Fresh process per cell, CPU user+system and wall time, generated proof bytes, startup baseline. All other positive cases and negative witness receipts replay outside timing cells. The 16-bit exhaustive Lean arm is omitted deliberately to limit cost; JS full-table diagnostics cover it. No timing claim until CI receipts. Pinned Lean 4.19.0. No arbitrary black-box degree guarantee, real model training or security deployment.

## Reproduce

```sh
node research/kernel_compactification/kernel_comp_22.mjs /tmp/kc22.json
cmp /tmp/kc22.json research/kernel_compactification/summary_22.json
node research/kernel_compactification/kernel_comp_22.mjs /tmp/kc22-full.json --full
python3 research/kernel_compactification/kc22_benchmark.py /tmp/kc22-full.json "$(command -v lean)" /tmp/kc22-cpu.json
```
