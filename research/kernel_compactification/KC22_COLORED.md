# KC22-S: optimal shared probes via periodic variable coloring

For each output, compute the union of the dependency sets of the two source programs. Choose the smallest periodic coloring i mod k that assigns distinct colors to every variable within each such dependency set. Then an assignment of bits to colors lifts to a full input mask. Restrict color assignments to Hamming weight at most the largest degree bound. Because local variables are injectively colored, their admissible monomial evaluations are unchanged from the corresponding independent local assignments. The code nevertheless independently checks full column rank for every dictionary and constructs explicit GF(2) row-isolation witnesses. Greedy removal of redundant rows uses the same exact rank test. This constructive periodic coloring is specific to the local dependency geometry; no optimal graph coloring theorem or general minimal design claim.

The benchmark reuses frozen KC22 source pairs and metadata. 35/35 cells reach the dimension lower bound, which establishes minimal probe count for identifying arbitrary coefficients independently in each specified output dictionary. This count is a linear-algebra argument rather than a Lean-formalized dimension theorem. When the dimension bound is not attained, minimality is unknown. Both sources are known and a symbolic equality checker may be cheaper than probing. The colored probes are not general black-box verification without verified structural assumptions.

| Width | Pair | Colors | Greedy rank probes | Colored rank probes | Dimension lower bound |
|---:|---|---:|---:|---:|---:|
| 6 | double-complement | 1 | 2 | 2 | 2 |
| 6 | rotation-square | 1 | 2 | 2 | 2 |
| 6 | union-shift-commute | 4 | 16 | 16 | 16 |
| 6 | union-intersection | 4 | 16 | 16 | 16 |
| 6 | three-composition | 5 | 31 | 31 | 31 |
| 6 | union-vs-xor | 2 | 4 | 4 | 4 |
| 6 | intersection-direction | 3 | 6 | 6 | 6 |
| 8 | double-complement | 1 | 2 | 2 | 2 |
| 8 | rotation-square | 1 | 2 | 2 | 2 |
| 8 | union-shift-commute | 4 | 17 | 16 | 16 |
| 8 | union-intersection | 4 | 17 | 16 | 16 |
| 8 | three-composition | 5 | 34 | 31 | 31 |
| 8 | union-vs-xor | 2 | 4 | 4 | 4 |
| 8 | intersection-direction | 3 | 7 | 6 | 6 |
| 10 | double-complement | 1 | 3 | 2 | 2 |
| 10 | rotation-square | 1 | 3 | 2 | 2 |
| 10 | union-shift-commute | 4 | 19 | 16 | 16 |
| 10 | union-intersection | 4 | 19 | 16 | 16 |
| 10 | three-composition | 5 | 41 | 31 | 31 |
| 10 | union-vs-xor | 2 | 4 | 4 | 4 |
| 10 | intersection-direction | 3 | 7 | 6 | 6 |
| 12 | double-complement | 1 | 3 | 2 | 2 |
| 12 | rotation-square | 1 | 3 | 2 | 2 |
| 12 | union-shift-commute | 4 | 21 | 16 | 16 |
| 12 | union-intersection | 4 | 21 | 16 | 16 |
| 12 | three-composition | 5 | 42 | 31 | 31 |
| 12 | union-vs-xor | 2 | 5 | 4 | 4 |
| 12 | intersection-direction | 3 | 7 | 6 | 6 |
| 16 | double-complement | 1 | 3 | 2 | 2 |
| 16 | rotation-square | 1 | 3 | 2 | 2 |
| 16 | union-shift-commute | 4 | 24 | 16 | 16 |
| 16 | union-intersection | 4 | 24 | 16 | 16 |
| 16 | three-composition | 5 | 49 | 31 | 31 |
| 16 | union-vs-xor | 2 | 6 | 4 | 4 |
| 16 | intersection-direction | 3 | 8 | 6 | 6 |

CI independently reproduces the probe designs and replays the generated isolation/metadata/probe certificates using the KC22 Lean checker. Benchmark timings for this extension are separate from the original greedy design. No timing claim until the CI receipt. Offline mathematical research only.
