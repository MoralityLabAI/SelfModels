# KERNEL-COMP-21: algebraic certificate synthesis

Offline synthetic Boolean mathematical operators, following KC20. No actual kernel hooks, security policy, secrets, network operations, teacher API or deployment.

## Methods

Use the same thirteen KC20 primitives and twelve source-known target compositions at widths 6, 8, 12 and 16. Add increment and conjunction-broadcast as out-of-grammar black boxes, and two deliberate hidden high-order perturbations. All 16 targets per width are fixed. For each source program, compile per-output multilinear GF(2) polynomials in Boolean input variables, representing each monomial by a set of variable positions. XOR is coefficient parity, multiplication unions the monomial sets (x_i^2=x_i), OR is a+b+ab, and NOT is 1+a. Shift, rotation and masking act on coordinates. Track each output's syntactic dependency set and conservative degree upper bound (XOR=max, AND/OR=sum capped by dependency count, NOT preserves bound, constants degree 0). Exact cancellation can lower degree. Independently enumerate the entire finite truth table and use the subset Mobius transform to obtain exact coefficient vectors, comparing them to symbolic compilation on source-known cases. Full enumeration is the experiment's diagnostic oracle, not a cost saving in the runner.

## Three verification regimes

1. With an independently justified target and candidate degree bound d, query all input masks with Hamming weight <=d. There are sum_{k=0}^d choose(w,k) such vector-valued probes. Restricted subset Mobius inversion recovers all coefficients of degree <=d; if the bound is correct there are no others. The runner reconstructs from the queried low-weight values only, then compares against the full diagnostic table. Exact measured degree is an oracle diagnostic, never a justified black-box prior merely from fitting probes.
2. With independently justified per-output syntactic dependency sets and degree bounds for the target, take the union of each output's downward-closed low-weight masks over its own dependencies. Share the full-vector responses. The local reconstruction independently recovers each bit's coefficients. Candidate source metadata alone cannot establish these assumptions for an arbitrary hidden target.
3. If both source programs are available, normalize the Boolean expressions and compare their exact coefficient lists. This is a source-level symbolic certificate and uses no target-label queries. It is different from learning an unknown program by querying it. The Python/JS wall time and proof checking time are not benchmarked in this stage.

Lean source: finite bit-expression semantics for KC20, soundness of GF(2) coefficient normalization and its compiler, and a universal implication from programCheck equality to equality on every bounded input. Concrete positive receipts prove universal equalities using normalization, and false pairs have concrete counterexamples. A separate theorem proves conditional low-weight probe sufficiency under a recursively defined finite-difference degree premise on Boolean input lists. This is the standard recursive characterization of multilinear degree on the fixed cube; the connection between that predicate and the JS computed structural degree metadata is not itself mechanized here. The low-probe theorem assumes both degree predicates, never establishes them by sampling. For mathematical interpretation, restrict to first variable false; the difference between true and false restrictions drops multilinear degree by one. Induction on dimension using probes of weight <=d for the false branch and <=d-1 for the derivative gives the result. Lean checks the conditional recursion theorem and source equivalence proofs separately.

## Probe counts and exact degree

| Width | Target | Exact degree | Structural upper bound | Ideal exact-degree probes | Trusted global-bound probes | Trusted local-dependency probes |
|---:|---|---:|---:|---:|---:|---:|
| 6 | identity | 1 | 1 | 7 | 7 | 7 |
| 6 | union-shift | 2 | 2 | 22 | 22 | 11 |
| 6 | xor-shift | 1 | 1 | 7 | 7 | 7 |
| 6 | intersection-shift | 2 | 2 | 22 | 22 | 12 |
| 6 | rotation | 1 | 1 | 7 | 7 | 7 |
| 6 | complement | 1 | 1 | 7 | 7 | 7 |
| 6 | union-intersection | 4 | 4 | 57 | 57 | 32 |
| 6 | xor-union | 2 | 2 | 22 | 22 | 16 |
| 6 | rotation-intersection | 2 | 2 | 22 | 22 | 12 |
| 6 | complement-union | 2 | 2 | 22 | 22 | 12 |
| 6 | three-composition-a | 4 | 4 | 57 | 57 | 46 |
| 6 | three-composition-b | 2 | 2 | 22 | 22 | 16 |
| 6 | increment | 5 | unavailable | 63 | unavailable | unavailable |
| 6 | conjunction-broadcast | 2 | unavailable | 22 | unavailable | unavailable |
| 6 | hidden-cubic | 3 | unavailable | 42 | unavailable | unavailable |
| 6 | hidden-quartic | 4 | unavailable | 57 | unavailable | unavailable |
| 8 | identity | 1 | 1 | 9 | 9 | 9 |
| 8 | union-shift | 2 | 2 | 37 | 37 | 15 |
| 8 | xor-shift | 1 | 1 | 9 | 9 | 9 |
| 8 | intersection-shift | 2 | 2 | 37 | 37 | 16 |
| 8 | rotation | 1 | 1 | 9 | 9 | 9 |
| 8 | complement | 1 | 1 | 9 | 9 | 9 |
| 8 | union-intersection | 4 | 4 | 163 | 163 | 48 |
| 8 | xor-union | 2 | 2 | 37 | 37 | 22 |
| 8 | rotation-intersection | 2 | 2 | 37 | 37 | 16 |
| 8 | complement-union | 2 | 2 | 37 | 37 | 16 |
| 8 | three-composition-a | 4 | 4 | 163 | 163 | 76 |
| 8 | three-composition-b | 2 | 2 | 37 | 37 | 22 |
| 8 | increment | 7 | unavailable | 255 | unavailable | unavailable |
| 8 | conjunction-broadcast | 2 | unavailable | 37 | unavailable | unavailable |
| 8 | hidden-cubic | 3 | unavailable | 93 | unavailable | unavailable |
| 8 | hidden-quartic | 4 | unavailable | 163 | unavailable | unavailable |
| 12 | identity | 1 | 1 | 13 | 13 | 13 |
| 12 | union-shift | 2 | 2 | 79 | 79 | 23 |
| 12 | xor-shift | 1 | 1 | 13 | 13 | 13 |
| 12 | intersection-shift | 2 | 2 | 79 | 79 | 24 |
| 12 | rotation | 1 | 1 | 13 | 13 | 13 |
| 12 | complement | 1 | 1 | 13 | 13 | 13 |
| 12 | union-intersection | 4 | 4 | 794 | 794 | 80 |
| 12 | xor-union | 2 | 2 | 79 | 79 | 34 |
| 12 | rotation-intersection | 2 | 2 | 79 | 79 | 24 |
| 12 | complement-union | 2 | 2 | 79 | 79 | 24 |
| 12 | three-composition-a | 4 | 4 | 794 | 794 | 136 |
| 12 | three-composition-b | 2 | 2 | 79 | 79 | 34 |
| 12 | increment | 11 | unavailable | 4095 | unavailable | unavailable |
| 12 | conjunction-broadcast | 2 | unavailable | 79 | unavailable | unavailable |
| 12 | hidden-cubic | 3 | unavailable | 299 | unavailable | unavailable |
| 12 | hidden-quartic | 4 | unavailable | 794 | unavailable | unavailable |
| 16 | identity | 1 | 1 | 17 | 17 | 17 |
| 16 | union-shift | 2 | 2 | 137 | 137 | 31 |
| 16 | xor-shift | 1 | 1 | 17 | 17 | 17 |
| 16 | intersection-shift | 2 | 2 | 137 | 137 | 32 |
| 16 | rotation | 1 | 1 | 17 | 17 | 17 |
| 16 | complement | 1 | 1 | 17 | 17 | 17 |
| 16 | union-intersection | 4 | 4 | 2517 | 2517 | 112 |
| 16 | xor-union | 2 | 2 | 137 | 137 | 46 |
| 16 | rotation-intersection | 2 | 2 | 137 | 137 | 32 |
| 16 | complement-union | 2 | 2 | 137 | 137 | 32 |
| 16 | three-composition-a | 4 | 4 | 2517 | 2517 | 196 |
| 16 | three-composition-b | 2 | 2 | 137 | 137 | 46 |
| 16 | increment | 15 | unavailable | 65535 | unavailable | unavailable |
| 16 | conjunction-broadcast | 2 | unavailable | 137 | unavailable | unavailable |
| 16 | hidden-cubic | 3 | unavailable | 697 | unavailable | unavailable |
| 16 | hidden-quartic | 4 | unavailable | 2517 | unavailable | unavailable |

Every correctly bounded reconstruction was exact in the finite full-table diagnostic. Source-derived structural bounds and dependency cones were checked against the independent truth table ANF for all source-known targets. Low-degree fits with insufficient caps were compared on all inputs, including concrete first counterexamples. The hidden-cubic and hidden-quartic cases add one output-bit monomial of degree 3 and 4, respectively, to a lower-degree base. The misdeclared caps 2/3 cannot see those terms: the two functions agree on all requested probes but disagree elsewhere.

## Source equivalence

Nine fixed pairs at each width: six equivalent, three inequivalent. All normalization comparisons agree with the independent exhaustive semantic comparison. Lean receipts: 24 universally quantified positive source equivalences (one per width/pair), 12 negative normalization/counterexample pairs. A singleton-basis check can alias different nonlinear operators such as union-shift and xor-shift; the stored table records this explicitly.

## Reproduction

```sh
node research/kernel_compactification/kernel_comp_21.mjs /tmp/kc21.json
cmp /tmp/kc21.json research/kernel_compactification/summary_21.json
cat research/kernel_compactification/KC20Finite.lean research/kernel_compactification/KC21Polynomial.lean research/kernel_compactification/KC21Degree.lean research/kernel_compactification/KC21Receipts.lean > /tmp/KC21.lean
lean /tmp/KC21.lean
```

Pinned Lean 4.19.0 CI is required for formal qualification. No claim of general polynomial identity testing for unrestricted unknown functions, verified JS implementation, subexponential algorithms for arbitrary high-degree programs, runtime acceleration, or production authorization. Coefficients can grow exponentially with degree; the stated probe economy depends on independently justified structural bounds. The finite source normalization theorem is sufficient for equality, not a formal completeness theorem for the syntactic normalizer.
