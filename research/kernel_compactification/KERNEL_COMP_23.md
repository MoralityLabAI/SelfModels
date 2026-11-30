# KERNEL-COMP-23: compositional certificates through recurrent depth

Offline exact Boolean mathematical operators. KC21 checked source program equivalence by normalized Boolean polynomials. KC22 designed shared rank probes with structural metadata. KC23 separates verification of a reusable transition from verification of its flattened multi-step computation.

## Theorem contract

Let F,G map the bounded w-bit state domain into itself. If F(x)=G(x) for every state in that domain, then their n-fold iterates agree for every natural n. The same argument composes heterogeneous sequences of equivalent domain-preserving operators. Lean proves range preservation of every KC20 instruction and program, composition, iterate preservation/equality, and equivalence between a repeated instruction list and iterated execution. `repeat_checked` derives a universally quantified recurrence equality from one checked KC21 polynomial equality; `blocks_checked` handles lists of independently checked source blocks. The formal certificate uses source normalization, not unverified metadata or an assumed black-box degree. The proof does not infer equivalence from agreement on a single trajectory. If a block changes with time or the state domain is not invariant, the fixed-block certificate must be replaced by an appropriate sequence/domain certificate.

## Executed experiment

Three widths 8/12/16, six fixed equivalent block pairs (affine XOR, union, intersection, union commutation, mixed nonlinear, rotation), depths 1/2/4/8/16/32. Some pairs use a redundant double complement; these controls test reuse, not discovery difficulty. Every input is evaluated on both recurrent paths through all 32 transitions, and all checkpoints have an independent subset Mobius ANF diagnostic. Propagate conservative degree/dependency bounds from source operations on both sides, verify every nonzero true monomial fits both sides' bounds, and compute global degree and local dictionary-union probe counts. Local probe counts are conditional on independently justified dictionaries, use a sufficient downward-closed set, and do not claim optimal rank design. The exact measured degree is an oracle diagnostic. The flattened diagnostic explicitly enumerates all inputs, not a measured speedup. Count repeated equivalent-block certification once; compare hypothetical uncached per-block probes and flattened probes. Source-level equality can be certified without any target-label query if both sources are known. Cached probe counts illustrate how separately justified probe certificates would compose; KC23 Lean directly composes KC21 normalization certificates, not KC22 rank certificates, which are undergoing separate qualification.

13,418,496 full-input step comparisons, 108 width/family/depth checkpoints, no disagreements. 18 corrupted block pairs add a final complement and are independently distinguished at zero.

| Width | Family | Depth | Actual degree | Conservative degree | Actual dependency width | Local flat probes | Cached block probes |
|---:|---|---:|---:|---:|---:|---:|---:|
| 8 | affine-xor | 1 | 1 | 1 | 2 | 9 | 9 |
| 8 | affine-xor | 2 | 1 | 1 | 2 | 9 | 9 |
| 8 | affine-xor | 4 | 1 | 1 | 2 | 9 | 9 |
| 8 | affine-xor | 8 | 1 | 1 | 1 | 9 | 9 |
| 8 | affine-xor | 16 | 1 | 1 | 1 | 9 | 9 |
| 8 | affine-xor | 32 | 1 | 1 | 1 | 9 | 9 |
| 8 | union-expansion | 1 | 2 | 2 | 2 | 16 | 16 |
| 8 | union-expansion | 2 | 3 | 3 | 3 | 28 | 16 |
| 8 | union-expansion | 4 | 5 | 5 | 5 | 80 | 16 |
| 8 | union-expansion | 8 | 8 | 8 | 8 | 256 | 16 |
| 8 | union-expansion | 16 | 8 | 8 | 8 | 256 | 16 |
| 8 | union-expansion | 32 | 8 | 8 | 8 | 256 | 16 |
| 8 | intersection-expansion | 1 | 2 | 2 | 2 | 16 | 16 |
| 8 | intersection-expansion | 2 | 3 | 3 | 3 | 28 | 16 |
| 8 | intersection-expansion | 4 | 5 | 5 | 5 | 80 | 16 |
| 8 | intersection-expansion | 8 | 0 | 8 | 0 | 256 | 16 |
| 8 | intersection-expansion | 16 | 0 | 8 | 0 | 256 | 16 |
| 8 | intersection-expansion | 32 | 0 | 8 | 0 | 256 | 16 |
| 8 | union-commutation | 1 | 4 | 4 | 4 | 48 | 48 |
| 8 | union-commutation | 2 | 7 | 7 | 7 | 192 | 48 |
| 8 | union-commutation | 4 | 8 | 8 | 8 | 256 | 48 |
| 8 | union-commutation | 8 | 8 | 8 | 8 | 256 | 48 |
| 8 | union-commutation | 16 | 8 | 8 | 8 | 256 | 48 |
| 8 | union-commutation | 32 | 8 | 8 | 8 | 256 | 48 |
| 8 | mixed-nonlinear | 1 | 4 | 4 | 5 | 76 | 76 |
| 8 | mixed-nonlinear | 2 | 7 | 8 | 8 | 256 | 76 |
| 8 | mixed-nonlinear | 4 | 8 | 8 | 8 | 256 | 76 |
| 8 | mixed-nonlinear | 8 | 7 | 8 | 8 | 256 | 76 |
| 8 | mixed-nonlinear | 16 | 0 | 8 | 0 | 256 | 76 |
| 8 | mixed-nonlinear | 32 | 0 | 8 | 0 | 256 | 76 |
| 8 | rotation | 1 | 1 | 1 | 1 | 9 | 9 |
| 8 | rotation | 2 | 1 | 1 | 1 | 9 | 9 |
| 8 | rotation | 4 | 1 | 1 | 1 | 9 | 9 |
| 8 | rotation | 8 | 1 | 1 | 1 | 9 | 9 |
| 8 | rotation | 16 | 1 | 1 | 1 | 9 | 9 |
| 8 | rotation | 32 | 1 | 1 | 1 | 9 | 9 |
| 12 | affine-xor | 1 | 1 | 1 | 2 | 13 | 13 |
| 12 | affine-xor | 2 | 1 | 1 | 2 | 13 | 13 |
| 12 | affine-xor | 4 | 1 | 1 | 2 | 13 | 13 |
| 12 | affine-xor | 8 | 1 | 1 | 2 | 13 | 13 |
| 12 | affine-xor | 16 | 1 | 1 | 1 | 13 | 13 |
| 12 | affine-xor | 32 | 1 | 1 | 1 | 13 | 13 |
| 12 | union-expansion | 1 | 2 | 2 | 2 | 24 | 24 |
| 12 | union-expansion | 2 | 3 | 3 | 3 | 44 | 24 |
| 12 | union-expansion | 4 | 5 | 5 | 5 | 144 | 24 |
| 12 | union-expansion | 8 | 9 | 9 | 9 | 1280 | 24 |
| 12 | union-expansion | 16 | 12 | 12 | 12 | 4096 | 24 |
| 12 | union-expansion | 32 | 12 | 12 | 12 | 4096 | 24 |
| 12 | intersection-expansion | 1 | 2 | 2 | 2 | 24 | 24 |
| 12 | intersection-expansion | 2 | 3 | 3 | 3 | 44 | 24 |
| 12 | intersection-expansion | 4 | 5 | 5 | 5 | 144 | 24 |
| 12 | intersection-expansion | 8 | 9 | 9 | 9 | 1280 | 24 |
| 12 | intersection-expansion | 16 | 0 | 12 | 0 | 4096 | 24 |
| 12 | intersection-expansion | 32 | 0 | 12 | 0 | 4096 | 24 |
| 12 | union-commutation | 1 | 4 | 4 | 4 | 80 | 80 |
| 12 | union-commutation | 2 | 7 | 7 | 7 | 448 | 80 |
| 12 | union-commutation | 4 | 12 | 12 | 12 | 4096 | 80 |
| 12 | union-commutation | 8 | 12 | 12 | 12 | 4096 | 80 |
| 12 | union-commutation | 16 | 12 | 12 | 12 | 4096 | 80 |
| 12 | union-commutation | 32 | 12 | 12 | 12 | 4096 | 80 |
| 12 | mixed-nonlinear | 1 | 4 | 4 | 5 | 136 | 136 |
| 12 | mixed-nonlinear | 2 | 8 | 9 | 9 | 1280 | 136 |
| 12 | mixed-nonlinear | 4 | 12 | 12 | 12 | 4096 | 136 |
| 12 | mixed-nonlinear | 8 | 12 | 12 | 12 | 4096 | 136 |
| 12 | mixed-nonlinear | 16 | 12 | 12 | 12 | 4096 | 136 |
| 12 | mixed-nonlinear | 32 | 12 | 12 | 12 | 4096 | 136 |
| 12 | rotation | 1 | 1 | 1 | 1 | 13 | 13 |
| 12 | rotation | 2 | 1 | 1 | 1 | 13 | 13 |
| 12 | rotation | 4 | 1 | 1 | 1 | 13 | 13 |
| 12 | rotation | 8 | 1 | 1 | 1 | 13 | 13 |
| 12 | rotation | 16 | 1 | 1 | 1 | 13 | 13 |
| 12 | rotation | 32 | 1 | 1 | 1 | 13 | 13 |
| 16 | affine-xor | 1 | 1 | 1 | 2 | 17 | 17 |
| 16 | affine-xor | 2 | 1 | 1 | 2 | 17 | 17 |
| 16 | affine-xor | 4 | 1 | 1 | 2 | 17 | 17 |
| 16 | affine-xor | 8 | 1 | 1 | 2 | 17 | 17 |
| 16 | affine-xor | 16 | 1 | 1 | 1 | 17 | 17 |
| 16 | affine-xor | 32 | 1 | 1 | 1 | 17 | 17 |
| 16 | union-expansion | 1 | 2 | 2 | 2 | 32 | 32 |
| 16 | union-expansion | 2 | 3 | 3 | 3 | 60 | 32 |
| 16 | union-expansion | 4 | 5 | 5 | 5 | 208 | 32 |
| 16 | union-expansion | 8 | 9 | 9 | 9 | 2304 | 32 |
| 16 | union-expansion | 16 | 16 | 16 | 16 | 65536 | 32 |
| 16 | union-expansion | 32 | 16 | 16 | 16 | 65536 | 32 |
| 16 | intersection-expansion | 1 | 2 | 2 | 2 | 32 | 32 |
| 16 | intersection-expansion | 2 | 3 | 3 | 3 | 60 | 32 |
| 16 | intersection-expansion | 4 | 5 | 5 | 5 | 208 | 32 |
| 16 | intersection-expansion | 8 | 9 | 9 | 9 | 2304 | 32 |
| 16 | intersection-expansion | 16 | 0 | 16 | 0 | 65536 | 32 |
| 16 | intersection-expansion | 32 | 0 | 16 | 0 | 65536 | 32 |
| 16 | union-commutation | 1 | 4 | 4 | 4 | 112 | 112 |
| 16 | union-commutation | 2 | 7 | 7 | 7 | 704 | 112 |
| 16 | union-commutation | 4 | 13 | 13 | 13 | 20480 | 112 |
| 16 | union-commutation | 8 | 16 | 16 | 16 | 65536 | 112 |
| 16 | union-commutation | 16 | 16 | 16 | 16 | 65536 | 112 |
| 16 | union-commutation | 32 | 16 | 16 | 16 | 65536 | 112 |
| 16 | mixed-nonlinear | 1 | 4 | 4 | 5 | 196 | 196 |
| 16 | mixed-nonlinear | 2 | 8 | 9 | 9 | 2304 | 196 |
| 16 | mixed-nonlinear | 4 | 16 | 16 | 16 | 65536 | 196 |
| 16 | mixed-nonlinear | 8 | 16 | 16 | 16 | 65536 | 196 |
| 16 | mixed-nonlinear | 16 | 16 | 16 | 16 | 65536 | 196 |
| 16 | mixed-nonlinear | 32 | 16 | 16 | 16 | 65536 | 196 |
| 16 | rotation | 1 | 1 | 1 | 1 | 17 | 17 |
| 16 | rotation | 2 | 1 | 1 | 1 | 17 | 17 |
| 16 | rotation | 4 | 1 | 1 | 1 | 17 | 17 |
| 16 | rotation | 8 | 1 | 1 | 1 | 17 | 17 |
| 16 | rotation | 16 | 1 | 1 | 1 | 17 | 17 |
| 16 | rotation | 32 | 1 | 1 | 1 | 17 | 17 |

## CPU benchmark and proof replay

Pinned Lean 4.19.0 verifies 18 positive universally quantified recurrent equalities (all n) and 18 negative block counterexamples. A separate benchmark times universal equivalence claims for the same source pairs and same recurrent depth using: flattened finite verification, flattened polynomial normalization, or one block normalization followed by the general recurrence theorem. All three generate the same conclusion. To bound cost, exhaustive comparison is only run at width 8 and depths 1/4/16; flat normalization only at depths 1/2 and width-8 depth4. Compositional checks span widths 8/12/16 and depths 1/2/4/16/32. Fresh process, shared header, user+system child CPU, wall time, source bytes; startup included. A prior qualified run timed out after 180 seconds during flattened normalization. Subsequent runs retain timed-out cells as explicitly censored measurements, and continue to the remaining arms; they are not successful proof receipts. Other Lean errors remain fatal. The timed compositional arm checks a block once per theorem, rather than sharing a compiled theorem across separate processes; the universal qualification receipt already covers all repetition counts within one theorem.

## Reproduce

```sh
node research/kernel_compactification/kernel_comp_23.mjs /tmp/kc23.json
cmp /tmp/kc23.json research/kernel_compactification/summary_23.json
cat research/kernel_compactification/KC20Finite.lean research/kernel_compactification/KC21Polynomial.lean research/kernel_compactification/KC23Recurrent.lean research/kernel_compactification/KC23Receipts.lean > /tmp/KC23.lean
lean /tmp/KC23.lean
python3 research/kernel_compactification/kc23_benchmark.py /tmp/kc23.json "$(command -v lean)" /tmp/kc23-cpu.json
```

No real LLM, hidden-system audit, kernel hook, security deployment, credentials or external network operations. This is exact finite mathematical composition; recurrent neural approximations require separate error and domain contracts.
