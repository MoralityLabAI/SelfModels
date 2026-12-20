# KERNEL-COMP-13: proof compactification with exact support masks

## Mathematical contribution

KC11 used an exhaustive recursive inclusion/exclusion predicate for all subset-sum claims. KC13 preserves that exact specification. Define S([])=1 and S(a::as)=S(as) OR (S(as) << a), as natural-number bit masks. The universal Lean theorem `support_correct` shows that bit t of S(xs) equals the original reachable predicate for every finite list of natural weights and target. Proof uses induction, Nat.testBit_or and Nat.testBit_shiftLeft from Lean core.

A positive certificate supplies one selection bit per input position. The checker rejects wrong lengths and recursively subtracts the selected weights from the target. The theorem `witness_sound` proves every accepted witness satisfies the unchanged specification. A negative certificate supplies an exact support mask; `mask_sound` requires Lean to independently establish equality to S(xs) and the requested bit value. The external mask is never trusted. This negative certificate reduces computation using a verified representation; it is not a short general NP nonmembership proof, nor a complexity-class result. The bitset depends on total numeric weight, so its arithmetic cost is pseudo-polynomial in the weights, not polynomial in their binary encoding. Large-weight regimes require separate evaluation.

All Lean proof obligations use `by decide` on exact values or previously proved theorems. No native_decide, external solver, sorry or introduced axioms. Smoke tests check positive/negative claims and rejection of corrupted witnesses/masks. The formalization is provisional until CI compiles it.

## Reproducible benchmark

Reuse KC11's deterministic 3072 population tasks without changing the task generator or labels. Python computes a full suffix-bitset recurrence, independently checks the KC11 DP label and reconstructs positive witnesses. For each size 8/10/12, predeclare the first 64 positive and first 64 negative task IDs as a matched benchmark. Compare three methods on identical instances:

| Method | Kernel-checked proof path |
|---|---|
| exhaustive | Original reachable predicate with by decide |
| bitset-direct | Rewrite via support_correct, decide the resulting bit |
| compact | Positive witness or explicit negative support mask |

Each label/method uses a fresh Lean process, batches of 64. Time user+system child CPU and wall time, with the same header/theorem compilation overhead included in all methods. A startup-only receipt is included; do not subtract it to claim a kernel-only timing. Run the compact checker on every remaining population item, establishing all 3072 labels again if CI succeeds. Record external certificate-generation process CPU, theoretical witness/mask payload bits (excluding framing), and generated Lean proof source bytes. Explicit masks may increase source size even if they reduce runtime. Baseline and alternative CPU times in this workflow are paired on the same machine, unlike earlier cross-run comparisons.

The mathematical theorem is universal for lists of natural numbers; performance findings are restricted to these three bounded synthetic populations. This is a proof checker benchmark, not a real model or kernel security benchmark. The CI receipt is the source of timing claims; no timings are fabricated in advance.

## Reproduce

```sh
lean research/kernel_compactification/KC13SubsetSum.lean
node research/kernel_compactification/kernel_comp_11.mjs /tmp/kc11.json /tmp/kc11-full.json
python3 research/kernel_compactification/kc13_benchmark.py /tmp/kc11-full.json "$(command -v lean)" /tmp/kc13.json
```

Pinned Lean 4.19.0 workflow publishes the receipt as an artifact. No production deployment or actual teacher API is involved.
