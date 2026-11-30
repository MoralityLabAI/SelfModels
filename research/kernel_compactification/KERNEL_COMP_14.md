# KERNEL-COMP-14: reusable exact support certificates

KC13 established the equivalence of a natural-number bitset and the original subset-sum recurrence. Its pinned Lean CI passed, with all 3,072 population labels rechecked. The measured matched 128-proof CPU seconds (exhaustive / direct bitset / compact) were n=8: 10.720 / 3.378 / 3.545; n=10: 30.740 / 3.564 / 3.829; n=12: 91.335 / 3.546 / 3.795. Raw measurements and axiom printouts are committed as qualification_13.json.

## Universal reuse theorems

KC14 defines a support-mask transformation for an arbitrary prefix: extend([],m)=m; extend(a::as,m)=s OR (s << a), where s=extend(as,m). The theorem extend_correct establishes support(prefix ++ suffix)=extend(prefix,support(suffix)). transport_support verifies a claimed derived mask from a previously established exact suffix mask and a checked extension equality. prepend_support is the single-element specialization. reuse_query uses an already checked mask to establish the original reachable predicate for any target. equal_support_queries proves equality of all reachable answers for two lists with identical support. These are exact algebraic claims for finite natural-weight lists, not complexity-class results.

## Benchmark contract

For suffix sizes 8/10/12, generate 12 groups each containing one suffix and four related lists with distinct two-weight prefixes, weights 5..100. A frozen xorshift generator gives 64 distinct in-range targets per list, reused as nested prefixes of length 1/4/16/64. Python independently checks all 11,520 unique target labels via finite DP against bitset computation. The same tasks, group ordering, header, three batches of four groups and Lean 4.19.0 are used per cell. Alternate method order by cell. All claims use the unchanged KC13 reachable specification, and all masks are checked in Lean, never trusted externally.

| Arm | Verification path |
|---|---|
| direct-bitset | Recompute support at each target, using support_correct and decide |
| same-list-cache | Establish one exact support theorem for each of the five lists, then reuse it for every target |
| suffix-transport | Establish one exact suffix support theorem per group; check each two-weight extension using transport_support; reuse derived theorems per target |

The support-cache theorem is a local Lean proof fact, not a persistent runtime cache. No across-process or across-cell reuse is assumed. No runtime compiler or kernel performance claim. Report process child user+system CPU, wall time, source bytes, proof counts, explicit root and extension checks. Header compilation/startup is included in all cells. External generation time includes independent DP validation; it is not a measured minimal certificate-construction cost. The benchmark repeats nested target sets across cells, totaling 45,900 checked query claims (three methods), so these are repeated proof checks rather than distinct mathematical tasks. Performance is restricted to this bounded integer regime. Large binary weights and sparse support remain separate problems.

## Reproduce

```sh
cat research/kernel_compactification/KC13SubsetSum.lean research/kernel_compactification/KC14Reuse.lean > /tmp/KC14.lean
lean /tmp/KC14.lean
python3 research/kernel_compactification/kc14_benchmark.py "$(command -v lean)" /tmp/kc14.json
```

CI compiles the universal theorems and corruption control, runs the paired benchmark, and uploads timing receipts. No timings are asserted before CI. No actual security deployment, LLM inference or network operations.
