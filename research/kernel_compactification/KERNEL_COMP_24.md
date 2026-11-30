# KERNEL-COMP-24: certified recurrent dynamics

Offline exact autonomous finite mathematical recurrence. Enumerate every state of six KC23 operators at widths 8/12/16, construct their functional graphs by indegree peeling and cycle traversal, propagate each state's transient distance mu and minimal period p. Check each graph edge, state cycle equality, and minimal transient by independent binary powering. For four fixed observation policies (full, low bit, high bit, endpoints), compute each cycle word's minimal period with a prefix function and extend its observation preperiod backward along transient nodes. A node can join its successor's periodic output immediately iff the current output agrees with the output one period later. Verify each root at depths 31/32/127/128/1023/1024/4095/4096/4097 by independent exact binary powering. Each policy-depth-root check validates both the reduced observation and exact-state result.

For depth n, reduce to n when n<mu, otherwise mu+(n-mu) mod p. Exact-state certificates permit reuse of state. Observation-only certificates authorize only the specified output under the same recurrence and do not imply state equality or permission to change the recurrence or readout. Counts assume verified metadata already available; they exclude lookup, certificate checking, graph computation, metadata and actual CPU time. Full graph discovery evaluates N transitions per operator. On-demand state cycle detection uses min(n,mu+p) transitions and retains visited states. The report includes ideal amortized break-even query counts based solely on transition counts, not memory or wall time. Binary powering is an alternative exact algorithm. No claims about actual neural computation.

419328 graph checks and 15095808 skip checks passed.

| Width | Operator | Fixed points | Cycles | Max transient | Global state period | Full mean passes at 4097 | Low-bit mean passes | Low-bit strict states |
|---:|---|---:|---:|---:|---|---:|---:|---:|
| 8 | affine-xor | 2 | 36 | 0 | 8 | 0.992 | 0.000 | 254 |
| 8 | union-expansion | 9 | 9 | 7 | 1 | 2.121 | 0.000 | 247 |
| 8 | intersection-expansion | 1 | 1 | 8 | 1 | 2.512 | 0.500 | 234 |
| 8 | union-commutation | 9 | 9 | 3 | 1 | 1.094 | 0.000 | 247 |
| 8 | mixed-nonlinear | 1 | 1 | 9 | 1 | 5.148 | 0.500 | 249 |
| 8 | rotation | 4 | 70 | 0 | 4 | 0.984 | 0.875 | 52 |
| 12 | affine-xor | 2 | 276 | 0 | 16 | 1.000 | 0.000 | 4094 |
| 12 | union-expansion | 13 | 13 | 11 | 1 | 2.784 | 0.000 | 4083 |
| 12 | intersection-expansion | 1 | 1 | 12 | 1 | 3.039 | 0.500 | 3951 |
| 12 | union-commutation | 13 | 13 | 4 | 1 | 1.261 | 0.000 | 4083 |
| 12 | mixed-nonlinear | 2 | 8 | 22 | 24 | 7.497 | 0.500 | 4029 |
| 12 | rotation | 4 | 700 | 0 | 6 | 4.939 | 4.438 | 580 |
| 16 | affine-xor | 2 | 4116 | 0 | 16 | 1.000 | 0.000 | 65534 |
| 16 | union-expansion | 17 | 17 | 15 | 1 | 3.237 | 0.000 | 65519 |
| 16 | intersection-expansion | 1 | 1 | 16 | 1 | 3.425 | 0.500 | 64548 |
| 16 | union-commutation | 17 | 17 | 5 | 1 | 1.386 | 0.000 | 65519 |
| 16 | mixed-nonlinear | 1 | 4 | 52 | 168 | 14.988 | 0.500 | 64832 |
| 16 | rotation | 4 | 8230 | 0 | 8 | 1.000 | 0.992 | 3892 |

## Lean and benchmark

Generic local state period propagates through any further iteration. A global observation period requires equality at mu and mu+p for all states in an invariant bounded domain. The checker uses an exhaustive finite equality certificate for that premise. Both theorems establish modular reduction for arbitrary natural depth; observing one equal pair of readouts is insufficient. 12 concrete global finite certificates (width8, full/low policies, bounded periods), 90 local state certificates on frozen roots across widths. The JS graph implementation itself is not formally verified. Pinned Lean CI required.

Matched benchmark checks four identical concrete output claims per width/depth, root 1, four fixed operators, direct evaluation versus local period certificate plus reduced computation. Cycle witness cost and common header/startup included. Initial CI passed general theorems and all 102 concrete period certificates; direct proof at width8/depth1024 then hit Lean stack overflow, while the cycle proof completed (2.307 CPU s). Partial receipts are preserved. Benchmark now records stack-overflow and timeout cells as resource failures, continues to remaining cells, and treats other Lean errors as fatal. These cells are not successful proof timings.

Reproduce:
```sh
node research/kernel_compactification/kernel_comp_24.mjs /tmp/kc24.json
cmp /tmp/kc24.json research/kernel_compactification/summary_24.json
cat research/kernel_compactification/KC20Finite.lean research/kernel_compactification/KC21Polynomial.lean research/kernel_compactification/KC23Recurrent.lean research/kernel_compactification/KC24Dynamics.lean research/kernel_compactification/KC24Receipts.lean > /tmp/KC24.lean
lean /tmp/KC24.lean
python3 research/kernel_compactification/kc24_benchmark.py /tmp/kc24.json "$(command -v lean)" /tmp/kc24-cpu.json
```

No real-world authorization, actual kernel hooks, secret data, LLM inference or deployment.
