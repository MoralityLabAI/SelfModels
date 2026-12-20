# KERNEL-COMP-02: partial observability and adaptive policy computation

A continuation of KERNEL-COMP-01, using its exact eight-state quotient. All events are abstract synthetic symbols, with no connection to actual credentials, system calls, networks, or production authorization.

## Exact reference

The observer sees READ, GRANT, TICK, RESET, OTHER. READ collapses the two abstract READ events, GRANT collapses the two GRANT events, and OTHER collapses NOTE/FORK. Hidden events are independent draws with integer weights (nominal: 2,1,1,2,2,1,2,1; shifted: 1,3,3,1,2,1,2,1). The initial quotient state is known. At each observation, propagate an unnormalized integer belief over all eight quotient states. Let A(o) and D(o) be the integer mass of latent paths ending in allow/deny for an observation sequence o. The exact Bayes error for horizon L is sum_o min(A(o),D(o))/sum_e(w_e)^L, with ties resolved to deny. The identity is checked against all candidate policies' error masses. This is symmetric 0-1 loss, not a security deployment objective.

The nominal families exhaust all 5^5 and 5^6 distinct observation histories, and the shift repeats the length-six evaluation with changed latent-event weights. All deployed comparators use the nominal channel; only the Bayes reference knows the true test channel. Thus shifted regret includes model misspecification. These are exact distribution-weighted finite-model results, not empirical samples of real workloads.

## Interventions

- Exact nominal belief (uncompressed).
- Fixed-width suffixes of length 1, 2, 4, initialized at state zero; intentionally approximate.
- Adaptive backward scan: propagate future allow mass backward one symbol at a time; stop once every possible starting state has the same decision, otherwise scan to the known initial state. Exhaustively check equality to the nominal exact filter. This requires accessible observation history (external buffer), and the cost is counted in backward symbol steps, not wall-clock latency or total memory.
- Quantized normalized belief: 4-bit and 8-bit mass counts over eight states, largest-remainder rounding. Sparse k=2/4 mass pruning and quotient-signature merging with matched precision. Signature distance is Hamming distance over the current decision and all deterministic latent continuations of length <=2. Greedy merge chooses the least mass-weighted distance. This is a heuristic inspired by pruning, not an implementation of BPD. Theoretical sparse payload counts a 3-bit state index and 8-bit mass per entry, rounded to bytes; excludes metadata, transition tables and scratch memory.
- Matched INT8 recurrent models (4/8 bytes of activations, 3 seeds, 15 epochs, 768 sampled training sequences of length <=4), action-only versus action plus 0.35 times soft posterior cross-entropy on the eight quotient states. Both use identical initialization/shuffling streams and inference architecture. Auxiliary head discarded after training. Float fitting and post-training INT8 weights/activations, wider bias/accumulators. No C/eBPF parity or kernel timing claims.

## Results

| Comparator | Nominal L5 risk | Nominal L6 risk | Shifted L6 risk |
|---|---:|---:|---:|
| bayes | 8.797% | 10.021% | 15.876% |
| nominal-filter | 8.797% | 10.021% | 30.120% |
| adaptive-nominal | 8.797% | 10.021% | 30.120% |
| always-deny | 67.505% | 66.545% | 41.522% |
| always-allow | 32.495% | 33.455% | 58.478% |
| suffix-1 | 28.910% | 30.344% | 40.041% |
| suffix-2 | 20.542% | 22.411% | 34.871% |
| suffix-4 | 10.863% | 13.147% | 31.555% |
| belief-int4 | 8.797% | 10.021% | 30.120% |
| belief-int8 | 8.797% | 10.021% | 30.120% |
| mass-k2-int8 | 10.471% | 12.271% | 38.601% |
| signature-k2-int8 | 9.249% | 10.464% | 33.284% |
| mass-k4-int8 | 8.797% | 10.021% | 30.120% |
| signature-k4-int8 | 8.797% | 10.021% | 30.120% |
| rnn-4-action (3-seed mean) | 13.815% | 16.276% | 33.737% |
| rnn-4-quotient (3-seed mean) | 10.925% | 13.149% | 37.514% |
| rnn-8-action (3-seed mean) | 13.601% | 16.060% | 30.251% |
| rnn-8-quotient (3-seed mean) | 8.821% | 10.073% | 30.357% |

| Family | Mean adaptive suffix steps | Full backward steps | Certified suffix mass |
|---|---:|---:|---:|
| nominal-length5 | 2.624 | 5 | 90.344% |
| nominal-length6 | 2.720 | 6 | 94.447% |
| shifted-length6 | 2.577 | 6 | 95.830% |

Use summary JSON for exact mass totals, false-denial and deny-recall metrics, oracle decision disagreement, per-seed metrics and excess risk. Training histories are disjoint in length from test histories, although the grammar is shared and sampled training sequences can repeat. No real-world security conclusions follow.

## Reproduce

```sh
node research/kernel_compactification/kernel_comp_02.mjs /tmp/kc02.json
cmp /tmp/kc02.json research/kernel_compactification/summary_02.json
```

Node 22, standard library only. The CLI also checks that the frozen KERNEL-COMP-01 quotient has not changed.
