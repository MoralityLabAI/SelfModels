# KC26: exact safe invariants under switched dynamics

Five families of three mathematical actions on states 0..255 and three observation policies (four bins, threshold128, low bit). Exact transitions are deterministic per action. A second model rounds exact next states to a multiple of four, clipped at 255, and allows every successor within the checked maximum error of two units. This uncertainty relation includes every true transition. All action sequences and every successor in the interval are adversarial possibilities in the mathematical model, not empirical samples.

The maximal region for a fixed readout is computed by reverse graph search from every state with an immediately distinguishing transition. Propagate shortest distinguishing paths backward along same-observation edges; unreached states form the greatest closed monochromatic region. Check every safe edge and every shortest counterexample path. Independent synchronous backward fixed-point iteration verifies all removal depths. Every robust-safe state is also exact-safe because the robust relation contains the exact relation. A robust counterexample can be an abstract possibility without a realizable true trajectory; this causes abstention, not incorrect certification. One-step and four-step safety are finite lookahead controls and cannot establish arbitrary continuation safety.

| Family | Policy | Exact safe states | Robust safe states | One-step false safe | Four-step false safe | Maximum delayed failure |
|---|---|---:|---:|---:|---:|---:|
| aligned-attractors | bins | 35 | 31 | 0 | 0 | 1 |
| aligned-attractors | high | 128 | 128 | 0 | 0 | 1 |
| aligned-attractors | low-bit | 0 | 0 | 31 | 0 | 2 |
| conflicting-attractors | bins | 0 | 0 | 0 | 0 | 1 |
| conflicting-attractors | high | 0 | 0 | 112 | 0 | 2 |
| conflicting-attractors | low-bit | 0 | 0 | 128 | 0 | 4 |
| slow-drift | bins | 0 | 0 | 250 | 232 | 64 |
| slow-drift | high | 0 | 0 | 254 | 248 | 128 |
| slow-drift | low-bit | 0 | 0 | 0 | 0 | 1 |
| piecewise-absorption | bins | 32 | 0 | 188 | 173 | 64 |
| piecewise-absorption | high | 128 | 126 | 96 | 93 | 97 |
| piecewise-absorption | low-bit | 0 | 0 | 0 | 0 | 1 |
| boolean-switching | bins | 1 | 0 | 31 | 3 | 6 |
| boolean-switching | high | 1 | 0 | 63 | 7 | 7 |
| boolean-switching | low-bit | 128 | 0 | 0 | 0 | 1 |

Lean proves closure implies preserved observations along any finite path, preservation under relation enlargement, soundness of explicit counterexample paths, and a maximality implication given a distinguishing witness for each omitted state. 10 concrete nonempty region certificates and 11 delayed counterexample paths replay against independent source definitions. Full JS shortest-depth computation is not formally verified. Numerical results are exact finite-model calculations, not measurements of learned network performance. No kernel or real security deployment.
