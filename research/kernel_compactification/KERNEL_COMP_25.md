# KC25: adaptive halting under certified approximate dynamics

Six scalar mathematical transitions on states 0..255, readout bins separated by 64,128,192. Four seeds and 8/32 sampled training observations, exact rational least-squares affine fit rounded and clamped to the state domain. All 48 fitted models have their maximum error verified by a full finite-domain scan; training residual is separately reported. Contract inequality D*dist(F(x),F(y)) <= A*dist(x,y)+B with D=8, family-specific A, and smallest nonnegative B found by checking all 65,536 ordered input pairs per family. This is a tiny learned scalar model, not a neural language model. The extrapolation case fits only inputs <=95.

For a reference trajectory from x and its learned approximation z, propagate an integer error bound E'=ceil((A E+B)/D)+epsilon, E0=0. At any current learned state z compute residual r=dist(G(z),z). When A<D, choose R=max(E,ceil((B+D(epsilon+r))/(D-A))). Then A R+B+D(epsilon+r)<=D R. The reference trajectory remains in this ball forever, because the true map preserves the finite domain and the contraction, approximation and triangle inequalities imply closure. A constant observation over the ball certifies the readout at any later depth. The source theorem mechanizes this argument with an arbitrary verified budget sequence; the numerical code checks the exact recurrence and radius conditions. The full global-error contract is the premise, not an estimate from sampled residuals.

Test every root at requested depths 16/64/256/1024 with naive two/four successive stable observations, learned fixed-point detection, verified invariant-ball halt, the same guard using only empirical training residual (unsafe diagnostic), and an oracle earliest future-stable observation. For each accepted halt independently compare the true observation at requested depth and over at least N+1 future states, sufficient for this autonomous finite domain. Abstentions are exact-fallback cases from the initial root. Pass counts are state advances only; approximate residual evaluation at the final check, full-domain calibration, all-pairs contraction verification, exact fallback computation, model storage and time overhead must be accounted for separately. The oracle is a diagnostic computed from full true trajectories; its pass-cost fields are null rather than a claim of zero-cost execution. No compute advantage over direct use of a known transition is claimed.

| Family | Global certified halts / 1024 | Wrong future | Mean accepted passes | Empirical-bound wrong future |
|---|---:|---:|---:|---:|
| fast-interior | 1024 | 0 | 2.273 | 0 |
| slow-interior | 1024 | 0 | 12.545 | 0 |
| alternating | 1024 | 0 | 3.289 | 0 |
| threshold-near | 508 | 0 | 2.205 | 0 |
| drifting | 0 | 0 | n/a | 0 |
| extrapolation-shift | 0 | 0 | n/a | 1024 |

26650 accepted verified halts across repeated depth/seed/budget cells, zero future errors. The empirical-error stress case shows why extrapolation requires a globally valid bound. Lean generic proofs and concrete finite smoke tests await pinned CI.
