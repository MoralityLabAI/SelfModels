# FIXPOINT-01: adaptive control with certificate stopping

Canonical executable suite: [EvalMath family 380 branch](https://github.com/MoralityLabAI/EvalMath/tree/research/family380-certificate-first-20261129/gyms/Family380). Use its exact verifier as environment-owned truth. No protected roots or model rollouts have been used.

## Sources and scope

- [Kalai, 2026-11-28](https://gilkalai.wordpress.com/2026/11/28/the-polynomial-hirsch-conjecture-is-false-and-other-big-news-on-linear-programming/)
- [OpenAI LP manuscript and source](https://github.com/openai/math/tree/main/preprints/Strongly-polynomial-linear-programming-November-24-2026)
- [Extremal prices theorem and proof overview](https://github.com/openai/math/blob/main/preprints/Strongly-polynomial-linear-programming-November-24-2026/build/overview.tex)
- [OpenAI Hirsch manuscript and source](https://github.com/openai/math/tree/main/preprints/Superpolynomial-graph-diameter-of-simple-polytopes-November-24-2026)
- [Lean formalization scope/comparators](https://github.com/openai/math/blob/main/lean/docs/380.md)

The upstream rational RAM formalization covers feasibility and optimization certificates, polynomial instruction count and polynomial intermediate bit lengths. The paper also claims real-coefficient LP and convex QP, deterministic mean-payoff games in strongly polynomial time, and rational stochastic games in polynomial bit time. The latter extensions are not listed as formalized in the scope document. Hirsch is formalized for bounded simple rational polytopes, including low-dimensional face moves and objective-gap-separated vertices. A long path under one pivot rule does not establish a large graph diameter. A strongly polynomial algorithm need not be a practically fast solver. We reviewed statements/scope and selected proof primitives, not the entire upstream proof or a Lean replay.

For a known sup-norm contraction q<1 with fixed point x*, a residual bound gives ||x-x*||∞ ≤ ||T(x)-x||∞/(1-q). This follows by triangle inequality and Lipschitz continuity. If i realizes the full error, |T_i(x)-x*_i|≤q|x_i-x*_i|, hence residual points toward x*_i. For a non-maximal coordinate this fails: T(x1,x2)=(x2/2+1/4,x1/2+1/4), x=(2/5,0), fixed=(1/2,1/2). First coordinate moves down despite target being above it. Scalar bracket certificate is separate from coupled control.

Pilot scalar q=1−2^−b, x*=1/3, start=0, b=4..64 and tolerance 2^−12. Bisection takes 12 queries. Bernoulli lower bound for plain iteration is ceil((1−3*2^−12)*2^b). Cost comparison counts exact rational oracle bits too, not just calls. Proposed follow-up: generate coupled rational contractions with row absolute sums <=q, solve (I−M)x=c exactly as teacher, verify residual independently, compare memoryless, static mixture, adaptive gate, exact policy and bounded lookahead. Include near-unit q, sign reversal, nonnormal matrices, ties, numerical rounding and forged certificate. A recurrent controller earns success only when independently certified under a known valid q. Fixed-point theorem does not imply efficient arbitrary recurrent neural dynamics. No native experiment or model claim yet.

## Exact coupled extension

EvalMath `gyms/Family380/extended.mjs` now solves 32 three-dimensional affine contractions using exact rational elimination. Across the 27 grid states per world, all 864 a posteriori residual bounds and 946 maximal-error-coordinate signs pass. In contrast, 364 non-maximal-error coordinates move in the wrong direction. This is a finite structural result, not native model efficacy. Use these as public verifier examples; fresh independent worlds and preregistration are required for adaptive-controller comparison.
