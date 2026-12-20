# KERNEL-COMP-12: finite algebra and certificate propagation in Lean

## Scope

This is a standalone Lean 4.19.0 core formalization of the deterministic algebra used in KC05–11. It contains no imported mathematical library beyond Lean, no sorry/admit, no declared axioms and no native decision procedure. Proof checking is a CI qualification gate. The source is provisional until the pinned toolchain actually compiles it. All quantities are exact signed integer counts or scaled numerators.

### Theorem inventory

| Theorem | Statement / role |
|---|---|
| agreement_zero | Agreement contributes zero to the paired loss difference, pointwise. |
| disagreement_row | Exact asymmetric loss identity on one weighted row, all eight Boolean configurations. |
| disagreement_identity | Inductive extension to arbitrary finite weighted populations. |
| residual_row, residual_identity | Exact identity for weighted gold and teacher counts with positive and negative prediction residuals. |
| residual_bounds | Interval propagation for the residual correction. |
| clip_bounds, intersect_bounds | Sound clipping and interval intersection when truth lies in each input interval. |
| signed_lower_le, signed_upper_ge | Signed interval-product bounds for uncertain nonnegative masses and conditional gains. |
| stratum_bounds, aggregate_bounds | Sound aggregate lower and upper gain bounds over any finite list of strata. |
| promotion_sound, rejection_sound | A strictly positive lower bound or strictly negative upper bound implies the corresponding exact gain sign, conditional on all input bounds being valid. |
| positive_normalized_numerator | Positivity is preserved when scaling by a positive integer. |

For a finite population with total weight W>0 and false-allow penalty c>=0, normalized paired improvement is the exact numerator
```
N = (c+1)*Gplus - Mplus + (c+1)*Gminus - c*Mminus
```
divided by (c+1)*W. Here G is beneficial-candidate weight within the relevant disagreement direction and M is its total weight. The integer identity is valid even for signed weights and arbitrary c; the probability/loss interpretation needs nonnegative weights and costs. No division theorem is asserted. The residual identity similarly becomes a probability identity after dividing all counts by the same positive W.

For scaled interval endpoints, mass and conditional gain may use distinct common positive denominators. Products then share the product denominator; exact numerator comparisons preserve the sign. The formal gate requires a list of valid strata, including correct lower and upper bounds. It deliberately does not assert those inputs are automatically valid.

## Proof boundary

This file does not formalize Ville's inequality, mixture-martingale construction, Bernoulli confidence-sequence coverage, optional sampling, numerical root finding or JS-to-Lean correspondence. The confidence level in earlier experiments remains a statistical theorem under their specified sampling assumptions; Lean checks only exact algebra and deterministic interval propagation. A production promotion mechanism would also need audited data provenance, drift and verifier-quality controls, and a verified implementation of the interval endpoints. The proofs do not establish system security or cryptographic safety.

## Reproduce

```sh
lean research/kernel_compactification/KC12Certificate.lean
```

CI uses Lean 4.19.0 from the official pinned release and rejects errors or sorry warnings. The file prints axioms for the principal lemmas. No kernel instrumentation or real-world authorization is part of this experiment.
