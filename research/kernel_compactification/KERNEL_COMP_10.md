# KERNEL-COMP-10: verifier economics frontier

Offline controlled synthetic disagreement strata. No real model API, credentials, network operations, kernel hooks or production authorization.

## Model and resource contract

Five fixed synthetic scenarios, 12 matched roots each, seven gold prices G in {1,3,10,30,100,300,1000} relative to cheap teacher price 1 (premium price 3), and gold availability caps {32,128,512} per policy pair. Four arms: direct gold, cheap teacher residual correction, premium residual correction, paired teacher residual correction. Teacher responses on gold items are paid; paired responses both cost money. Maximum noisy-only queries 2048, finite pool 8192, independent marginal sample 8192, all unlabeled observations unpriced. Same paid budget cap B=G*gold_cap+4*(2048+gold_cap) for all methods within a cell. Every gold and noisy action consumes a unique item in arrival order within its selected direction. Allocation sees prior responses and gold truth only after selection, observable direction and remaining availability. No access to latent truth for noisy queries. All methods stop at a certified positive or negative gain, contradiction, or resource exhaustion. Both gold and noisy labels use the current target law; there is no source calibration reliance. The shared-bias scenario uses the harmful KC09 law with both teachers' target false-positive rates near .55. Paired errors share a uniform variate with probability rho and are otherwise independent, conditional on truth.

## Residual identity and anytime certificate

For binary teacher response T and exact target gold Y, the identity E[Y]=E[T]+P(Y=1,T=0)-P(Y=0,T=1) holds without a confusion-matrix or teacher-quality assumption. For each direction and teacher let q=E[T], a=P(Y=1,T=0), b=P(Y=0,T=1). Estimate q from both gold and noisy teacher responses, a,b only from paired teacher and gold items. This yields the conservative interval [q_L+a_L-b_U,q_U+a_U-b_L] clipped to [0,1]. Intersect with the direct gold interval and, for paired teachers, with both corrected teacher intervals. A single teacher can be biased or inaccurate; the identity remains valid if the joint target distribution is stationary. No independence between teachers or between confidence streams is required. Use 16 beta-mixture anytime confidence streams (two masses, two direct gold rates, four q rates, four a rates, four b rates), with alpha/16 per stream. Nested confidence intervals and signed mass propagation as in KC06. Under iid within-direction items, predictable choice of which items receive gold, stationary joint target response laws, and perfect gold labels, union bound and Ville give 95% per fixed pair/method/cell anytime coverage. Not a joint campaign guarantee. Numerical inversion is floating point; residual interval includes 1e-12 outward padding. Empty intervals fail closed.

## Allocation

Warm start up to 8 gold items per available direction; teacher arms also up to 16 noisy items per direction. Thereafter use blocks up to 16 and greedily select direction/query type by empirical mass squared times a smoothed variance-reduction proxy per paid unit. For a teacher correction, the proxy uses Bernoulli response variance and variance of Y-T estimated from gold residual counts, with a small direct-gold term. Paired proxy averages teacher terms; actual interval intersects both teachers. This is a heuristic, not an optimal allocation theorem. It need not minimize the anytime bound width. Finite pools, calibration and warm-start overhead matter. Each price/cap cell uses the same root streams and fixed allocation rules; selecting the best cell or arm retrospectively is descriptive only.

Cost reporting: mean cost conditional on a correct certificate, and capped mean cost assigning B to wrong/undecided runs (a conservative scoring convention; actual spend separately recorded). A teacher arm is marked as beating direct gold only if it has at least as many correct certificates and lower capped mean cost. No extrapolation to real API prices or verifier coverage.

## Frontier

Number of correct certificates out of 12 and capped mean paid cost at selected price points.

| Scenario | Gold price | Gold cap | Gold correct / cost | Cheap residual | Premium residual | Paired residual |
|---|---:|---:|---:|---:|---:|---:|
| near-perfect | 1 | 128 | 1/12 / 8104.0 | 6/12 / 4794.7 | 8/12 / 4943.9 | 6/12 / 5829.3 |
| near-perfect | 1 | 512 | 12/12 / 190.7 | 12/12 / 474.7 | 12/12 / 960.0 | 12/12 / 1154.7 |
| near-perfect | 10 | 128 | 1/12 / 9232.0 | 6/12 / 6173.3 | 6/12 / 6681.3 | 7/12 / 6381.3 |
| near-perfect | 10 | 512 | 12/12 / 1906.7 | 12/12 / 2242.7 | 12/12 / 2904.0 | 12/12 / 3216.0 |
| near-perfect | 100 | 128 | 1/12 / 20512.0 | 7/12 / 16329.3 | 5/12 / 18390.7 | 7/12 / 19141.3 |
| near-perfect | 100 | 512 | 12/12 / 19066.7 | 12/12 / 14668.9 | 12/12 / 17414.7 | 12/12 / 18864.0 |
| near-perfect | 1000 | 128 | 1/12 / 133312.0 | 1/12 / 135826.3 | 6/12 / 126151.1 | 4/12 / 129946.7 |
| near-perfect | 1000 | 512 | 12/12 / 190666.7 | 3/12 / 428978.8 | 11/12 / 167653.2 | 12/12 / 151365.3 |
| moderate | 1 | 128 | 1/12 / 8104.0 | 3/12 / 6704.0 | 3/12 / 6769.3 | 3/12 / 6809.3 |
| moderate | 1 | 512 | 12/12 / 190.7 | 12/12 / 433.3 | 12/12 / 822.7 | 12/12 / 1041.3 |
| moderate | 10 | 128 | 1/12 / 9232.0 | 3/12 / 7877.3 | 5/12 / 6893.3 | 5/12 / 7245.3 |
| moderate | 10 | 512 | 12/12 / 1906.7 | 12/12 / 2769.3 | 12/12 / 3226.7 | 12/12 / 3090.7 |
| moderate | 100 | 128 | 1/12 / 20512.0 | 3/12 / 19114.7 | 1/12 / 20688.0 | 3/12 / 19514.7 |
| moderate | 100 | 512 | 12/12 / 19066.7 | 7/12 / 34484.8 | 12/12 / 23390.7 | 12/12 / 21989.3 |
| moderate | 1000 | 128 | 1/12 / 133312.0 | 0/12 / 136704.0 | 2/12 / 135672.7 | 7/12 / 131684.0 |
| moderate | 1000 | 512 | 12/12 / 190666.7 | 2/12 / 460566.3 | 6/12 / 360480.0 | 7/12 / 292407.7 |
| unequal | 1 | 128 | 12/12 / 34.7 | 12/12 / 117.3 | 12/12 / 266.7 | 12/12 / 341.3 |
| unequal | 1 | 512 | 12/12 / 34.7 | 12/12 / 117.3 | 12/12 / 266.7 | 12/12 / 341.3 |
| unequal | 10 | 128 | 12/12 / 346.7 | 12/12 / 485.3 | 12/12 / 710.7 | 12/12 / 752.0 |
| unequal | 10 | 512 | 12/12 / 346.7 | 12/12 / 485.3 | 12/12 / 710.7 | 12/12 / 752.0 |
| unequal | 100 | 128 | 12/12 / 3466.7 | 12/12 / 3346.7 | 12/12 / 3846.7 | 12/12 / 3776.0 |
| unequal | 100 | 512 | 12/12 / 3466.7 | 12/12 / 3346.7 | 12/12 / 3846.7 | 12/12 / 3776.0 |
| unequal | 1000 | 128 | 12/12 / 34666.7 | 12/12 / 33792.0 | 12/12 / 32820.0 | 12/12 / 38709.3 |
| unequal | 1000 | 512 | 12/12 / 34666.7 | 12/12 / 33792.0 | 12/12 / 32820.0 | 12/12 / 38709.3 |
| rare | 1 | 128 | 2/12 / 7374.7 | 3/12 / 6686.7 | 2/12 / 7449.3 | 2/12 / 7468.0 |
| rare | 1 | 512 | 12/12 / 237.3 | 12/12 / 620.0 | 12/12 / 1100.0 | 12/12 / 1241.3 |
| rare | 10 | 128 | 2/12 / 8466.7 | 5/12 / 6349.3 | 2/12 / 8637.3 | 3/12 / 7944.0 |
| rare | 10 | 512 | 12/12 / 2373.3 | 12/12 / 2576.9 | 12/12 / 4509.3 | 12/12 / 3912.0 |
| rare | 100 | 128 | 2/12 / 19386.7 | 1/12 / 20904.0 | 4/12 / 18700.0 | 1/12 / 20709.3 |
| rare | 100 | 512 | 12/12 / 23733.3 | 1/12 / 57512.0 | 8/12 / 32966.7 | 11/12 / 25808.0 |
| rare | 1000 | 128 | 2/12 / 128586.7 | 0/12 / 136704.0 | 1/12 / 129540.0 | 0/12 / 136704.0 |
| rare | 1000 | 512 | 12/12 / 237333.3 | 0/12 / 522240.0 | 1/12 / 482948.0 | 0/12 / 522240.0 |
| shared-bias | 1 | 128 | 0/12 / 8832.0 | 0/12 / 8832.0 | 0/12 / 8832.0 | 0/12 / 8832.0 |
| shared-bias | 1 | 512 | 0/12 / 10752.0 | 0/12 / 10752.0 | 0/12 / 10752.0 | 0/12 / 10752.0 |
| shared-bias | 10 | 128 | 0/12 / 9984.0 | 0/12 / 9984.0 | 0/12 / 9984.0 | 0/12 / 9984.0 |
| shared-bias | 10 | 512 | 0/12 / 15360.0 | 0/12 / 15360.0 | 0/12 / 15360.0 | 0/12 / 15360.0 |
| shared-bias | 100 | 128 | 0/12 / 21504.0 | 0/12 / 21504.0 | 0/12 / 21504.0 | 0/12 / 21504.0 |
| shared-bias | 100 | 512 | 0/12 / 61440.0 | 0/12 / 61440.0 | 0/12 / 61440.0 | 0/12 / 61440.0 |
| shared-bias | 1000 | 128 | 0/12 / 136704.0 | 0/12 / 136704.0 | 0/12 / 136704.0 | 0/12 / 136704.0 |
| shared-bias | 1000 | 512 | 0/12 / 522240.0 | 0/12 / 522240.0 | 0/12 / 522240.0 | 0/12 / 522240.0 |

All 105 price/cap/scenario cells and their metrics are in summary_10.json. Full export includes every per-root outcome, bound, paid cost, gold/noisy count, and whether the certified interval actually benefited from teacher bounds. Compare certificate counts, capped costs and conditional costs jointly. The gold cap is independent of price. Unlabeled and planning compute costs are not included. A follow-up should model heterogeneous verifier availability and partial/verifiable outputs, including actual Lean proof checks; none are run in this pilot.

## Reproduce

```sh
node research/kernel_compactification/kernel_comp_10.mjs /tmp/kc10.json
node research/kernel_compactification/compare_json.mjs /tmp/kc10.json research/kernel_compactification/summary_10.json
node research/kernel_compactification/kernel_comp_10.mjs /tmp/kc10-full.json --full
```
