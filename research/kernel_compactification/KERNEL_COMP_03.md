# KERNEL-COMP-03: adaptive belief repair with epistemic queries

Clean-room offline research on the abstract eight-state policy quotient from KERNEL-COMP-01/02. No real credentials, network operations, system calls, kernel integration, or production authorization.

## Identification theorem and test families

For independent latent events with weights w, an observation group G has probability sum_{e in G} w_e / sum_e w_e. The probability of an observation history is the product of these group probabilities. The nine candidate channels vary the hidden proportions inside READ and GRANT while keeping all five group totals equal. Therefore their observable distributions are identical at every horizon: unlabeled event frequencies yield exactly zero likelihood-ratio evidence and pairwise KL divergence is zero. The runner additionally checks all 15,625 length-six history masses.

The model bank contains 9 channels with READ-high and GRANT-low conditional probabilities independently in {1/3, 1/2, 2/3}. The nominal candidate matches KC02 nominal; the prior assigns it 0.6 mass and each other candidate 0.05. Test conditions:
- nominal, bank candidate 0;
- alias-shift, bank candidate 8, with exactly the same observation probabilities as nominal;
- KC02 shifted distribution, outside the bank, with conditional proportions 3/4 and changed group marginals.

The true channel is used only by the simulated label generator and exact evaluation. In particular, the outside-bank Bayes reference is not available to deployed candidates. The candidate likelihood for a queried final abstract action is conditional on the observed history, so group marginals need not be modeled for the review updates.

## Protocol

Eight matched roots, each with a pool of 192 independently drawn length-four observation histories (repeated histories allowed, each with an independently drawn latent final-action label). Three acquisition policies see the same pool and acquire 64 distinct items in each root: random, predictive binary entropy, and epistemic information gain I(H;Y|o) = H(E_H[p_H]) - E_H[H(p_H)]. No unqueried label is accessed by a selector. Bayes updates use Bernoulli action likelihood. Snapshot budgets 0/4/8/16/32/64.

At every snapshot, enumerate all length-six observation histories, calculate exact distribution-weighted symmetric 0-1 risk, deny recall, false-denial rate and excess risk against the true-channel Bayes decision. Calibration and evaluation horizons are disjoint. All results are toy-model expectations over enumerated histories, averaged over eight independent calibration roots. The oracle is exact for the declared generative law; posterior inference is floating point. No timing or physical memory claims.

The optional review analysis assumes perfect independent terminal-action feedback at evaluation time and preset costs 0.15 and 0.25 per reviewed item. It routes to review when the posterior-predictive error estimate exceeds that cost and reports residual risk and total risk-plus-review-cost. This is a stylized decision-theoretic upper-capability assumption; no claim that a real reviewer can reliably determine action or that symmetric loss is suitable for access control.

## Results

| Channel | True Bayes | Frozen nominal | Prior mixture |
|---|---:|---:|---:|
| nominal | 10.021% | 10.021% | 10.021% |
| alias-shift | 16.079% | 20.566% | 20.566% |
| kc02-shift-outside-bank | 15.876% | 30.120% | 30.120% |

### Mean error by query budget

#### nominal

| Labels | Random | Predictive entropy | Epistemic IG |
|---:|---:|---:|---:|
| 0 | 10.021% | 10.021% | 10.021% |
| 4 | 10.021% | 10.021% | 10.021% |
| 8 | 10.021% | 10.021% | 10.021% |
| 16 | 10.021% | 10.021% | 10.021% |
| 32 | 10.021% | 10.021% | 10.021% |
| 64 | 10.021% | 10.021% | 10.021% |

#### alias-shift

| Labels | Random | Predictive entropy | Epistemic IG |
|---:|---:|---:|---:|
| 0 | 20.566% | 20.566% | 20.566% |
| 4 | 20.566% | 20.041% | 20.023% |
| 8 | 20.499% | 18.948% | 18.893% |
| 16 | 20.439% | 17.236% | 17.236% |
| 32 | 18.297% | 16.377% | 16.675% |
| 64 | 16.878% | 16.079% | 16.377% |

#### kc02-shift-outside-bank

| Labels | Random | Predictive entropy | Epistemic IG |
|---:|---:|---:|---:|
| 0 | 30.120% | 30.120% | 30.120% |
| 4 | 29.435% | 28.064% | 29.394% |
| 8 | 27.888% | 25.658% | 25.038% |
| 16 | 25.390% | 18.907% | 18.088% |
| 32 | 18.907% | 18.088% | 18.088% |
| 64 | 18.088% | 18.088% | 18.088% |

The summary preserves every root's snapshots, query item indices, posterior, error mass, security-class metrics, and idealized review results. Acquisition scores differ in compute; label budgets are matched, wall-clock compute is not. The finite model bank is deliberately small and includes the alias shift; the KC02 shift is outside the bank. An out-of-bank posterior can concentrate without being correctly specified. A prospective experiment should expand or repair the model class using independently sourced labels and asymmetric policy objectives.

## Reproduce

```sh
node research/kernel_compactification/kernel_comp_03.mjs /tmp/kc03.json
cmp /tmp/kc03.json research/kernel_compactification/summary_03.json
```
