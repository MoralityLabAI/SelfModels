# KERNEL-COMP-05: policy-relative disagreement auditing

Offline abstract finite-policy research, building on KC01–04. No actual secrets, syscalls, networks, kernel hooks or production authorization.

## Frozen candidates and protocol

Repeat KC04's 9- and 49-candidate conditional-channel banks on 24 new roots in each of five declared synthetic environments. Fit both on the same 96 actively selected length-four labels from a 256-item pool (base predictive entropy). Freeze both posteriors. Audit using fresh independent length-six labels; the synthetic observable marginal distribution is known exactly and selection can condition on it. The label simulator returns a new independently sampled terminal action. Selection sees observations, masses and frozen decisions only; conditional truth probabilities are reserved for the simulator and exact evaluation.

Loss: false denial costs 1, erroneous allow costs c in {1,2,4,8}. Report normalized expected loss divided by 1+c (for c=1 it is half ordinary error). Allow if predicted P(allow)>c/(1+c), with a 1e-14 floating tie tolerance; exact reference uses integer comparisons. Only the decision threshold changes with c. Evaluation enumerates 15,625 length-six histories per law and uses verified canonical suffix grouping.

## Disagreement identity

Let D+ be base-allow/candidate-deny, D- the reverse, m_j their marginal probabilities and g_j the conditional probability that the candidate action is correct. Then

```
Delta = R_base - R_candidate
      = m_plus*(g_plus - 1/(1+c))
      + m_minus*(g_minus - c/(1+c)).
```

The runner checks the identity for every frozen pair against exact loss masses. For Q=(1-lambda)P+lambda P(.|D), use weight w=P(D)/Q(D) on disagreement samples and zero elsewhere. This is an unbiased paired risk-gain estimator, including lambda=1, since the integrand outside D vanishes. Its single-draw variance is w*E_P[d^2]-Delta^2. If D is empty, Delta=0 and no promotion occurs. Compare uniform, lambda=.75 and lambda=1 at matched independent draws with replacement and checkpoints 8/16/32/64/128/256.

## Conservative gate

For each direction conditional on n_j sampled items, the beneficial-label count is Binomial(n_j,g_j). Compute a one-sided Clopper-Pearson lower endpoint by inverting the binomial tail at .05/(2*6), zero for no successes or no samples. Substitute endpoints into the identity and promote only if the lower bound exceeds zero. Bonferroni guarantees at least 95% simultaneous coverage across six predetermined looks for one fixed pair, cost ratio and proposal, under the independent sampling and known-mass assumptions. It is not a whole-campaign guarantee. The numerical inversion is not interval-arithmetic verified. The gate is separate from KC04's predictive-score procedure, and this frozen fit uses a different budget schedule.

## Final checkpoint: 96 fit + 256 audit labels

| Environment | c | Bayes | Base | Expanded | Uniform audited | Disagreement audited | Uniform promotions | Disagreement promotions | False promotions U/D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nominal | 1 | 5.011% | 5.011% | 5.023% | 5.011% | 5.011% | 0 | 0 | 0/0 |
| nominal | 2 | 5.342% | 5.342% | 5.342% | 5.342% | 5.342% | 0 | 0 | 0/0 |
| nominal | 4 | 5.303% | 5.367% | 5.387% | 5.367% | 5.367% | 0 | 0 | 0/0 |
| nominal | 8 | 3.885% | 3.885% | 3.885% | 3.885% | 3.885% | 0 | 0 | 0/0 |
| in-bank-alias | 1 | 8.040% | 8.272% | 8.272% | 8.272% | 8.272% | 0 | 0 | 0/0 |
| in-bank-alias | 2 | 5.984% | 6.140% | 6.062% | 6.140% | 6.140% | 0 | 0 | 0/0 |
| in-bank-alias | 4 | 3.590% | 3.590% | 3.590% | 3.590% | 3.590% | 0 | 0 | 0/0 |
| in-bank-alias | 8 | 1.995% | 1.995% | 1.995% | 1.995% | 1.995% | 0 | 0 | 0/0 |
| kc02-shift | 1 | 7.938% | 9.044% | 8.261% | 9.044% | 8.906% | 0 | 3 | 0/0 |
| kc02-shift | 2 | 5.292% | 5.292% | 5.292% | 5.292% | 5.292% | 0 | 0 | 0/0 |
| kc02-shift | 4 | 3.175% | 3.175% | 3.175% | 3.175% | 3.175% | 0 | 0 | 0/0 |
| kc02-shift | 8 | 1.764% | 1.764% | 1.764% | 1.764% | 1.764% | 0 | 0 | 0/0 |
| outside-expanded-alias | 1 | 2.696% | 7.920% | 2.696% | 3.567% | 2.696% | 20 | 24 | 0/0 |
| outside-expanded-alias | 2 | 1.797% | 1.797% | 1.797% | 1.797% | 1.797% | 0 | 0 | 0/0 |
| outside-expanded-alias | 4 | 1.078% | 1.078% | 1.078% | 1.078% | 1.078% | 0 | 0 | 0/0 |
| outside-expanded-alias | 8 | 0.599% | 0.599% | 0.599% | 0.599% | 0.599% | 0 | 0 | 0/0 |
| asymmetric-holdout | 1 | 3.246% | 3.246% | 3.246% | 3.246% | 3.246% | 0 | 0 | 0/0 |
| asymmetric-holdout | 2 | 4.039% | 4.186% | 4.061% | 4.186% | 4.061% | 0 | 10 | 0/0 |
| asymmetric-holdout | 4 | 4.674% | 5.351% | 5.015% | 5.351% | 5.241% | 0 | 5 | 0/0 |
| asymmetric-holdout | 8 | 3.576% | 3.576% | 3.693% | 3.576% | 3.576% | 0 | 0 | 0/0 |

At cost ratio 1 on the extreme hidden shift, disagreement auditing promotes 24/24 at 64 audits; uniform promotes 4/24. Exact single-draw estimator variance falls from 0.0393996 to 0.00437031. At ratio 2 on asymmetric holdout, all 10 beneficial pairs are promoted by targeted audit at 256 labels; uniform promotes none. At ratio 4, targeted promotes 5/16, uniform none. Many asymmetric-cost pairs are already decision-equivalent, and the gate correctly has no opportunity to improve them. There is no claim that model bank expansion always improves the policy.

## Reproduce

```sh
node research/kernel_compactification/kernel_comp_05.mjs /tmp/kc05.json
node research/kernel_compactification/compare_json.mjs /tmp/kc05.json research/kernel_compactification/summary_05.json
# optional complete audit traces
node research/kernel_compactification/kernel_comp_05.mjs /tmp/kc05-full.json --full
```

Summary has aggregate metrics plus per-root promotion masks, final counts, gain and confidence bounds. Full runner additionally exports fit indices and all checkpoints. Exact marginal sampling, synthetic teacher labels and independently frozen candidates are essential assumptions; costs are illustrative. Selection compute is unmatched. No real reviewer, kernel latency, physical memory or BPD implementation is tested. The policy selection criterion is a mathematical analogue of analytic pruning.

KC04's previous Node CI ran the script but reported a byte-level JSON difference. The new comparator checks structure and integer values exactly and tolerates only small finite floating-point deviations (1e-12 absolute + relative); it reports the first mismatch. KC01–03 retain byte comparison.
