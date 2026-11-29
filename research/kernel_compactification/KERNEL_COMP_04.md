# KERNEL-COMP-04: audited hypothesis-bank expansion

Offline finite-policy research building on KC01–03. All observations, actions and feedback are synthetic abstract symbols. No real credentials, syscalls, networks, kernel instrumentation or production authorization.

## Hypothesis construction

KC03's nine channels vary the hidden conditional READ-high and GRANT-low proportions independently over {1/3, 1/2, 2/3}. The deterministic expansion rule enriches each axis with {1/8, 1/4, 3/4, 7/8}, then takes their Cartesian product. This generates 40 new candidates and 49 total. All candidates share the nominal observation marginals; the inference target is the conditional distribution of the final action. The expansion lattice is fixed ahead of evaluation; it is a bounded structured search, not unrestricted invention of new policy grammars.

The base prior is KC03's 0.6 on nominal plus 0.05 each for eight other candidates. The expanded prior preserves 75% of that distribution and assigns 25% uniformly to new candidates. The shadow expanded posterior is maintained throughout fitting, so this tests gated promotion, not a reduction in hypothesis-search compute.

Five declared test laws: nominal, original in-bank alias, KC02 shift (outside base, inside expanded conditional bank despite different observation marginals), extreme observation-alias shift with conditional ratios 0.9/0.9 (outside both), asymmetric holdout with 5/6 and 1/6 (outside both). These are synthetic conditions chosen by the experiment designer, not real workload samples.

## Matched budgets and independent audit

12 roots per condition. The three arms share each root's calibration pool (384 independent length-four histories) and separate audit pool (64 independent length-four histories). Each observation history has an independently drawn latent final-action label, so repetitions are allowed. Active training queries maximize the base posterior predictive entropy, inspecting observations only. The selected label is supplied to both base and expanded Bayesian fits. Every cumulative label budget B in 8,16,32,64,128,256 spends 3B/4 labels fitting and B/4 on auditing. No audit label is used for parameter fitting.

At each checkpoint, the candidate posteriors are frozen for a fresh audit block. Accumulate the difference of log predictive scores, in bits, across blocks. The adaptive arm uses the expanded bank when the accumulated score advantage is at least two bits, otherwise it uses the base. The gate is reversible and the first promotion budget is recorded. The threshold is a chosen heuristic for paired out-of-sample scoring; repeated looks, predictive estimation and misspecification mean it is not a calibrated false-promotion guarantee or a formal Bayes factor. Both comparators reserve identical audit labels even if their policy does not need them. Shadow computation is extra, so this is a label-matched comparison rather than a compute-matched one.

Test decisions use symmetric 0-1 loss, deny on ties, with exact distribution-weighted risk over all 15,625 length-six observation histories. Independent full filters verify a history canonicalization (drop OTHER and all events preceding the most recent RESET). This reduces repeated evaluation to 1093 keys while preserving exact risk masses; all models are evaluated on the same distribution. Report risk, excess risk, recall, false-denial rate, Brier score, logarithmic loss and decision disagreement with the true-channel Bayes oracle. Posteriors and predictive scores use floating point; oracle masses are exact integers. No deployment or speed claims.

## Results

| Channel | Oracle | Frozen nominal | Base at 256 | Expanded at 256 | Audited at 256 | Promotion rate |
|---|---:|---:|---:|---:|---:|---:|
| nominal | 10.021% | 10.021% | 10.021% | 10.072% | 10.021% | 0.000% |
| in-bank-alias | 16.079% | 20.566% | 16.079% | 16.079% | 16.079% | 0.000% |
| kc02-shift | 15.876% | 30.120% | 18.088% | 15.876% | 17.904% | 8.333% |
| outside-expanded-alias | 5.392% | 31.675% | 15.840% | 5.392% | 7.133% | 83.333% |
| asymmetric-holdout | 6.492% | 6.492% | 6.492% | 6.492% | 6.492% | 8.333% |

### nominal

| Total labels | Fit | Audit | Base risk | Expanded risk | Adaptive risk | Promoted | Mean audit score advantage (bits) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 10.021% | 10.021% | 10.021% | 0.000% | 0.000 |
| 8 | 6 | 2 | 10.021% | 10.021% | 10.021% | 0.000% | -0.030 |
| 16 | 12 | 4 | 10.021% | 10.072% | 10.021% | 0.000% | -0.017 |
| 32 | 24 | 8 | 10.021% | 10.072% | 10.021% | 0.000% | -0.067 |
| 64 | 48 | 16 | 10.021% | 10.021% | 10.021% | 0.000% | -0.067 |
| 128 | 96 | 32 | 10.021% | 10.021% | 10.021% | 0.000% | -0.029 |
| 256 | 192 | 64 | 10.021% | 10.072% | 10.021% | 0.000% | -0.166 |

### in-bank-alias

| Total labels | Fit | Audit | Base risk | Expanded risk | Adaptive risk | Promoted | Mean audit score advantage (bits) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 20.566% | 20.566% | 20.566% | 0.000% | 0.000 |
| 8 | 6 | 2 | 19.507% | 17.964% | 19.507% | 0.000% | 0.072 |
| 16 | 12 | 4 | 17.729% | 17.827% | 17.729% | 0.000% | 0.088 |
| 32 | 24 | 8 | 17.248% | 17.319% | 17.248% | 0.000% | -0.024 |
| 64 | 48 | 16 | 16.278% | 16.434% | 16.278% | 0.000% | 0.015 |
| 128 | 96 | 32 | 16.079% | 16.079% | 16.079% | 0.000% | 0.020 |
| 256 | 192 | 64 | 16.079% | 16.079% | 16.079% | 0.000% | -0.019 |

### kc02-shift

| Total labels | Fit | Audit | Base risk | Expanded risk | Adaptive risk | Promoted | Mean audit score advantage (bits) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 30.120% | 30.120% | 30.120% | 0.000% | 0.000 |
| 8 | 6 | 2 | 27.795% | 23.723% | 27.795% | 0.000% | 0.091 |
| 16 | 12 | 4 | 22.248% | 18.450% | 22.248% | 0.000% | 0.156 |
| 32 | 24 | 8 | 18.088% | 17.351% | 18.088% | 0.000% | 0.149 |
| 64 | 48 | 16 | 18.088% | 16.244% | 18.088% | 0.000% | 0.199 |
| 128 | 96 | 32 | 18.088% | 16.613% | 18.088% | 0.000% | 0.030 |
| 256 | 192 | 64 | 18.088% | 15.876% | 17.904% | 8.333% | 0.730 |

### outside-expanded-alias

| Total labels | Fit | Audit | Base risk | Expanded risk | Adaptive risk | Promoted | Mean audit score advantage (bits) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 31.675% | 31.675% | 31.675% | 0.000% | 0.000 |
| 8 | 6 | 2 | 17.150% | 7.102% | 17.150% | 0.000% | 0.170 |
| 16 | 12 | 4 | 15.840% | 6.262% | 15.840% | 0.000% | 0.481 |
| 32 | 24 | 8 | 15.840% | 5.392% | 14.098% | 16.667% | 0.766 |
| 64 | 48 | 16 | 15.840% | 5.392% | 11.486% | 41.667% | 1.640 |
| 128 | 96 | 32 | 15.840% | 5.392% | 8.874% | 66.667% | 2.932 |
| 256 | 192 | 64 | 15.840% | 5.392% | 7.133% | 83.333% | 6.467 |

### asymmetric-holdout

| Total labels | Fit | Audit | Base risk | Expanded risk | Adaptive risk | Promoted | Mean audit score advantage (bits) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 6.492% | 6.492% | 6.492% | 0.000% | 0.000 |
| 8 | 6 | 2 | 6.508% | 7.295% | 6.508% | 0.000% | -0.000 |
| 16 | 12 | 4 | 6.492% | 6.492% | 6.492% | 0.000% | 0.007 |
| 32 | 24 | 8 | 6.492% | 6.492% | 6.492% | 0.000% | 0.031 |
| 64 | 48 | 16 | 6.492% | 6.492% | 6.492% | 0.000% | 0.017 |
| 128 | 96 | 32 | 6.492% | 6.492% | 6.492% | 8.333% | 0.459 |
| 256 | 192 | 64 | 6.492% | 6.492% | 6.492% | 8.333% | 0.482 |

Full JSON includes paired-root snapshots and training query indices. The expanded prior can alter decisions even at budget zero; inspect the fixed expanded comparator to separate this from learned repair. Improvement in predictive scores need not imply improved thresholded decisions, especially when the policy is misspecified. A useful follow-up would gate on independently validated asymmetric decision risk as well as predictive likelihood, and explicitly account for compute and reviewer quality.

## Reproduce

```sh
node research/kernel_compactification/kernel_comp_04.mjs /tmp/kc04.json
cmp /tmp/kc04.json research/kernel_compactification/summary_04.json
```
