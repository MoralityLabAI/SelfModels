# KERNEL-COMP-07: cost-aware certificate allocation with imperfect teachers

Offline controlled Bernoulli disagreement strata, extending KC06-S. No kernel hooks, system calls, network access, actual secrets or production authorization.

## Teacher model and observations

Two disagreement directions have marginal masses m_j and true beneficial-label probabilities g_j. Loss ratios and normalized gain are as in KC05/06:
Delta = sum_j m_j (g_j - offset_j), with offsets [1/(1+c), c/(1+c)].

Teachers independently flip the binary beneficial-label outcome with unknown fixed symmetric error e_t < 1/2. Thus the noisy response probability is q_jt = e_t + (1-2e_t) g_j. Each teacher's gold calibration stream reveals error indicators against independent perfect reference labels. Gold items are distinct from audit items; each audit item is queried once, with one chosen teacher, and taken in arrival order within its direction. No selection inspects unqueried labels. Conditional teacher error is assumed identical on gold and audit items, independent of truth and direction. These strong assumptions deliberately exclude asymmetric, correlated, adversarial, or drifting teachers. One of the six scenarios reverses the nominal price-quality ordering.

Each root receives 8,192 independent marginal observations and a separate 8,192-item audit pool. The two direction masses are estimated from the first stream and held fixed throughout. Pool selection sees direction membership and availability only. The teacher simulator uses true parameters; the allocation algorithm sees only revealed responses and gold errors. Forty new roots per scenario, seven methods, common observation and simulated noise streams. All methods acquire the same unlabeled pools; their cost is tracked as 16,384 observations per root but is not priced. The baseline and adaptive controllers use matched *maximum* paid budgets; actual spend can differ by a final unaffordable block.

## Confidence certificate

Eight anytime confidence sequences: two masses m_j, two teacher flip rates e_t, and four response rates q_jt. Use the uniform-beta mixture likelihood-ratio e-process from KC06, each with error probability alpha/8 = .00625. Intersect confidence sequences over observed checkpoints to obtain nested intervals. Given an interval for q and e with upper e < 1/2, bound g=(q-e)/(1-2e) by evaluating all four rectangle corners and clipping to [0,1]. If upper e reaches 1/2, use [0,1]. Intersect the corrected intervals from all active teachers. Propagate mass and conditional-label intervals through the signed gain formula. If any intersection is empty, fail closed and forbid subsequent promotion in that run.

By Ville's inequality and union bound, coverage is at least 95% across adaptive audit/calibration choices and stopping times for each fixed scenario policy pair and method under the stipulated iid and symmetric-noise model. Separate teacher-direction response subsequences are valid Bernoulli streams because teacher assignment is predictable from past observations and labels, the next within-direction item is unqueried, and noise is independent. This is a mathematical coverage claim under assumptions, not a formal interval-arithmetic verification of the numerical implementation, nor a joint guarantee across the full campaign. The numerical corner calculation includes 1e-12 outward padding. Coverage is checked at all executed block boundaries. Promotion is first crossing of a strictly positive lower gain bound; the run continues for diagnostics.

## Cost model and allocators

Cheap teacher price 1, premium price 3, independent perfect gold reference cost 2 additional units per calibration label. Warm start: 16 gold queries per active teacher and up to eight audit queries per direction per active teacher. Remaining actions are blocks of eight, or fewer when a finite audit stratum is depleted. Paid checkpoints: 256/512/1024/1536/2048 units.

- Balanced-cheap, Neyman-cheap, balanced-premium: single teacher; reserve approximately 25% of paid units for continuing gold calibration, then balance audit counts or use smoothed Neyman-style variance reduction.
- Width-cheap/premium: choose between more gold calibration or an audit direction for one teacher.
- Width-mixed: choose between both gold streams and all teacher-direction pairs.
- LCB-mixed: same choice set but maximize expected lower-bound increase per cost.

Width and LCB methods integrate the expected post-block certificate change over the binomial outcome count using a smoothed plug-in rate (k+.5)/(n+1); divide by paid cost and choose the highest score. Current mass intervals are held fixed for this projection. Impossible projected intersections receive zero credit. The method is greedy, not globally optimal. It cannot use unavailable items. Gold calibration for inactive teachers is not charged or used by single-teacher baselines. Calibration and inference compute costs are not included.

## Results at 2,048 paid units

Promotion counts across 40 roots; mean widths are normalized loss units. Mean first cost is conditional on successful promotion and should be read together with the promotion count.

| Scenario | True gain | Method | Certified | Mean first cost | Final width | Cheap/premium audit labels (mean) |
|---|---:|---|---:|---:|---:|---:|
| balanced-gain | 0.05600 | balanced-cheap | 40 | 722.6 | 0.09723 | 1520.0/0.0 |
| balanced-gain | 0.05600 | neyman-cheap | 40 | 681.8 | 0.09669 | 1520.0/0.0 |
| balanced-gain | 0.05600 | balanced-premium | 39 | 1035.5 | 0.10337 | 0.0/504.0 |
| balanced-gain | 0.05600 | width-cheap | 40 | 783.2 | 0.09665 | 1051.3/0.0 |
| balanced-gain | 0.05600 | width-premium | 40 | 1154.6 | 0.10229 | 0.0/503.6 |
| balanced-gain | 0.05600 | width-mixed | 39 | 1116.7 | 0.10221 | 246.6/381.6 |
| balanced-gain | 0.05600 | lcb-mixed | 37 | 1153.9 | 0.11104 | 156.8/312.4 |
| unequal-mass | 0.10850 | balanced-cheap | 40 | 453.0 | 0.09211 | 1517.0/0.0 |
| unequal-mass | 0.10850 | neyman-cheap | 40 | 427.8 | 0.09211 | 1517.0/0.0 |
| unequal-mass | 0.10850 | balanced-premium | 40 | 265.4 | 0.06671 | 0.0/505.1 |
| unequal-mass | 0.10850 | width-cheap | 40 | 280.6 | 0.09941 | 502.3/0.0 |
| unequal-mass | 0.10850 | width-premium | 40 | 201.8 | 0.07424 | 0.0/345.4 |
| unequal-mass | 0.10850 | width-mixed | 40 | 277.4 | 0.07682 | 82.7/296.3 |
| unequal-mass | 0.10850 | lcb-mixed | 40 | 277.4 | 0.07754 | 77.9/270.8 |
| rare-direction | 0.02768 | balanced-cheap | 40 | 599.3 | 0.05684 | 1516.5/0.0 |
| rare-direction | 0.02768 | neyman-cheap | 40 | 748.0 | 0.05772 | 1519.8/0.0 |
| rare-direction | 0.02768 | balanced-premium | 39 | 996.0 | 0.05957 | 0.0/505.7 |
| rare-direction | 0.02768 | width-cheap | 39 | 756.3 | 0.05598 | 1086.0/0.0 |
| rare-direction | 0.02768 | width-premium | 38 | 1111.0 | 0.05876 | 0.0/475.6 |
| rare-direction | 0.02768 | width-mixed | 39 | 1148.0 | 0.05965 | 187.1/385.4 |
| rare-direction | 0.02768 | lcb-mixed | 30 | 1067.8 | 0.07105 | 121.7/272.4 |
| asymmetric-loss | 0.04267 | balanced-cheap | 40 | 671.1 | 0.06835 | 1273.2/0.0 |
| asymmetric-loss | 0.04267 | neyman-cheap | 40 | 629.2 | 0.06835 | 1273.2/0.0 |
| asymmetric-loss | 0.04267 | balanced-premium | 40 | 698.8 | 0.06757 | 0.0/504.1 |
| asymmetric-loss | 0.04267 | width-cheap | 40 | 781.0 | 0.06969 | 913.9/0.0 |
| asymmetric-loss | 0.04267 | width-premium | 40 | 801.9 | 0.06395 | 0.0/482.1 |
| asymmetric-loss | 0.04267 | width-mixed | 40 | 925.0 | 0.06637 | 143.8/399.7 |
| asymmetric-loss | 0.04267 | lcb-mixed | 39 | 911.2 | 0.07362 | 107.1/371.8 |
| opposed-effects | -0.01400 | balanced-cheap | 0 | — | 0.06990 | 1519.8/0.0 |
| opposed-effects | -0.01400 | neyman-cheap | 0 | — | 0.06999 | 1518.5/0.0 |
| opposed-effects | -0.01400 | balanced-premium | 0 | — | 0.06532 | 0.0/504.0 |
| opposed-effects | -0.01400 | width-cheap | 0 | — | 0.07752 | 502.4/0.0 |
| opposed-effects | -0.01400 | width-premium | 0 | — | 0.06816 | 0.0/391.6 |
| opposed-effects | -0.01400 | width-mixed | 0 | — | 0.07182 | 132.2/269.8 |
| opposed-effects | -0.01400 | lcb-mixed | 0 | — | 0.09383 | 99.8/129.2 |
| reversed-teacher-quality | 0.10850 | balanced-cheap | 40 | 110.0 | 0.05591 | 1517.0/0.0 |
| reversed-teacher-quality | 0.10850 | neyman-cheap | 40 | 100.2 | 0.05591 | 1517.0/0.0 |
| reversed-teacher-quality | 0.10850 | balanced-premium | 40 | 650.0 | 0.10711 | 0.0/505.1 |
| reversed-teacher-quality | 0.10850 | width-cheap | 40 | 86.6 | 0.06627 | 437.1/0.0 |
| reversed-teacher-quality | 0.10850 | width-premium | 40 | 436.4 | 0.10921 | 0.0/328.8 |
| reversed-teacher-quality | 0.10850 | width-mixed | 40 | 218.2 | 0.06853 | 405.9/28.8 |
| reversed-teacher-quality | 0.10850 | lcb-mixed | 40 | 218.2 | 0.07119 | 363.1/24.5 |

## Reproduction

```sh
node research/kernel_compactification/kernel_comp_07.mjs /tmp/kc07.json
node research/kernel_compactification/compare_json.mjs /tmp/kc07.json research/kernel_compactification/summary_07.json
node research/kernel_compactification/kernel_comp_07.mjs /tmp/kc07-full.json --full
```

The committed summary contains aggregate metrics; use --compact for each root's final state and first crossing, or --full for all budget checkpoints. No real teacher API, financial cost, learned security policy, BPD code or kernel is tested. The follow-up should permit asymmetric and shifting confusion matrices, paired calibration, and model-class misspecification checks.
