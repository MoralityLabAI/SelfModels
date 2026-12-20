# KERNEL-COMP-08: asymmetric and correlated teachers; delayed admission

Offline controlled synthetic Bernoulli disagreement strata. No real teachers, sensitive data, networks, kernel hooks or production authorization.

## Confidence contract

For teacher t, f=P(response=1|truth=0), s=P(response=1|truth=1), and q_jt=f+(s-f)g_j for true beneficial-label probability g_j. Errors on shared items are correlated: with probability rho both teachers use the same uniform variate for their Bernoulli error draws; otherwise independent variates. Joint wrong probability is rho*min(e0,e1)+(1-rho)*e0*e1 conditional on each truth class. Gold items are truth-stratified and distinct from audit items. Audit items are consumed once in within-direction arrival order, by one or both teachers. Selection only uses prior responses, available stratum membership and counts. Calibration and audit noise rates agree in six scenarios. A seventh deliberately changes audit-domain rates and is out of contract.

Ten beta-mixture confidence streams (two marginal masses, four gold confusion probabilities, four audit response probabilities), each alpha/10, are intersected over time. If s_lower>f_upper, project g=(q-f)/(s-f) over all eight rectangular corners, clipped to [0,1] with 1e-12 outward padding. Otherwise use [0,1]. Intersect active teacher intervals and propagate signed gain through the KC06 identity. Empty intersections fail closed. A positive lower gain bound stops paid queries. By Ville's inequality and a union bound, simultaneous anytime coverage is at least 95% for a fixed policy pair and method under iid fresh items, predictable assignment, stationary transportable confusion matrices and perfect gold labels. The union bound does not assume independence between teacher streams. Numerical inversion is floating-point, not interval-arithmetic verified. The guarantee does not apply to the mismatch scenario or jointly across the campaign.

## Cost and selection

16 roots per scenario, 7 scenarios, 6 controllers. Each root receives 8192 marginal observations and a separate 8192 audit-pool observations; these are not priced. Teachers cost 1 and 3; gold reference costs 2 per unique gold item, shared for paired gold queries. Gold truth classes are externally supplied by the simulator. Warm start: 16 gold items per truth class and up to 8 audit items per direction per active teacher. Budgets 256/512/1024/2048/4096; maximum block size 16. Pay both teacher prices on paired queries. All controllers stop on first certificate or contradictory intervals. Capped mean cost charges 4096 for noncertifying roots as a reporting convention; actual spend is recorded separately.

Cheap/premium and dual-separate/dual-paired maintain fixed teacher sets. Lazy-paired starts cheap and admits the second teacher after at least 224 paid units if uncertified. Lazy-selective may defer when estimated cheap Youden separation exceeds .70 and lower bound is within .30 certificate widths of zero; if still uncertified at 768 units it admits. Admission triggers paired warm calibration. These are fixed heuristics, not optimized admission decisions.

Greedy planning scores expected certificate-width reduction (75%) plus lower-bound increase (25%) per cost, using a three-point approximation to block count outcomes (smoothed mean and mean +/- one standard deviation, weights 1/2 and 1/4 each). Paired projections use common standardized shifts; this is a planning heuristic, not a fitted joint predictive law. Actual confidence updates use observed integer counts. The more expensive full paired-outcome integration was abandoned after an execution timeout; this is the reduced pilot, not a reproduction of that attempted run. Compute costs are unmatched.

## Results

| Scenario | Method | Certified /16 | False promotions | Coverage failures | Mean first cost | Capped mean cost |
|---|---|---:|---:|---:|---:|---:|
| balanced | cheap | 10 | 0 | 0 | 2910.4 | 3355.0 |
| balanced | premium | 10 | 0 | 0 | 2551.1 | 3130.4 |
| balanced | dual-separate | 9 | 0 | 0 | 3365.3 | 3685.0 |
| balanced | dual-paired | 10 | 0 | 0 | 3019.2 | 3423.0 |
| balanced | lazy-paired | 10 | 0 | 0 | 2897.6 | 3347.0 |
| balanced | lazy-selective | 10 | 0 | 0 | 2897.6 | 3347.0 |
| unequal | cheap | 16 | 0 | 0 | 747.9 | 747.9 |
| unequal | premium | 16 | 0 | 0 | 500.6 | 500.6 |
| unequal | dual-separate | 16 | 0 | 0 | 540.6 | 540.6 |
| unequal | dual-paired | 16 | 0 | 0 | 509.6 | 509.6 |
| unequal | lazy-paired | 16 | 0 | 0 | 841.6 | 841.6 |
| unequal | lazy-selective | 16 | 0 | 0 | 841.6 | 841.6 |
| rare | cheap | 2 | 0 | 0 | 3272.0 | 3993.0 |
| rare | premium | 5 | 0 | 0 | 2857.0 | 3708.8 |
| rare | dual-separate | 4 | 0 | 0 | 2691.0 | 3744.8 |
| rare | dual-paired | 2 | 0 | 0 | 2976.0 | 3956.0 |
| rare | lazy-paired | 2 | 0 | 0 | 2744.0 | 3927.0 |
| rare | lazy-selective | 2 | 0 | 0 | 2744.0 | 3927.0 |
| asymmetric-loss | cheap | 15 | 0 | 0 | 2089.3 | 2214.7 |
| asymmetric-loss | premium | 15 | 0 | 0 | 1600.3 | 1756.3 |
| asymmetric-loss | dual-separate | 16 | 0 | 0 | 1929.0 | 1929.0 |
| asymmetric-loss | dual-paired | 16 | 0 | 0 | 1864.7 | 1864.7 |
| asymmetric-loss | lazy-paired | 15 | 0 | 0 | 2093.9 | 2219.1 |
| asymmetric-loss | lazy-selective | 15 | 0 | 0 | 2083.3 | 2209.1 |
| harmful | cheap | 0 | 0 | 0 | — | 4096.0 |
| harmful | premium | 0 | 0 | 0 | — | 4096.0 |
| harmful | dual-separate | 0 | 0 | 0 | — | 4096.0 |
| harmful | dual-paired | 0 | 0 | 0 | — | 4096.0 |
| harmful | lazy-paired | 0 | 0 | 0 | — | 4096.0 |
| harmful | lazy-selective | 0 | 0 | 0 | — | 4096.0 |
| reversed-quality | cheap | 16 | 0 | 0 | 203.0 | 203.0 |
| reversed-quality | premium | 16 | 0 | 0 | 1507.3 | 1507.3 |
| reversed-quality | dual-separate | 16 | 0 | 0 | 414.0 | 414.0 |
| reversed-quality | dual-paired | 16 | 0 | 0 | 347.0 | 347.0 |
| reversed-quality | lazy-paired | 16 | 0 | 0 | 226.0 | 226.0 |
| reversed-quality | lazy-selective | 16 | 0 | 0 | 203.0 | 203.0 |
| gold-audit-mismatch | cheap | 16 | 16 | 16 | 854.0 | 854.0 |
| gold-audit-mismatch | premium | 16 | 16 | 16 | 1561.6 | 1561.6 |
| gold-audit-mismatch | dual-separate | 15 | 15 | 16 | 1120.0 | 1306.0 |
| gold-audit-mismatch | dual-paired | 16 | 16 | 16 | 1131.0 | 1131.0 |
| gold-audit-mismatch | lazy-paired | 16 | 16 | 16 | 1008.9 | 1008.9 |
| gold-audit-mismatch | lazy-selective | 16 | 16 | 16 | 930.9 | 930.9 |

The mismatch scenario explicitly falsifies naive transport of gold calibration when audit-domain error changes. Shared systematic bias can escape inter-teacher consistency checks. Full output retains every root checkpoint, gold/audit paired counts, paid costs, and admissions. Aggregate summary is checked in CI.

## Reproduce

```sh
node research/kernel_compactification/kernel_comp_08.mjs /tmp/kc08.json
node research/kernel_compactification/compare_json.mjs /tmp/kc08.json research/kernel_compactification/summary_08.json
node research/kernel_compactification/kernel_comp_08.mjs /tmp/kc08-full.json --full
```

Next: independent target-domain gold spot-checks and explicit bounds for calibration transport, with prospective tests of correlated or drifting errors. No deployment or real-model benchmark is implied.
