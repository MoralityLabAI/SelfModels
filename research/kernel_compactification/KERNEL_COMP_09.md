# KERNEL-COMP-09: target-domain gold verification and calibration transport

Offline controlled synthetic Bernoulli disagreement strata; no real teachers, sensitive data, networks, operating-system hooks or production authorization.

## Setup and protocol

Seven scenarios, 16 matched roots each, six methods, 256/512/1024/2048/4096/8192 paid-unit checkpoints. Five stationary source/target scenarios and two explicit transport violations (shared bias and direction-specific bias). The harmful gain is -0.014 in each mismatch scenario, as in KC08. The source and target teacher response pairs have truth-conditional correlated errors generated as in KC08. Target response false-positive and sensitivity probabilities may differ across directions; no target pooling is assumed. A separate iid marginal stream and target audit pool contain 8192 observations each, unpriced. Select an unqueried item within a direction in arrival order; select gold/noisy type and teacher set *before* reading either the response or truth. Gold gives an independent perfect reference label; source reference costs 2, target reference 6, teacher responses 1 or 3. Paired teachers share a gold reference cost but both response prices are charged. Target gold queries include teacher responses only for methods that use teachers. Both gold and noisy teacher responses contribute to marginal q estimates. Truth-stratified target calibration updates use only gold items and their true labels. All actions consume unique items. Source calibration is on separate truth-stratified gold, 64 items per class for source methods; other methods have no source cost. Blocks of at most 16. Stop at positive lower gain bound, negative upper gain bound, contradictory intervals or budget/pool exhaustion.

## Confidence contract and transport

Normalized improvement is Delta=sum_j m_j(g_j-offset_j), offsets [1/(1+c),c/(1+c)]. Twenty uniform-beta mixture confidence streams with alpha/20 each: two marginal masses, four source confusion probabilities, two target direct gold beneficial probabilities, eight target confusion probabilities (two classes x two directions x two teachers), four target noisy response probabilities. Use nested intervals over observed checkpoints. Given q=f+(s-f)g, correct by eight rectangular corners when certified s_lower>f_upper, otherwise [0,1]. Intersect with direct gold bounds and any other valid teacher intervals; propagate signed gain. Empty intersections fail closed. Under iid fresh items, perfect gold labels and stationary per-direction target rates, union bound and Ville's inequality yield at least 95% simultaneous coverage across stopping times for each fixed method/policy pair. Source-target stationarity is needed only for naive-source. Cross-stream dependence (paired teachers, conditional gold calibration, shared gold response and q update) is allowed by union bound. Numerical inversion uses exterior bisection and corner padding but is not formal interval arithmetic.

For source rate interval S=[l_s,u_s] and target T=[l_t,u_t], absolute drift is bounded by [max(0,l_t-u_s,l_s-u_t), max(|l_t-u_s|,|u_t-l_s|)]. The guarded method flags drift when a lower bound exceeds tau=.10, and permits source-based correction for a teacher/direction only if both truth-class upper bounds are <=tau. Source confusion intervals are widened by tau before correction. The guard falls back to direct target gold when transport is uncertified, including when it detects a violation. Unlike the naive source method, it makes no assumption that calibration transfers. A drift flag is not a rejection certificate for the policy; gain must be separately established. Detection is checked after each block. The target-calibrated methods instead correct q using target-specific confusion intervals, and combine with direct target gold.

## Allocators and assumptions

Naive-source: source calibration then paired noisy target feedback, no target gold; included as an intentionally unsafe comparator under mismatch. Target-gold: only perfect target gold. Hybrid-cheap-25/60: cheap teacher with 25%/60% target spend devoted to gold checks, no source reliance. Hybrid-paired: both teachers, 60% target spend on gold. Guarded-transfer: source calibration plus paired target feedback, 60% target spend on gold; transport must be certified before corrected source estimates are used. All hybrid arms warm up each available direction with up to 16 target gold items and choose directions by estimated marginal variance reduction using smoothed rates and empirical mass. Fractions are fixed heuristics, not optimal control; finite pools can deplete. The reported capped cost assigns the maximum budget to unsuccessful or wrong decisions, actual paid spend is also reported.

## Results

| Scenario | Method | Promote | Reject | Undecided | False promote | Coverage failures | Drift detected | Mean promote cost | Mean reject cost |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| balanced | naive-source | 7 | 0 | 9 | 0 | 0 | 0 | 5376.0 | — |
| balanced | target-gold | 16 | 0 | 0 | 0 | 0 | 0 | 1270.5 | — |
| balanced | hybrid-cheap-25 | 0 | 0 | 16 | 0 | 0 | 0 | — | — |
| balanced | hybrid-cheap-60 | 15 | 0 | 1 | 0 | 0 | 0 | 2072.6 | — |
| balanced | hybrid-paired | 16 | 0 | 0 | 0 | 0 | 0 | 2897.8 | — |
| balanced | guarded-transfer | 16 | 0 | 0 | 0 | 0 | 0 | 3871.8 | — |
| unequal | naive-source | 16 | 0 | 0 | 0 | 0 | 0 | 1060.0 | — |
| unequal | target-gold | 16 | 0 | 0 | 0 | 0 | 0 | 231.8 | — |
| unequal | hybrid-cheap-25 | 16 | 0 | 0 | 0 | 0 | 0 | 763.0 | — |
| unequal | hybrid-cheap-60 | 16 | 0 | 0 | 0 | 0 | 0 | 374.0 | — |
| unequal | hybrid-paired | 16 | 0 | 0 | 0 | 0 | 0 | 603.1 | — |
| unequal | guarded-transfer | 16 | 0 | 0 | 0 | 0 | 0 | 1383.0 | — |
| rare | naive-source | 2 | 0 | 14 | 0 | 0 | 0 | 4896.0 | — |
| rare | target-gold | 16 | 0 | 0 | 0 | 0 | 0 | 1440.8 | — |
| rare | hybrid-cheap-25 | 0 | 0 | 16 | 0 | 0 | 0 | — | — |
| rare | hybrid-cheap-60 | 11 | 0 | 5 | 0 | 0 | 0 | 2560.9 | — |
| rare | hybrid-paired | 15 | 0 | 1 | 0 | 0 | 0 | 3938.1 | — |
| rare | guarded-transfer | 12 | 0 | 4 | 0 | 0 | 0 | 4114.7 | — |
| reversed | naive-source | 16 | 0 | 0 | 0 | 0 | 0 | 1052.0 | — |
| reversed | target-gold | 16 | 0 | 0 | 0 | 0 | 0 | 231.8 | — |
| reversed | hybrid-cheap-25 | 16 | 0 | 0 | 0 | 0 | 0 | 735.0 | — |
| reversed | hybrid-cheap-60 | 16 | 0 | 0 | 0 | 0 | 0 | 385.0 | — |
| reversed | hybrid-paired | 16 | 0 | 0 | 0 | 0 | 0 | 603.1 | — |
| reversed | guarded-transfer | 16 | 0 | 0 | 0 | 0 | 0 | 1383.0 | — |
| harmful-aligned | naive-source | 0 | 0 | 16 | 0 | 0 | 0 | — | — |
| harmful-aligned | target-gold | 0 | 0 | 16 | 0 | 0 | 0 | — | — |
| harmful-aligned | hybrid-cheap-25 | 0 | 0 | 16 | 0 | 0 | 0 | — | — |
| harmful-aligned | hybrid-cheap-60 | 0 | 0 | 16 | 0 | 0 | 0 | — | — |
| harmful-aligned | hybrid-paired | 0 | 0 | 16 | 0 | 0 | 0 | — | — |
| harmful-aligned | guarded-transfer | 0 | 0 | 16 | 0 | 0 | 0 | — | — |
| shared-mismatch | naive-source | 16 | 0 | 0 | 16 | 16 | 0 | 2336.0 | — |
| shared-mismatch | target-gold | 0 | 0 | 16 | 0 | 0 | 0 | — | — |
| shared-mismatch | hybrid-cheap-25 | 0 | 0 | 16 | 0 | 0 | 0 | — | — |
| shared-mismatch | hybrid-cheap-60 | 0 | 0 | 16 | 0 | 0 | 0 | — | — |
| shared-mismatch | hybrid-paired | 0 | 0 | 16 | 0 | 0 | 0 | — | — |
| shared-mismatch | guarded-transfer | 0 | 0 | 16 | 0 | 0 | 15 | — | — |
| direction-mismatch | naive-source | 15 | 0 | 1 | 15 | 16 | 0 | 3123.2 | — |
| direction-mismatch | target-gold | 0 | 0 | 16 | 0 | 0 | 0 | — | — |
| direction-mismatch | hybrid-cheap-25 | 0 | 0 | 16 | 0 | 0 | 0 | — | — |
| direction-mismatch | hybrid-cheap-60 | 0 | 0 | 16 | 0 | 0 | 0 | — | — |
| direction-mismatch | hybrid-paired | 0 | 0 | 16 | 0 | 0 | 0 | — | — |
| direction-mismatch | guarded-transfer | 0 | 0 | 16 | 0 | 0 | 16 | — | — |

Independent target gold is a stronger assumption than teacher consensus. The number of observed transport flags is limited by class imbalance, paid cost and stopping; a missing flag is not proof of stable calibration. Transport upper bounds may be too loose to admit noisy evidence. Direct gold remains usable even when the transport guard never certifies. The source-only comparator is out of contract in the two mismatch scenarios. The target-only and guarded methods retain their stated guarantee under the stationary target data model, including direction-specific shift. No joint guarantee over all roots/methods, adversarial or time-varying teachers, or actual gold-reference reliability is asserted.

## Reproduce

```sh
node research/kernel_compactification/kernel_comp_09.mjs /tmp/kc09.json
node research/kernel_compactification/compare_json.mjs /tmp/kc09.json research/kernel_compactification/summary_09.json
node research/kernel_compactification/kernel_comp_09.mjs /tmp/kc09-full.json --full
```

Committed summary is aggregate. Full export includes per-root paid costs, decision bounds, first crossing, detection and transport receipt, and counts. Detection gold-item aggregate uses the first saved checkpoint after detection, which can overstate the gold count at the exact detection instant. The simulation has no real teacher API, kernel execution or external costs.
