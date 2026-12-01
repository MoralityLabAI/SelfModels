# RSI-META-02: archived BPD root reliability audit

This is a read-only retrospective extension of RSI-META-01. It examines existing trained-model root receipts and does not train or edit any model, change a verifier, or authorize an autonomous agent.

## Provenance and reproducibility

Pinned BPD source commit: `25c31aa0dfc2f1a6525de11fea47d299bc221ecc`.

- [FC01 per-root CSV](https://github.com/MoralityLabAI/BPD/blob/25c31aa0dfc2f1a6525de11fea47d299bc221ecc/mechinterp/bpd/experiments/nc09_fixed12/calibration/PER_ROOT_20261118.csv) (Git blob `4d1102de3dda72d17721e3e1d8c6839e6c963c74`)
- [FC05 per-root CSV](https://github.com/MoralityLabAI/BPD/blob/25c31aa0dfc2f1a6525de11fea47d299bc221ecc/mechinterp/bpd/experiments/nc09_fixed12/full_tangent_calibration_fc05/results/FC05_PER_ROOT.csv) (Git blob `53359ce370f996622ace21454a420f847602c9f3`)

From a local BPD checkout, export exact Git bytes:

```sh
git show 25c31aa0dfc2f1a6525de11fea47d299bc221ecc:mechinterp/bpd/experiments/nc09_fixed12/calibration/PER_ROOT_20261118.csv > /tmp/fc01.csv
git show 25c31aa0dfc2f1a6525de11fea47d299bc221ecc:mechinterp/bpd/experiments/nc09_fixed12/full_tangent_calibration_fc05/results/FC05_PER_ROOT.csv > /tmp/fc05.csv
```

From SelfModels:

```sh
node research/rsi_meta_02/audit.js /tmp/fc01.csv /tmp/fc05.csv > /tmp/rsi-meta-02.json
```

The CLI checks the exact Git blob digests. The connector-returned digests matched both pinned sources; the committed pure audit function was executed after read-back and produced an exact parsed-JSON match with receipt.json. Three malformed input mutations (ineligible root, missing root, duplicate root) were rejected. The Node CLI wrapper and repository-wide CI were not executed in this environment.

## Methods

Retain all 59 roots of each original cohort. Check roster, eligibility, finite NLL values, four rank components summing to 12, and nonoverlap of root IDs. FC01 used roots 12000–12058 and FC05 16000–16058. Both are exposed calibration data; no confirmation roots are opened.

A = flat3 minus DP12; D = dose-matched flat3 minus DP12; C = DP12 minus clean; F = DP12 minus flat4; T = rootwise worst absolute deviation of sham NLL from its median. These are archived quantities. FC01's S is median sham minus DP12, FC05's S is mean sham minus DP12, so they are not directly comparable. Differences in cohorts and sham construction prevent causal attribution from this retrospective comparison.

For descriptive cross-cohort prediction, train a Beta(1,1)-smoothed intercept on FC01. Compare it with the source-only rank tuple conditional frequency, shrunk with eight pseudo-observations at the intercept. An unseen tuple falls back to the intercept. Evaluate on FC05 with Brier loss. Targets are A>=0.008, D>=0.006, and joint proxy A>=0.008 & D>=0.006 & C<=0.050 & F<=0.020. These margins are inspired by prior registered aggregate thresholds but the binary per-root proxy is not the registered scientific gate. There is no threshold optimization or selection of roots. The new analysis is exploratory and not preregistered. Paired bootstrap (10,000 test-root resamples, fixed seeds) is conditional on FC01 estimates; it does not account for training-sample uncertainty.

## Results

| Quantity | FC01 | FC05 |
| --- | ---: | ---: |
| Mean A | 0.032142 | 0.033094 |
| Mean D | 0.031963 | 0.034417 |
| Mean T | 0.094400 | 0.020116 |
| Max T | 0.294179 | 0.058184 |
| A > T | 5/59 | 31/59 |
| A margin | 45/59 | 38/59 |
| D margin | 46/59 | 42/59 |
| Joint proxy | 43/59 | 31/59 |

| Target | Intercept Brier | Tuple Brier | Difference (conditional 95% interval) |
| --- | ---: | ---: | --- |
| A margin | 0.24135 | 0.22948 | -0.01187 [-0.03464, 0.01270] |
| D margin | 0.20855 | 0.20057 | -0.00798 [-0.02585, 0.01197] |
| Joint proxy | 0.28773 | 0.30469 | +0.01697 [-0.01554, 0.05172] |

The shared rootwise T summary is lower in FC05. This describes the observed cohorts under their respective sham designs; it is not a randomized effect estimate. A>T is a descriptive comparison and is not a registered test. The rank-only probability table has weak evidence of transfer: intervals include zero for every target. The joint-proxy prevalence changed from 43/59 to 31/59. A 4-4-2-2 tuple had a joint proxy count 16/16 in FC01 and 10/19 in FC05; its smoothed FC01 prediction is 0.907. Small strata and a previously unseen tuple limit inference.

## Disposition

Keep the original FC01 and FC05 pilot-only decisions. This audit neither reopens confirmation nor replaces EvalMath's registered gates. It does not process actual activation tensors or task logits, and it does not establish a new BPD capability or a model-level self-improvement result. The next offline evidence audit would require a new independently frozen cohort and provenance-checked source-side diagnostics, as well as an independent error analysis of the verifier. Retain source and test splits and the repository's simulation boundary.
