# RSI-META-01: offline diagnostic reliability audit

Source motivation: Liu et al., [What Improves, Who Drives It](https://arxiv.org/abs/2611.37168). Bibliographic discovery: [Awesome-RSI](https://github.com/DEEP-JLU/Awesome-RSI). This synthetic fixture evaluates diagnostic reliability and retention gates, not recursive self-improvement itself.

## Reproduce
```sh
node research/rsi_meta_01/benchmark.js > /tmp/rsi-meta-01.json
```
No external dependencies, model access, or network operations. Compare parsed JSON with receipt.json. The committed runner was read back and executed in an isolated JavaScript runtime; output exactly matched the committed receipt. Node-specific execution and repository-wide CI were not tested here.

## Protocol
Eight seeds; each seed generates 4,096 clean development worlds and 256 disjoint test worlds per condition (clean, shifted probe reliability, cyclically corrupted probe). Each world has four latent fault categories, two contexts, categorical outcome/probe observations, and fixed per-candidate retention and false-report flags. In clean data the probe accuracy is 0.86 or 0.32 depending on context, the outcome signal is correct with probability 0.58, and the retention flag passes with probability 0.92. Shift changes probe accuracy to 0.42 or 0.62. Corruption rotates the probe category and raises the probability of an untrusted false pass from 0.20 to 0.80. Test worlds are generated independently of development worlds.

Four empirical frequency tables with Laplace smoothing use outcome, probe, pooled evidence, or context plus evidence. Uniform selection and a privileged oracle bracket these policies. All policies have one candidate nomination and one verification call per test world. Training compute and wall-clock time are not matched; the runner refits identical development tables for each condition. The oracle knows the fault but not the retention flag when selecting its action.

A frozen truth predicate accepts a repair only when its nominated category matches the generated fault and the retention flag is true. The untrusted report has no authority over acceptance. Gate false approvals are zero by construction. In particular this is a software fixture test, not a measured real verifier failure rate. There is no executable model editing, autonomous action, or modification of the verifier.

## Findings
| Policy | Clean | Shift | Corrupt |
| --- | ---: | ---: | ---: |
| Uniform | 22.27% | 23.54% | 24.32% |
| Outcome | 55.37% | 53.86% | 53.37% |
| Probe | 54.69% | 48.93% | 11.96% |
| Pooled | 55.62% | 49.76% | 23.49% |
| Context | 65.82% | 47.07% | 28.08% |
| Oracle | 91.50% | 92.53% | 92.72% |

Context minus pooled: clean +10.21 pp (paired root bootstrap 95%: +9.18 to +11.08); shift -2.69 pp (-3.56 to -1.81); corruption +4.59 pp (+0.29 to +8.89). Outcome-only dominates context under both stresses. Context Brier loss deteriorates from 0.422 to 0.679 and 0.966. Under corruption the context arm has 1,200 false positive untrusted reports across 2,048 candidates; the independent synthetic gate rejects them.

## Interpretation and next audit
Evidence-conditioned calibration can look useful in-distribution while being unsafe to trust under changed diagnostic semantics. The synthetic generator intentionally makes the clean contexts differ in probe reliability, so the advantage is a fixture property, not a real BPD result. The eight-root intervals are exploratory. No actual BPD, TRM, LDT, DataGoblin or looped-model intervention has been run. No recursive improvement claim is supported.

Before transferring this protocol to existing offline model traces, freeze development and confirmation splits by task family, keep labels separate from candidate evidence, audit duplicate and leakage boundaries, and measure diagnostic calibration, shift sensitivity, retention failures and measured compute cost. Preserve the repository's explicit offline-simulation scope and human-controlled acceptance of any proposed changes. A real independent verifier needs a separate error analysis, including false acceptance under faulty test coverage. The survey bibliography is a discovery reference only; no paper text has been admitted to a training corpus.
