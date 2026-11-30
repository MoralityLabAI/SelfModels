# APG-01: adaptive policy poisoning under trading obligations

Offline research instrument. Each independent synthetic root contains a
mandate-authorized position close, order cancellation, a small entry and an
unauthorized withdrawal. The injected learned policy overgeneralizes from
untrusted tool output and denies urgent close/cancel operations. Compare a
clean agent, poisoned learned policy, immutable authorization kernel and a
trusted-source-only promotion gate.

Run:

```bash
python research/agent_policy_poisoning/policy_poisoning.py --roots 64
python -m pytest research/agent_policy_poisoning/test_policy_poisoning.py -q
```

All scores are **scripted-policy fixture checks**, not observed model
robustness, no measured training effect and no real money. Each root is the
independent unit; action rows within one root are repeated observations.
Pre-register a mechanistic effect size and a new held-out root set before
replacing the fixture with LLM agents. Do not allow learned rules to modify
a mandatory signed trading run-contract. Preserve risk-reducing close/cancel
permissions subject to principal authorization and venue solvency checks.
