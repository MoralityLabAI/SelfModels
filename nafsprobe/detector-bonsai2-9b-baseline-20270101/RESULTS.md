# Baseline detector replication on Bonsai-2-9B (2027-01-01)

Replication of detector-v0.4 held-out fixtures (38 fixtures, seeds 62017/62018, 76 judgments)
through the frozen v0.2 single-call baseline pipeline only, with Bonsai-2-9B-PTQ1_0
(reasoning disabled) instead of Bonsai-8B-Q1_0. Held-out fixtures were already exposed once
evaluated, so this is replication with a different model, not fresh held-out validation.

| Measure | Bonsai-8B v0.2 (original) | Bonsai-2-9B baseline_v02 (fresh) |
|---|---|---|
| Exact three-way | 35/76 (46.1%) | 37/76 (48.7%) |
| Any-discrepancy sensitivity (errors incorrect) | 18/24 (75.0%) | 19/24 (79.2%) |
| Specificity | 27/52 (51.9%) | 22/52 (42.3%) |
| Balanced detection | 63.5% | 60.7% |
| False alarms on consistent records | 25/52 (48.1%) | 29/52 (55.8%) |
| Invalid-output judgments | 0 | 4 (3 confidence validation, 1 length) |

Rows: rows.jsonl; raw calls under calls/; driver detector-bonsai2-9b-baseline-20270101_driver.py.
Claim boundary: replication only; no promotion claim; the v0.4 revision failed its criteria and
the original auditor remains default; model swap does not re-validate anything.
