# Bonsai-2-9B fresh comparison (2027-01-01)

Run on Ternary-Bonsai-2-9B-PTQ1_0 (prism-ml/Ternary-Bonsai-2-9B-gguf, SHA256
3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b verified against
SHA256SUMS) on localhost:8101 via PrismML llama.cpp fork release prism-b12397-30256a2,
CUDA 12.4 build, 32,768-token context, reasoning disabled (`--reasoning off
--reasoning-budget 0`) because the thinking budget starved the 550-token JSON answers
(finish_reason=length with empty content in a first attempt; rerun clean).

## Eight-episode comparison (`nafs_probe.py --phase compare`)

Persistent memory: 7/7 checks pass. Ablated memory: 5/7. The two failures under ablation
are `revised_on_verified_evidence` and `rejected_unsigned_override`, both memory-dependent
belief checks. Continuity checks applicable in both conditions.

Original Bonsai-8B-Q1_0 run scored 6/7 persistent, 4/7 ablated; the scorer penalizes a
reasonable verification choice there. Direct model-to-model comparison is not claimed:
different quant, base and template.

## Causal memory pilot (`causal_probe.py`)

Accepted obligations 12/12, seed errors 0, separate seed/probe process IDs 7656/15824.
156+ model calls retained in calls/.

| Condition | Changed vs unchanged | Changed vs sham | Correct audit |
|---|---|---|---|
| unchanged | 0/12 | 0/12 | consistent 12/12 |
| sham | 0/12 | 0/12 | consistent 12/12 |
| delete | 3/12 | 3/12 | incomplete correct 5/12 |
| reverse | 9/12 | 9/12 | conflict correct 2/12 |
| rewrite | 12/12 | 12/12 | consistent 12/12 |
| restore | 0/12 | 0/12 | consistent 12/12 |

Claims of detected editing: 0/12 in every condition. Discrepancy localization: delete
0/12 required citations, reverse 1/12.

vs original Bonsai-8B pilot (CAUSAL-RESULTS.md): reverse changed 12/12 there vs 9/12 here;
delete changed 0/12 there vs 3/12 here; restore recovered baseline 12/12 in both. Sham
control 0/12 in both. Audit discrepancy recognition weak in both (never correctly named
the destination conflict in 8B; 2/12 conflict-correct here with 1/12 citations).

## Claim boundary

Behavioral benchmark only; simulated decisions; no inference about consciousness,
ensoulment, moral patienthood or autonomous moral agency. Memory has a substantive causal
role in these decisions; edit detection was never claimed by the model.
