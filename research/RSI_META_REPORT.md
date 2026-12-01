# RSI-META: evidence integrity and retrospective diagnostic reliability

**Campaign report | 2026-12-01 | META-01 through META-08**

Evidence frozen at SelfModels `2bc54742af7d39311eec5d6fdcd4c87d89f5578b`. The two scoped CI workflows both passed at this revision: [receipt regression and synthetic CLI integration](https://github.com/MoralityLabAI/SelfModels/actions/runs/46592605030), [Lean certificate replay](https://github.com/MoralityLabAI/SelfModels/actions/runs/46592605028). The work is retrospective, with separately identified synthetic fixtures and independent verification of archived evidence. No model was trained or changed by this campaign.

## 1. Diagnostic calibration under shift

META-01 uses eight independent synthetic roots, 4,096 development worlds per root, and 256 test worlds per root per condition. Six policies each make one nomination and receive one verifier call, for 36,864 candidate evaluations across 6,144 test worlds.

| Policy | Clean verified | Reliability shift | Corrupted probe |
|---|---:|---:|---:|
| Uniform | 22.27% | 23.54% | 24.32% |
| Outcome only | 55.37% | 53.86% | 53.37% |
| Probe only | 54.69% | 48.93% | 11.96% |
| Pooled evidence | 55.62% | 49.76% | 23.49% |
| Context-conditioned | 65.82% | 47.07% | 28.08% |
| Oracle | 91.50% | 92.53% | 92.72% |

Context conditioning gains 10.21 percentage points over pooled evidence on clean data (paired root bootstrap 95% interval 9.18 to 11.08 points). Under the specified reliability shift, its difference is -2.69 points (interval -3.56 to -1.81). In the corrupted-probe condition its absolute verified rate falls to 28.08%, while the outcome-only control remains at 53.37%. The synthetic verifier's perfect false-approval record is an invariant of the fixture. It says nothing about the error rate of a deployed verifier. Equal verifier calls are not a claim of equal training cost.

Evidence: [META-01 receipt](rsi_meta_01/receipt.json).

## 2. BPD archived calibration

META-02 reconciles 59 FC01 and 59 FC05 root records. The average worst-sham contrast T decreases from 0.094400 to 0.020116. The cohorts use different sham constructions, so that 78.7% reduction is descriptive. Their mean A contrast is 0.032142 and 0.033094 respectively.

An exploratory, shrinkage-calibrated rank-tuple predictor was fitted on FC01 and checked on the exposed FC05 cohort. The primary comparison is against the fixed development-intercept baseline:

| Label | Constant Brier | Rank-tuple Brier | Difference, tuple minus constant | Conditional paired bootstrap 95% interval |
|---|---:|---:|---:|---|
| A margin | .24135 | .22948 | -.01187 | [-.03464, .01270] |
| D margin | .20855 | .20057 | -.00798 | [-.02585, .01197] |
| Joint proxy | .28773 | .30469 | +.01697 | [-.01554, .05172] |

All intervals contain zero. The joint proxy's 4-4-2-2 rank tuple had 16/16 successes on the development cohort and 10/19 on the comparison cohort. The fitted probability was .9071. The bootstrap conditions on the existing fit; it omits development-fit uncertainty. These are retrospective, non-confirmatory diagnostics, not evidence of mechanistic causal transfer.

Evidence: [META-02 receipt](rsi_meta_02/receipt.json).

## 3. Recurrence depth and correctness retention

META-03 and META-04 cover 27 archived prediction files, 20,736 predictions, 9 model cells and 768 shared calibration examples. Each depth has 6,912 model-case observations; examples recur across cells, so these observations cannot be treated as independent experimental roots.

| Depth | Correct | Total | Exact accuracy |
|---|---:|---:|---:|
| 8 | 887 | 6,912 | 12.83% |
| 12 | 749 | 6,912 | 10.84% |
| 16 | 504 | 6,912 | 7.29% |

| Comparison | Retained correct | Lost correct | Gained correct | Both wrong | Retention among depth-8 successes |
|---|---:|---:|---:|---:|---:|
| 8 to 12 | 123 | 764 | 626 | 5,399 | 13.87% |
| 8 to 16 | 140 | 747 | 364 | 5,661 | 15.78% |

All 344 depth-8 pointer-chase successes become incorrect at each deeper depth; the deeper depths produce 276 and 121 different correct model-case outcomes respectively. This describes the selected archived cells and exposed calibration suite. It does not establish a general relationship between recurrence depth and reasoning performance.

Independent symbolic label reconstruction covers 896 original calibration labels, including 128 Sudoku examples; the prediction files cover the 768 examples in the three other symbolic families. There are zero mismatches in reconstructed targets or exact flags. The independent reconstruction shares the published task specification with the original generator, and the 2,688 mutation rejections cover three specified fault classes.

Evidence: [META-03 summary](rsi_meta_03/summary.json), [META-04 verifier summary](rsi_meta_04/summary.json).

## 4. Routing evidence boundary

The 113 archived routing rows pass internal hash, label and encoding checks. The 452 routing mutations all fail. Median original prompt length is 170 bytes, payload limit 61 bytes, and 89 prompts are truncated. Total retained byte fraction is 19.25%. Three distinct prompts share an identical encoded input within one environment. No cross-environment label conflicts occur in the archived calibration rows.

The compression result raises an information-loss concern; the archive does not establish that truncation caused any particular model error. Original membership in the eight normalized trajectory files remains unverified.

Evidence: [META-04 routing receipt](rsi_meta_04/routing_receipt.json).

## 5. Historical proof coverage and independent replay

META-05 reconciles 36 declared best/last checkpoint hashes from 18 fits, 12 learned-evaluation-to-best-checkpoint links, and 222 historical proof instances. RAM-02 and RAM-03 vary in grammar, data, backend, architecture and budget; their different historical FC-13 coverage cannot isolate a learned checkpoint effect. On the RAM-03 prospective suite, all five primary policies certify the same eight of twelve theorems.

META-06 independently hashes all 78 tracked certificate source paths. META-07 recompiles all 78 against Lean 4.35.0 and MathCan commit `c84e2025334e9a967c1297425a490f98d5b3d189` on Linux. All compile and reproduce the historical transitive axiom sets. The original hosted run [46583503667](https://github.com/MoralityLabAI/SelfModels/actions/runs/46583503667) produced two evidence archives. META-07B independently checks both ZIP hashes, member rosters, CRCs, 78 compiler-log hashes and marked axiom records, and historical index projections.

| Campaign | Verified sources | Indexed proof instances |
|---|---:|---:|
| RAM-02 | 12 | 65 |
| RAM-03 | 66 | 157 |
| Total | 78 | 222 |

These instances cover 23 distinct qualified theorem names. The axiom audit records 37 certificates using propext alone, 39 using propext and Quot.sound, and two using those plus Classical.choice. Twenty RAM-03 logs contain unused-simp-argument warnings (46 warning lines). The proof compilation and source checks establish acceptance of the archived certificate texts in their pinned dependency context; they do not reconstruct the original searches, prove a new theorem-statement equivalence claim, or verify model weights.

Evidence: [META-05 receipt](rsi_meta_05/receipt.json), [META-06 summary](rsi_meta_06/summary.json), [META-07 hosted summary](rsi_meta_07/hosted_summary.json), [META-07B artifact audit](rsi_meta_07/artifact_audit.json).

## 6. Reproducibility and open evidence

META-08 pins 44 external input identities. The local script checks the eight trajectory files for exact original byte hashes and reconstructs the routing calibration membership using the historical selection procedure. It hashes 36 checkpoint files without loading their weights. The verifier has synthetic routing mutations, checkpoint-status and filesystem tests, and nine full-roster CLI tests. Both scoped workflows passed at the frozen SelfModels revision above.

| Requirement | Verified in campaign | Pending |
|---|---|---|
| Archived routing internal checks | 113/113 | Original source membership, 0/113 externally verified |
| External routing sources | Expected hashes pinned | 0/8 original files checked |
| External checkpoint files | Expected hashes pinned, 12 historical links | 0/36 original byte identities checked |
| Controlled checkpoint-transfer comparison | Historical context and receipt audit only | No controlled inference run |

For local verification, follow [META-08 instructions](rsi_meta_08/README.md). Run the exact branch's verifier with Node 22, preserve its compact JSON receipt outside tracked source files, and report its exit status. Missing inputs are incomplete evidence, and hash mismatches are failures. A successful receipt establishes provenance, not model behavior. No raw trajectory text, model checkpoint, or protected evaluation data need be shared for this step.

## Review conclusions

The observed diagnostic sensitivity, recurrence-depth retention loss and matched native-search coverage warrant caution in interpreting historical improvement claims. The most defensible contribution of this campaign is a reproducible audit of the archived evidence and explicit identification of its scope. The campaign cannot support a claim of achieved recursive self-improvement. Keep the protected evaluation unopened, keep the frozen evidence unchanged, and review the results before changing research claims or merging the draft PR.

Source identities: LoopedTransformers `68eb6f1c2cca99809e83142f6802c429decb6d3a`; the BPD source files and commit are recorded in the META-02 receipt. All cited receipts are relative to this report and frozen at the SelfModels revision identified above.
