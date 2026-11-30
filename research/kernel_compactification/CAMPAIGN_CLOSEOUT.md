# KERNEL-COMP 01–27: campaign closeout

The numerical research campaign is closed at KC27. This is independent offline mathematical and abstract-policy work motivated by eBPF-Jev. The draft PR is a research artifact; no operating-system hook, actual credential or secret, network operation, production authorization, actual language-model deployment, or DataGoblin ingestion was performed. The experiment families, widths, seeds and budgets are intentionally bounded. The final manifest records the Git blob hashes of the audited evidence snapshot, not a claim that every historical result was formally verified.

## What the campaign established

| Research block | Result | Evidence |
|---|---|---|
| KC01–04 | Exact behavioral equivalence and observation aliasing can limit what recurrence can infer. KC01 compresses 18 raw states to 8 policy classes. | [KC01](README.md), [KC02](KERNEL_COMP_02.md), [KC03](KERNEL_COMP_03.md), [KC04](KERNEL_COMP_04.md) |
| KC05–10 | Conditional evidence gates can control error under their declared statistical premises. Distribution shift can invalidate them; paired target references and residual certificates are required in the tested shift controls. No campaign-wide error guarantee is implied by per-pair intervals. | [KC06](KERNEL_COMP_06.md), [KC08](KERNEL_COMP_08.md), [KC09](KERNEL_COMP_09.md), [KC10](KERNEL_COMP_10.md) |
| KC11–14 | Exact mathematical representation and proof reuse materially reduce measured Lean checking cost. All 3,072 KC11 labels replayed. KC13 matched 12-weight direct bitset checks: 3.55 vs 91.34 CPU s for 128 proofs. KC14 cached support reduces CPU around 21% at 64 queries/object. Efficient direct exact DP still beats exhaustive proof computation. | [KC11/12 receipt](qualification_11_12.json), [KC13](qualification_13.json), [KC14](qualification_14.json) |
| KC15–16 | Finite-horizon dependency cones preserve permitted future answers; nonlinear behavioral quotients sometimes collapse additional states. Class counts are minimal for the fixed finite domain and observation policy, not a total-memory optimum. | [KC15](KERNEL_COMP_15.md), [KC16](KERNEL_COMP_16.md) |
| KC17–18 | Sampled future-answer supervision failed to establish an advantage over ordinary decision supervision at fixed budget. Minimal class IDs were especially difficult for neural transitions to learn; exact automata dominate reliability and tested total storage. | [KC17](KERNEL_COMP_17.md), [KC18](KERNEL_COMP_18.md) |
| KC19–20 | Strong algebraic priors and exact probes permit complete identification in bounded operator families. Shift family recovered with four natural examples/action, but the prior contained the generator. KC20 active synthesis is inexpensive within its bank, yet exhaustive independent verification still costs every input. | [KC19](KERNEL_COMP_19.md), [KC20](KERNEL_COMP_20.md) |
| KC21–22 | Verified structural polynomial assumptions allow smaller probe families; colored designs attain the dimension lower bound for all 35 tested independent-dictionary configurations. Higher-order hidden terms evade unjustified degree assumptions. Direct source normalization is cheaper than rank certificates for the tested source-known pairs. | [KC21](KERNEL_COMP_21.md), [KC22-S](KC22_COLORED.md), [CPU receipt](qualification_22.json) |
| KC23–24 | Domain invariance enables reusable arbitrary-depth block proofs and exact cycle reduction. At width16/depth2, flat normalization 136.90 CPU s vs 2.81 compositional; cycle proofs completed at depth4096 when direct Lean evaluation overflowed. No hardware or end-to-end inference latency claim. | [KC23 CPU receipt](qualification_23.json), [KC24 CPU receipt](qualification_24.json) |
| KC25 | Global finite contraction/error checks and invariant observation balls support abstaining approximate halting: 26,650 accepted repeated evaluations, zero future observation errors; empirical residuals alone fail under extrapolation. | [KC25](KERNEL_COMP_25.md), [results](summary_25.json) |
| KC26 | Arbitrary switched-path safety requires closed observation regions. Four-step lookahead can miss eventual changes, including slow drift with a 128-step distinguishing path. Overapproximated uncertainty reduces coverage. | [KC26](KERNEL_COMP_26.md), [results](summary_26.json) |
| KC27 | Verified signed error buckets recover coverage lost by symmetric uncertainty bounds. The shift family reaches all 1,024 roots with width16 buckets and 288 bits of endpoint metadata, using complete-domain calibration. Across 240 configurations, 54,272 admitted root/configuration pairs and 13,947,904 future observation checks have no mismatches. A frozen representative full-domain Lean certificate checks entry within two steps and all subsequent actual paths. | [KC27](KERNEL_COMP_27.md), [results](summary_27.json), [concrete certificate](KC27Extrapolation.lean) |

## Recommended interpretation

A recurrence should be described by its state domain, permitted actions, observation policy and certificate contract. The smallest abstract state is relative to that contract. Learning may help discover a representation or propose a transition, but the accepted result requires a checker appropriate to the declared model class: finite equivalence, structural normal form, closed invariant, verified approximation bound, or conditional statistical evidence. For a known simple exact operator, the exact algorithm is often superior to a learned approximation.

Where an exact representation exists, compare its construction, verification, lookup and storage costs with the neural alternative, including shared tables, model weights and metadata. In the learned experiments, minimal bits did not imply learnable codes. In the certificate experiments, fewer observations did not imply lower CPU time. In the halting experiments, observation stability did not imply state equality; a certificate scoped to one recurrence and observation cannot automatically be transported to arbitrary other actions.

## Qualification and limits

- KC01–24: all 14 workflow groups completed successfully at commit d60d3b5 (2026-11-30). The full CPU receipts for KC23 and KC24 include resource failures: one flat-normalization timeout and six direct-evaluation stack overflows. These failed baseline cells are not proofs or successful timings.
- KC25–27: numerical calculations executed and committed; pinned Lean qualification is pending at the audited snapshot; see linked CI. The first CI run reproduced the numbers but found two proof-elaboration/parser issues (trajectory addition and a reserved identifier), corrected in subsequent commits. The final workflow additionally checks the full-domain representative extrapolation proof; see the latest run rather than assuming success.
- All formal results refer to their Lean definitions and hypotheses. The JS implementations, optimizer, training distributions, numerical error calibration, ranking algorithms and every empirical trace are not universally mechanized. Finite receipts and general theorems have different evidence scopes.
- Counts across repeated roots, budgets and depths are deterministic checks and should not be interpreted as independent samples or generalized reliability estimates.
- Full-domain validation, discovery, planning, training, memory and runtime overhead have separate costs. The proof-of-concept does not establish a practical advantage over direct exact simulation for arbitrary mathematical tasks or production systems.

The finite campaign stops at KC27. The reports and `campaign_manifest.json` constitute the handoff; no new research stage is required to complete the present thread. No claim is made that all research questions in the broader field are exhausted.

## Reproduction

Use Node 22 and pinned Lean 4.19.0. Each stage report and the repository workflows give its exact invocation. For the final extension:

```sh
node research/kernel_compactification/kernel_comp_25_26.mjs /tmp/kc25.json /tmp/kc26.json
cmp /tmp/kc25.json research/kernel_compactification/summary_25.json
cmp /tmp/kc26.json research/kernel_compactification/summary_26.json
node research/kernel_compactification/kernel_comp_27.mjs /tmp/kc27.json
cmp /tmp/kc27.json research/kernel_compactification/summary_27.json
cat research/kernel_compactification/KC25Halting.lean research/kernel_compactification/KC26Switched.lean research/kernel_compactification/KC26Receipts.lean research/kernel_compactification/KC27Entry.lean research/kernel_compactification/KC27Extrapolation.lean > /tmp/KC27.lean
lean /tmp/KC27.lean
```

Audited evidence snapshot: ef05cd1449800f3b39cd604d18372423140a452c. Final manifest records files as they existed in that snapshot; the closeout files themselves are added afterward. PR #11 remains draft.

## Subsequent qualification and gym handoff

KC25–27 passed the complete numerical reproduction and Lean workflow at commit ad6cf2a ([CI run 46396879132](https://github.com/MoralityLabAI/SelfModels/actions/runs/46396879132)). The final fix replaced an unavailable tactic in the KC26 maximality proof with explicit cases. This supersedes the earlier pending qualification snapshot. See [qualification_25_27.json](qualification_25_27.json). The executable [KC-GYM-01](gym/README.md) packages nine task families and frozen public splits, with 1,944 reference acceptances and 1,944 corruption rejections in the authoring receipt. No learned-model rollouts or training ingestion have been performed.
