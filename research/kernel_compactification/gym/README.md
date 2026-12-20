# KC-GYM-01: certified recurrence and compactification

A standalone CPU-only mathematical gym derived from KC01–27. Node 22, standard library only, no model download, API key, GPU, credentials, real kernel events or network access. All tasks are synthetic. A candidate solver sees only the task instruction and public problem data. Answers are structured JSON; the checker recomputes exact finite mathematical conditions rather than trusting prose, model confidence or a self-reported proof.

## Curriculum and benchmark

Nine task families, three difficulty levels, four frozen splits. Train: 1080; dev: 216; test: 432; challenge: 216; total 1944. Seeded generators reject exact duplicate public problem payloads across splits. Challenge increases family-specific state widths, weights, horizon or graph sizes. These are reproducible public procedural splits; they are not secret or adversarially contamination-proof, and no cross-family semantic-dedup claim is made. Freeze a separate private prospective seed externally for a publishable blind evaluation. Within this version, do not change the generator, split, oracle or checker to improve model scores.

| Family | Contract |
|---|---|
| cone | Exact dependency cone, packed initial support and terminal query bits |
| equivalence | All bounded continuations or a shortest distinguishing history |
| synthesis | Unique / ambiguous / inconsistent bounded semantic operator bank; witnesses for ambiguity |
| rank | Shared GF(2) full-rank probes at the dictionary dimension lower bound |
| orbit | Minimal observation preperiod and period, depth reduction and exact readout |
| invariant | Maximal stable observation region; shortest failure path for unsafe root |
| entry | Earliest universal entry into a forever-stable observation region or abstain |
| halt | Checked invariant-ball radius and observation margin, or abstain |
| gate | Exact signed interval arithmetic and promote/reject/undecided |

For equivalence, reference BFS uses bitsets and the checker independently enumerates bounded continuations with explicit subset sums. Invariant reference reverse BFS is checked with synchronous fixed-point elimination; entry reference backwards labels are checked via forward reachable sets. The rank checker independently checks full GF(2) column rank rather than trusting the proposed probe count. Orbit validation checks period and minimality on a sufficient finite trajectory; synthesis checks semantic classes by exhaustive bounded enumeration and explicit program replay. Cone checker uses explicit sums. Halting and gate check integer inequalities and corners. Some shared semantics are intentional, so this is a finite executable verifier, not a fully independent or formally verified implementation. Lean theorems from the campaign justify the abstract contracts but are not automatically generated for every gym instance.

## Run locally

```sh
node research/kernel_compactification/gym/gym.mjs smoke /tmp/kc-gym-smoke.json
node research/kernel_compactification/gym/gym.mjs generate train /tmp/kc-train.jsonl
node research/kernel_compactification/gym/gym.mjs generate dev /tmp/kc-dev.jsonl
node research/kernel_compactification/gym/gym.mjs generate test /tmp/kc-test.jsonl
node research/kernel_compactification/gym/gym.mjs generate challenge /tmp/kc-challenge.jsonl
node research/kernel_compactification/gym/gym.mjs solve /tmp/kc-dev.jsonl /tmp/kc-oracle-dev.jsonl
node research/kernel_compactification/gym/gym.mjs score /tmp/kc-dev.jsonl /tmp/kc-oracle-dev.jsonl /tmp/kc-oracle-dev-score.json
node research/kernel_compactification/gym/gym.mjs export-train /tmp/kc-train-sft.jsonl
```

A candidate prediction file has one JSONL record per task: {"id":"<task id>","answer":<JSON object>}. Score returns exact success, missing predictions, per-family and difficulty results, and failed IDs. Duplicate/unknown IDs are errors. No partial credit in primary score. Invalid or missing predictions fail. Abstention is correct only on a task whose mathematical answer is abstain. Gate decisions are interval algebra, not statistical validation.

The reference solver is a verifier sanity baseline, not a competitive learned score. Never include its dev/test/challenge answers in the learner prompt or training export. Only the train split is exported as SFT messages, with provenance and verifier status; repository-license review and external deduplication required before ingestion. No data has been uploaded to a training repository.

## Agent protocol

1. Run smoke and verify exact receipt. Freeze the git commit and split hashes; use only task instructions and problem data as learner inputs.
2. Run direct JSON-answer baseline. Then test scratchpad, structured certificate synthesis, and explicit abstention / repair with matched calls, context, decoding budget and task IDs. Report verified accuracy on every family, invalid/parse rate, coverage by valid abstention, exact witness validity, latency and CPU/RAM. Never count failed attempts as successes.
3. Train on verified train examples only; use dev for tuning. Lock configuration before test and challenge. Use no gold test outputs or hidden reference-solver execution in the model context. Tool-assisted solver must be reported as its own arm, with exact tool budget.
4. Save raw outputs and immutable receipts. A model's answer is a proposal; the exact checker is the authority. No real-world security or deployment claim.

## Authoring receipt

1944/1944 reference answers accepted; 1944/1944 deliberately mutated answers rejected; all null answers rejected; no exact duplicate public problem payloads. The deterministic Node reproduction workflow compares the smoke receipt byte-for-byte. Model rollouts and real hardware benchmarks are unrun.
