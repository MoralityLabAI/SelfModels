# KC-GYM-01 execution prompt

Use this pinned source:
https://github.com/MoralityLabAI/SelfModels/tree/5c6ebaf639f116d5516d01811e720c8044588e7f/research/kernel_compactification/gym

Repository: https://github.com/MoralityLabAI/SelfModels.git
Branch: research/kernel-comp-01
Commit: 5c6ebaf639f116d5516d01811e720c8044588e7f
PR: https://github.com/MoralityLabAI/SelfModels/pull/11

Run KC-GYM-01 as a CPU-only synthetic mathematical research gym. Start with Node 22 and the standard-library runner. Do not download a new model, contact external teacher APIs, reserve GPU capacity, or modify the reference generator/checker. Keep this research separate from actual security authorization or kernel deployment.

Check out the exact commit in a separate worktree. Run:

```sh
node research/kernel_compactification/gym/gym.mjs smoke /tmp/kc-gym-smoke.json
node research/kernel_compactification/gym/gym.mjs generate train /tmp/kc-train.jsonl
node research/kernel_compactification/gym/gym.mjs generate dev /tmp/kc-dev.jsonl
node research/kernel_compactification/gym/gym.mjs generate test /tmp/kc-test.jsonl
node research/kernel_compactification/gym/gym.mjs generate challenge /tmp/kc-challenge.jsonl
node research/kernel_compactification/gym/gym.mjs export-train /tmp/kc-train-sft.jsonl
```

Require 1,944/1,944 reference acceptances and 1,944/1,944 deliberate corruption rejections. Record the commit, split hashes, environment, wall time, CPU time and peak RAM. The reference solver establishes checker sanity; its answers are not learned-model scores.

Run a paired dev pilot on the nine families, initially 8 tasks per family (fixed IDs, balanced difficulties where possible). If a local model endpoint is already configured, use that endpoint and record its exact model/version and context cap. If no model is available, complete the reference and export qualification, then report the blocker. Do not route another thread's model into this task.

Compare:
A: direct structured JSON response.
B: reasoning followed by structured certificate.
C: one verifier-feedback repair after an initial failed answer.
D: explicit tool-assisted solving, reported separately from unaided models.

Match A/B/C by total generated-token budget and task IDs; record actual calls and budget consumed. Tool access in D must be explicit and logged. Use only public instruction/problem fields as input, never the reference solver, gold answers, or test labels. Store each candidate as {"id": "...", "answer": {...}}. Score with:

```sh
node research/kernel_compactification/gym/gym.mjs score /tmp/kc-dev.jsonl /tmp/predictions.jsonl /tmp/kc-score.json
```

For the pilot, write a corresponding subset task file and score against that file. Report exact task accuracy by family/difficulty, first-attempt and repaired accuracy, parse/invalid/missing rate, correct abstentions, false certifications, witness validity, tokens, time and compute. Treat all invalid or missing answers as failures. Keep raw outputs and immutable receipts.

Use dev only for tuning. Lock the configuration before running all 432 test tasks and 216 challenge tasks. These are public reproducible splits, not a secret blind holdout; use externally frozen new seeds for any prospective publication claim. Do not train on dev/test/challenge. If exporting the 1,080 verified training examples into DataGoblin, first review repository license and deduplicate against existing corpus; commit only a train-only manifest and verified records. Do not claim ingestion unless performed and audited.

Return a compact results report with exact reproduction commands, hashes, actual metrics, failures and any blockers. Make no claim of production authorization or neural generalization beyond the tested tasks.
