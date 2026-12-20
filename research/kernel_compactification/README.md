# KERNEL-COMP-01: policy-relative recurrent state compactification

**Campaign completed through KC27.** See the [campaign closeout](CAMPAIGN_CLOSEOUT.md) and [evidence manifest](campaign_manifest.json) for the complete research series, qualification status and limitations. The original KC01 report is retained below.

**Scope:** offline, abstract synthetic permission events only. No kernel integration, actual secrets, network actions, system calls, offensive workflows, or production authorization. The project is inspired by [eBPF-Jev](https://github.com/alesha-pro/llm.asm/tree/main/05-ebpf-jev); this is an independent toy model, with no upstream code copied.

## Formal model

Raw state is (sensitivity, grant, audit) in {0,1,2} × {0,1,2} × {0,1}. Start at (0,0,0). An abstract request is allowed iff sensitivity <= grant. READ1 and READ2 increase sensitivity; GRANT1/2 set grant level; TICK reduces grant by one down to zero; RESET clears sensitivity and grant; NOTE toggles an audit bit; FORK preserves state. These are invented symbols with no operating-system semantics.

Define history equivalence by equality of the request decision after every possible finite continuation. Compute the coarsest stable Moore partition over all reachable states by refinement. Exhaustively check the output and transition homomorphism and find a distinguishing suffix for every distinct quotient pair using pair-graph BFS. This establishes minimality for this finite policy.

## Reproducibility

Node >= 20, standard library only:

```sh
node research/kernel_compactification/kernel_comp_01.mjs /tmp/kernel_comp_01_summary.json /tmp/kernel_comp_01_train.jsonl
cmp /tmp/kernel_comp_01_summary.json research/kernel_compactification/summary.json
cmp /tmp/kernel_comp_01_train.jsonl research/kernel_compactification/train.jsonl
```

256 unique balanced training histories, 256 balanced held-out histories in two longer grammar families; exact sequence deduplication across splits. Family separation is length and event-frequency shift, not real-world independence. The recurrent model uses clipped ReLU, online SGD with full BPTT, and exact policy labels at **all training prefixes**. Seeds 11/29/47, 20 epochs, widths 4/8/16/32. The same float fit is evaluated at 4/8/16-bit weight and activation precision; bias and accumulation are wider integers and power-of-two weight scaling is used. JS safe-integer checks are included; this is not C/eBPF bit parity. State bytes are hypothetical packed storage only, excluding weights, biases and metadata. No inference speed claims. Fixed-point quantization is post-training; no quantization-aware fitting.

Comparators: constant allow (stateless request-only), conservative read-since-reset rule, exact minimal quotient. Report accuracy, deny recall, false-denial rate, per-family metrics, and float/fixed disagreement. Deny is the positive safety class. Test labels are never included in the export. The committed JSONL is only a toy oracle-labeled DataGoblin-compatible candidate, with an explicit schema and provenance; it has not been ingested into DataGoblin.

## Measured pilot

18 reachable raw states -> 8 minimal policy classes (5 -> 3 theoretical state bits). 28 distinct quotient pairs checked; longest shortest distinguishing suffix: 2 events. Oracle: 256/256. The exact policy is intentionally simple; it is a ceiling and a counterexample to assuming recurrence is automatically superior. Real deployment must keep independently enforced mandatory policy; learned scores can only inform additional review or restrictions.

Mean across three matched seeds (held-out):

| Hidden | Bits | Accuracy | Deny recall | False-deny rate |
|---:|---:|---:|---:|---:|
| 4 | 4 | 81.12% | 70.83% | 8.59% |
| 4 | 8 | 86.46% | 83.85% | 10.94% |
| 4 | 16 | 86.59% | 84.11% | 10.94% |
| 8 | 4 | 82.42% | 88.80% | 23.96% |
| 8 | 8 | 85.81% | 89.58% | 17.97% |
| 8 | 16 | 86.33% | 90.36% | 17.71% |
| 16 | 4 | 88.67% | 88.80% | 11.46% |
| 16 | 8 | 89.97% | 89.32% | 9.38% |
| 16 | 16 | 89.84% | 89.06% | 9.38% |
| 32 | 4 | 85.94% | 87.50% | 15.63% |
| 32 | 8 | 88.80% | 92.45% | 14.84% |
| 32 | 16 | 88.93% | 92.45% | 14.58% |

## Historical next experiments (KC01 planning notes)

1. Add latent policy families and partial observation. Measure irreducible observation aliasing before changing model capacity.
2. Add matched-compute adaptive depth, state pruning, and quotient-supervised auxiliary losses. Freeze a new prospective split before experiments.
3. Add an independently implemented integer C reference and test all vectors before any sandbox-only kernel study. Keep any learned classifier off the authorization-critical path until separately reviewed.
