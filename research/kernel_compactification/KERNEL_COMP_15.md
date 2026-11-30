# KERNEL-COMP-15: policy-relative support compression

KC14 established exact support reuse across targets and related lists; its full pinned Lean CI passed. KC15 asks what information must survive when the future query policy is restricted.

## Exact finite-horizon dependency cone

For fixed target set Q and allowed extension weights A, define D_0=Q and
D_(k+1)=D_k union {t-a : t in D_k, a in A, a<=t}.
The subset-sum update is m' = m OR (m << a). Its bit at t depends only on old bits at t and (when a<=t) t-a. Therefore agreement on D_(k+1) implies agreement on D_k after any allowed step. Induction implies equality of query answers after every allowed continuation of length <=h if the initial masks agree on D_h. The Lean formalization proves monotonicity, one-step preservation, bounded continuation preservation, correspondence with actual support masks and reachable-query preservation. The theorem does not require input masks to be attainable subsets for the intermediate Boolean statement.

The cone can be packed in one bit per coordinate, with coordinate lists and update index maps shared across every root having the same query policy. At each step the remaining horizon shrinks, so fewer coordinates may be needed. A mask that simply retains query coordinates Q can fail after one step, even for actual subset-sum supports: empty list and [1] agree on reachability of target 2, but appending weight 1 distinguishes them.

For arbitrary Boolean support masks, each retained coordinate is necessary among coordinate projections: its cone membership supplies an allowed path of length <=h whose selected increments sum to target minus coordinate. Compare zero mask with a mask containing only that coordinate. After the path one reaches the target and the other does not. The executable test constructs and checks one such witness per coordinate and horizon. This necessity argument is not a theorem about minimal arbitrary encodings or about attainable subset-sum masks; zero mask itself is not attainable. The Lean file proves sufficiency and the concrete actual-support counterexample, not the general coordinate-minimality argument.

## Executed experiment

Four fixed query policies; root list sizes 8,12,16; eight seeds per size; horizons 0,1,2,4,6. Root weights are deterministic integers 5..100. Baselines: full BigInt support, dense mask truncated at max(Q), and naive query-only projection that treats missing coordinates as false. Packed state uses the dependency cone. Build a DAG of extension count-vectors: support updates commute, so full support and packed state for each multiset of additions must agree independent of ordering. At every edge check exact equality of packed projection and truncated mask to full support; at every node check every target. For the deliberately flawed naive baseline retain the first canonical incoming path, so its mismatches describe that path only, not all orderings. The full support serves as an exact JS oracle; Lean checks the universal semantic theorem independently, not correspondence of every JS instruction.

| Policy | Horizon | Packed bits | Dense truncated bits | Exact edges | Query checks | Naive wrong answers |
|---|---:|---:|---:|---:|---:|---:|
| low-grid | 0 | 8 | 65 | 0 | 192 | 0 |
| low-grid | 1 | 24 | 65 | 48 | 576 | 53 |
| low-grid | 2 | 39 | 65 | 144 | 1152 | 191 |
| low-grid | 4 | 61 | 65 | 480 | 2880 | 790 |
| low-grid | 6 | 61 | 65 | 1008 | 5376 | 1909 |
| sparse-high | 0 | 8 | 438 | 0 | 192 | 0 |
| sparse-high | 1 | 32 | 438 | 72 | 768 | 37 |
| sparse-high | 2 | 80 | 438 | 288 | 1920 | 167 |
| sparse-high | 4 | 223 | 438 | 1440 | 6720 | 889 |
| sparse-high | 6 | 362 | 438 | 4032 | 16128 | 2577 |
| clustered | 0 | 16 | 176 | 0 | 384 | 0 |
| clustered | 1 | 19 | 176 | 72 | 1536 | 7 |
| clustered | 2 | 22 | 176 | 288 | 3840 | 27 |
| clustered | 4 | 28 | 176 | 1440 | 13440 | 101 |
| clustered | 6 | 34 | 176 | 4032 | 32256 | 232 |
| wide | 0 | 8 | 440 | 0 | 192 | 0 |
| wide | 1 | 39 | 440 | 96 | 960 | 63 |
| wide | 2 | 106 | 440 | 480 | 2880 | 322 |
| wide | 4 | 306 | 440 | 3360 | 13440 | 2310 |
| wide | 6 | 399 | 440 | 12096 | 40320 | 8457 |

Totals across repeated nested horizon cells: 480 root-condition runs; 14928 nodes; 29376 edge checks; 145152 query checks; 0 packed and 0 dense baseline query mismatches; 18132 naive wrong answers; 5106 arbitrary-mask coordinate necessity witnesses. These are counts, not runtime measurements or independent stochastic trials. Bit counts are logical payload sizes; JavaScript BigInt and shared metadata have additional overhead. Packed per-bit loops can be slower than native dense bitset shifts; no CPU advantage is asserted. Cone construction and shared coordinate/route entries are recorded separately. For large horizons the cone can approach the full dense range. This exact restricted family is not a complexity result for arbitrary subset sum.

## Reproduce

```sh
node research/kernel_compactification/kernel_comp_15.mjs /tmp/kc15.json
cmp /tmp/kc15.json research/kernel_compactification/summary_15.json
cat research/kernel_compactification/KC13SubsetSum.lean research/kernel_compactification/KC15Cone.lean > /tmp/KC15.lean
lean /tmp/KC15.lean
```

Pinned Lean 4.19.0 CI is required for theorem qualification. No actual kernel hooks, secret data, teacher API or deployment.
