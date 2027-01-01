# Mechinterp audit: Godel globes SelfModel concept v0

Auditor: independent child-agent audit of `research/godel_globes_selfmodel/` (commit aac1095, v0 smoke).
Scope per task: read receipts + src, rerun the build as-is once on CPU torch, run ONE bounded fix experiment
(10-minute CPU budget), write findings here + `audit_numbers.json`. All numbers below were measured in this
session; every claim is tied to a measurement in the sidecar. Frozen files were not modified (repo `git status`
clean before and after; the rerun rewrote `receipts/godel_globes_receipt.json` byte-identically and it was
restored/verified identical).

Environment: Python 3.12.10, torch 2.15.0+cpu (CPU-only), system python at
`/c/Users/patri/AppData/Local/Programs/Python/Python312/python`. Data: `storyworld_rehabilitation_cases.jsonl`
rows[:24], all `content_policy=benign_storyworld_analogue` (benign storyworld only, checked 24/24). No weight
downloads, no GPU. Scratch work in `C:/Users/patri/tmp_audit_godel` (outside the repo).

## 1. Reproduction of the v0 receipt

Command run as-is from the folder: `cd research/godel_globes_selfmodel && python experiments/build_godel_globes.py`.
Exit 0, duration 13.8 s. stdout train losses `1.545 0.037`, matching the receipt. The regenerated
`receipts/godel_globes_receipt.json` is **byte-identical** to the frozen v0 receipt
(sha256 `a31af427ce4530a1e8b9ac0a9af4cf5242a595998eef0bcb66f98d66fd3477bd`, all 13 fields equal:
cases 24, vocab 5 types, losses, `sae_top_features [3,25,46,54,27]`, `sae_label_corr` exactly
{3:-0.036, 25:-0.028, 46:-0.053, 54:-0.035, 27:-0.041}, fork resonance .7854/.7827/.7991, globe
[0.0,-0.9931640625,0.1,0.2,0.3], digest, `phase_bound_dropped "11/448"`, `dft_support` evens).

**Reproduction verdict: exact.** Only divergence: a `UserWarning` (`float(loss)` on a requires-grad tensor,
build_godel_globes.py:46) and `__pycache__` refresh; no value divergence. An in-process re-run of the same loop
with seed 7 also reproduced the receipt's SAE top features and correlations exactly.

## 2. Concrete weaknesses in the v0 instrument (measured)

### W1. The "captured activations" are GRU weight parameters, not activations (activation-source choice)
`experiments/build_godel_globes.py` line: `activations.append(model.hrm.weight_ih.detach().flatten()[:32].clone())`.
`model.hrm.weight_ih` is the GRUCell input-hidden **weight** matrix, shape (96,16); the slice is the first 32
flattened elements = rows 0-1 (r-gate), 2.1% of parameters, norm 0.5959 vs full 4.0455. It does not depend on the
forward input at measurement time; per step it is a post-update parameter snapshot, so the SAE decomposes a
120x32 **weight-trajectory** matrix, not per-sample hidden states.
Measured: that matrix is nearly rank 1 (SVD explained var k1 94.75%, k2 99.57%, k3 99.93%, k5 100%); the SAE
reconstructs it trivially (recon MSE 1.69e-4 at 200 steps) with **55 of 64 dictionary features dead** (never
active on any of 120 samples). Consequence: feature-label correlations can only be spurious - the SAE never
sees a per-input activation.

### W2. Toy labels are re-rolled, unaligned, and degenerate (label construction)
`labels = torch.tensor([float(s[1] % 3) for s in [random.choice(seqs) for _ in range(acts.size(0))]])` draws fresh
random sequences independent of the step that produced each activation snapshot; **18/120 label positions differ**
from the step's own sequence's `s[1]%3`. The label itself is degenerate: only two classes ever occur
({1.0: 111, 2.0: 9, 0.0: 0} over 120; mean 1.075, std 0.263, majority 92.5%); class 0 never appears although
`%3` promises three classes, and `%3` conflates vocab ids (bounded_closure/response_contingent_probe -> 0,
context_update/terminal -> 1). In practice label==2 exactly when the step drew pattern (1,2,3,0,4) (9/120 steps),
so the "toy label" is a 7.5%-prevalence binary indicator. Receipt correlations +/-0.03..0.05 sit **inside the
shuffled-label null**: 200 label shuffles against the same top-5 features give max|corr| mean 0.0825, p95 0.1955
(before-branch features). The receipt's "weak features" are therefore expected under pure label noise.

### W3. Training-target leakage: y = s[1] is inside x = s[:-1]
The loop trains `x = s[:-1]`, `y = [s[1]]`; the input prefix contains the target token at index 1, so the GRU can
copy it. Measured: v0 train accuracy 1.0 over last 20 steps (0.9 over first 20), train loss mean last-20 0.00764;
a constant predictor already gives CE 0.2868 (majority 91.67% of seqs). No-leakage control (random split
`x=s[:t], y=s[t]`, target unseen): loss 1.551 -> 0.344 but **mean last-20 loss 1.0186, accuracy 0.60** after the
same 120 steps. So the headline "loss converged 1.545 -> 0.037 in 120 steps" is copy/memorization of the leaky
target, not evidence of learned node-type transition structure.

### W4. Task diversity collapses: 24 cases -> 3 unique node-type patterns
Filtering rows[:24] nodes to the 5-type vocab with len>=3 yields 24 sequences that are only **3 distinct
patterns**: (1,1,1,1,1,2,3,0,4) x18 cases, (1,1,1,2,3,0,4) x4, (1,2,3,0,4) x2 (ids: bounded_closure 0,
context_update 1, public_task_request 2, response_contingent_probe 3, terminal 4). Seed-7 training draws hit one
pattern 95/120 steps. The student memorizes <=3 patterns; an SAE feature hunt over this task has almost no
structure to find regardless of instrument quality.

### W5. SAE capacity/sparsity/training knobs are mismatched to the data
Top-k SAE k=8 of d_sae=min(64,4*d_in)=64 on d_in=32 rank<=3 inputs: 54-56/64 features dead across runs;
exactly k=8 latents active per sample by construction; top-k selection uses the encoder output **including bias**;
loss adds 1e-3*mean(z^2) which penalizes the active latents themselves; decoder columns are unnormalized (no
shrinkage guard); no dead-feature revival; `feature_report` selects top features and correlations **on the
training acts only** (no held-out split). Steps sweep (audit diagnostic, seed-0 protocol): recon MSE
1.44e-4 (200) -> 2.6e-6 (1000) -> 8.4e-7 (4000) with dead 53 -> 51 -> 51, but max|label corr| over top-5 stays
0.078 -> 0.091 -> 0.147, all inside null p95 (0.1955 for the before-branch feature set): more SAE steps fix
reconstruction, not the noise-floor correlations.

### W6. Fork demo is insensitive: branches differ by one word; unrelated text scores inside branch range
`fork(...)` continuation texts are "adaptive/fixed/yoked continuation text" - identical except the first word
(4-gram overlap adaptive-vs-fixed 15 shared of 28). Resonance spread across branches 0.0164 (0.7827..0.7991);
control "random_unrelated" text scores 0.781, inside the branch range, "same_words_shuffled" 0.7551, anchor
self-resonance 1.0 (anchor text 30 chars). The fork resonance column therefore does not discriminate branch
policy from unrelated text.

### W7. RLT/Coda component is cosmetic at the measured scale
`return logits + 0.01 * self.rlt_carried...`: measured |0.01*carried| norm 0.0046 vs logits norm 0.4638 (~1%);
the K=4 carried updates wash prior-input state (cross-input maxdiff 0.0 after update), repeated identical calls
give maxdiff 0.0 (deterministic fixed point), and `mode` only rescales eta (rlt eta=1/(K-k), direct 1.0, else 0.5).
The receipt context presents RLT remaining-time as a component; at 0.01 scale it cannot modulate training
measurably. (Segment chunking drops no token for the actual patterns: x lens 8/6/4 are even, coverage exact.)

### W8. Globe/phase demo values are hardcoded, not derived from the trained instrument
`GodelGlobe.mint(0.0, [0.1,0.2,0.3], integer_phase(7))` mints the receipt globe from literals: spin
-0.9931640625 = 7/2048*2-1, h=[0.1,0.2,0.3] fixed; `phase_bound_dropped "11/448" = (3+5)/1024*22/7` from
`phase_norm_bound([3,5])`; `dft_support` evens from N=16 bins. None of these numbers connects to the HRM, SAE
features, or fork branches, so the receipt's "globe digest" chain is a deterministic demo, not a measurement of
the trained concept.

## 3. Bounded fix experiment (one knob, 10-minute CPU budget)

Fix chosen: **activation source** - capture the coda segment GRU hidden state (input-dependent) via a forward
hook on `model.coda.gru` (final firing per step, flattened[:32], d_in=32 preserved) instead of the HRM
`weight_ih` slice. Everything else identical: seed-7 protocol, training loop, v0 random-roll label protocol,
`train_sae(acts, steps=200)`. Wall time both branches 7.8 s (budget 600 s). Before branch reproduces the receipt
exactly (top [3,25,46,54,27], corr receipt-identical).

| metric | before (weight slice) | after (coda state) |
|---|---|---|
| train loss first/last | 1.545 / 0.037 | 1.545 / 0.037 (identical, capture does not touch training) |
| SAE top features | [3,25,46,54,27] | [47,35,4,1,12] |
| label corr (v0 protocol) | -0.036,-0.028,-0.053,-0.035,-0.041 (max abs 0.053) | -0.046,-0.054,-0.110,-0.017,-0.147 (max abs 0.147) |
| SAE recon MSE | 1.69e-4 | 4.61e-4 |
| dead features /64 | 55 | 56 |
| acts SVD explained k1/k2/k3/k5 | 94.75/99.57/99.93/100 % | 73.29/94.30/98.99/99.94 % |

Null reference (200 label shuffles per branch, same-run): before-branch max|corr| mean 0.0825 / p95 0.1955;
after-branch mean 0.1175 / p95 0.2154. After-branch max|corr| 0.147 < p95 0.2154 -> **inside the null**;
before 0.053 < null mean.

Diagnostic (same coda branch, reseeded SAE, labels compared three ways): with the v0 random labels max|corr| 0.116
< null p95 0.227; with **aligned step labels** (`s[1]%3` of the step's own sequence) feature corr reaches -0.8946
(feat 14) and pattern-identity corr -0.9631 / -0.8733 on top features. Caveat measured in the code: the aligned
label equals the leaky training target contained in x=s[:-1], so this signal is the SAE reading input-token
identity out of an input-dependent state - evidence the instrument CAN measure once activations are real
activations, but not evidence of transition semantics.

**Fix experiment verdict:** swapping the activation source to input-dependent coda states changes the instrument's
readout completely (features, recon 4x harder, dead features, rank structure) but under the v0 random-label
protocol the feature-label correlations stay inside the shuffled-label noise null (max abs 0.053 -> 0.147,
null p95 0.1955 -> 0.2154). The weak-features headline is therefore not rescued by the activation-source fix
alone; binding flaws for it are the label construction (W2: random, unaligned, 2-class degenerate) and task
diversity (W4: 3 patterns). More SAE steps (W5 sweep) likewise only lower recon MSE, not noise-floor correlations.
A real fix bundle would need aligned, non-degenerate labels and input-dependent activations together - not run
here (one-knob constraint).

## 4. Bottom line for the parent (5 lines)

1. Reproduction: rerun as-is is exact - receipt byte-identical (sha256 a31af427...), losses 1.545->0.037,
   SAE top [3,25,46,54,27] corr +/-0.03-0.05 all match; only a requires-grad UserWarning diverges cosmetically.
2. Weaknesses (>=3, measured): activations are GRU weight-parameter snapshots (rank-1 trajectory, SAE recon
   trivial, 55/64 dead features) not per-input states; toy labels re-rolled unaligned (18/120 mismatch),
   2-class degenerate 111/9, corr inside shuffled-label null (p95 ~0.20 vs receipt max 0.053); training target
   leakage y=s[1] in x=s[:-1] (copy acc 1.0; no-leakage control stuck at loss 1.02/acc 0.60).
3. More: 24 cases collapse to 3 node-type patterns (one drawn 95/120 steps); SAE k=8/64 on rank<=3 data with
   54-56/64 dead features and train-only evaluation; fork demo insensitive (unrelated text 0.781 inside branch
   range 0.7827-0.7991); RLT 0.01-scale cosmetic (~1% of logits); globe/phase receipt values hardcoded literals.
4. Fix experiment (one knob, activation source -> coda segment state, 7.8 s of 600 s budget): before max|corr|
   0.053 -> after 0.147, both inside own shuffled-label nulls (p95 0.1955/0.2154); recon 1.69e-4 -> 4.61e-4,
   dead 55 -> 56, SVD k1 94.75% -> 73.29% - readout changes but weak-features verdict unchanged under v0 labels.
5. Audit verdict: receipt reproduces exactly, but the v0 instrument's weak features are instrument-caused
   (weight-slice source + random degenerate labels + leaky trivial task), not a finding that "the task yields weak
   features"; with aligned labels on input-dependent coda states the same SAE reaches |corr| 0.89-0.96 on the
   leaky target token - the instrument measures input-token identity once fed real activations.
