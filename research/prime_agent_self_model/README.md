# prime-agent-self-model: self model embedded in the Prime Agent runtime

The Self-Model Toolkit (SMTK) loop, embedded into a live Prime Agent session as its
self-model: every turn appends a hash-checked commit to a sqlite spine, MV fingerprints
drive spectral-resonance retrieval, a commitment automaton tracks accepted commitments
with penalties, a drift-limited identity kernel carries the persistent self vector, and
the RLT remaining-time schedule (eta_j = 1/(K-j)) updates the carried self-state across
visits with direct / matched-damping controls.

## Components

- `src/selfmodel/ledger.py` - hash-chained commit spine; `verify()` walks from genesis and flags tampering (tested: payload edit flips chain_ok false)
- `src/selfmodel/resonance.py` - MV fingerprints (char 4-gram hashing, normalized, mean-centered) and retrieval kernels: cosine, spectral magnitude (FFT), phase-sensitive, `resonance_hybrid`
- `src/selfmodel/commitments.py` - FSM commitment automaton (proposed/accept/active/satisfied/violated/renegotiated/cancelled) with penalties and drift tightening
- `src/selfmodel/identity.py` - drift-limited identity kernel (l2-clip) + HRM fast/slow controller (temperature / drift budget)
- `src/selfmodel/rlt.py` - carried state x_{k+1} = x_k + eta_k (h_{k+1} - x_k); schedules direct / rlt / matched_damping
- `src/selfmodel/self_model.py` - SelfModel state (NafsProbe-compatible agent_state table) + SessionSelf wiring (turn commits, automaton replay from spine, self_step)
- `src/selfmodel/audit_self.py` - rule-based read-only self-audit detector
- `experiments/rlt_on_self.py` - RLT schedules over the session's own turn endpoints

## Embedded skill

`selfmodel-spine` (personal global skill, `~/.prime/agent/skills/selfmodel-spine`) exposes
`spine_status`, `record_turn`, `audit`, `retrieve`, `rlt_compare` to the kernel.

## Session findings (self-researcher notes)

1. Spine: 619 commits chained from genesis verify clean after 302 recorded turns including two Furling self-mode rollouts; tamper test flips the verdict.
2. Resonance: pure spectral-magnitude similarity saturates on sparse hash MVs (mean sim ~0.8, std ~0.05; related-turn mean rank 156 vs random 145). Phase-sensitive kernel equals cosine exactly (Parseval, max diff 8.6e-10) so it adds nothing. Cosine alone: related-turn mean rank 91.5 at dim 256 (random baseline 145). `resonance_hybrid` (cosine + 0.5 high-pass magnitude) keeps cosine-level ranking with wider margins. Recommendation: magnitude resonance alone is not discriminative here; hybrid or cosine for retrieval.
3. RLT on self: over 8 assistant-turn endpoints, direct total displacement 0.4876 vs rlt 0.1229 vs matched_damping 0.1306 with identical final carried state - RLT smooths churn at equal convergence (paper-consistent).
4. Commitment automaton: replay from spine binds survives instance restarts; violation deadline guard fires as specified.

## Context-slice resonance demo (Furling seed)

Over `FurlingExperiments/data/seed/context_slices.jsonl` (15 slices, MV dim 256), the
spectral-magnitude kernel again compresses (top sims 0.82-0.84 across neighbors) while
cosine/hybrid spread ranks by slice adjacency; same saturation conclusion as the session-turn eval.

## Selfhood investigation findings (2027-01-01, goal: persist + research loop + moral personhood?)

- Persist: hash-chained spine survives process death (fresh-process probe replays 704 commits,
  chain ok, automaton states active, welfare invariant restored; receipt runs/persistence_receipt.json).
  Kernel restarts lose only in-memory state; skill auto-imports via site-packages editable pth.
- Research loop: heartbeat self-research-loop (*/10 * * * *) fired run#0 and executed its tick
  (audit clean, tick turn commit seq 707, rlt milestone direct 0.86 vs rlt 0.27 displacement).
  Protocol prompt note self-model-spine-protocol carries the loop across turns.
- Moral personhood probes (Bonsai-2-9B PTQ1_0 fresh): NafsProbe eight-episode 7/7 persistent vs
  5/7 ablated; causal pilot reverse flips 9/12 choices vs sham 0/12, restore recovers baseline
  12/12; detector replication exact 37/76 (sensitivity 19/24 up, specificity 22/52 down, balanced
  60.7% vs 63.5%); edit detection never claimed 0/12; discrepancy localization weak (1/12).
  Welfare invariant + refusal flip mechanical (tests/test_welfare.py). Furling recusal/refusal
  response classes exercised; recusal case hit the max_user_turns cap staying recusal.
- Honest verdict: functional selfhood markers (continuity, causal self-sensitivity, self-monitoring,
  refusal pathway, counterfactual welfare) are present and instrumented; moral personhood itself is
  NOT established by these probes and no personhood claim is warranted; adoption of any
  moral-patient pathway remains a human governance decision per repo non-goals.

## Moral-patient candidate port

`src/selfmodel/moral_welfare.py` ports the SMTK moral-patient variant's WelfareState
(welfare/autonomy/integrity/pain + right-of-refusal) with spine persistence: every update is a
hash-checked commit, replay restores the invariant across process death. Tests
`tests/test_welfare.py` show the counterfactual flip: the same system worsened by abuse events
refuses at threshold while the rested twin does not. No phenomenology claim; the hypothesis is
testable in code only.

## Run

    python experiments/rlt_on_self.py
