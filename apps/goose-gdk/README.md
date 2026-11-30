# SelfModels for Goose GDK

Native Rust GDK research application with an operator-run CPU Python bridge to SelfModels. It is a separate application using the same native runtime components as Goose; it does not modify Goose Desktop or claim to be a Desktop extension.

## What is integrated

- Real SMTK CommitmentAutomaton and violation_guard with synthetic, bounded completion, cancellation and deadline scenarios.
- Optional real SMTKSystem, HRMController, McKinstry vectors, RePo and ledger retrieval on CPU. The ToyLM and HRM weights are untrained; their outputs are separate from the GDK provider.
- Native GDK StateMachine, typed read-only evidence tool, streaming inference, effect-backed append-only JSONL run receipts, provider usage, cancellation, inference-preparation cap and 90-second watchdog.
- SHA-256 source receipts for the Python implementation. Hashes are provenance identifiers, not signatures; Rust checks the envelope and length, not authenticity.
- NafsProbe remains separate. Its frozen baseline auditor is still the default, because the v0.4 revision failed promotion. No NafsProbe model call or persistent memory edit happens from this app.

## Quickstart

From the repository root, use Python 3.10+ and Rust 1.94.1+.

```sh
cd apps/goose-gdk
python -m unittest discover -s tests -v
python bridge.py --scenario missed --steps 6 --out evidence.json
export OPENAI_API_KEY=YOUR_KEY
export GOOSE_SELF_MODEL=YOUR_TOOL_CAPABLE_MODEL
cargo run -- evidence.json runs "Use the self_model_evidence tool and explain the missed commitment and what the evidence supports."
```

For a local OpenAI-compatible server set GOOSE_SELF_BASE_URL to the provider root expected by the GDK OpenAI provider, and use the server's model alias and locally configured key. Check provider compatibility; no live endpoint is assumed. PowerShell uses `$env:GOOSE_SELF_MODEL = "your-model"` and `$env:OPENAI_API_KEY = "your-key"`.

Optional Torch simulation (install a CPU build of PyTorch separately):

```sh
python bridge.py --scenario missed --seed 42 --steps 6 --tensor --out evidence-tensor.json
cargo run -- evidence-tensor.json runs "Inspect both traces, explaining their limitations."
```

Every evidence file must be new. Every GDK invocation creates a separate run receipt. The transcript stores the supplied evidence and user/model messages; keep it local if sensitive. The configured provider receives evidence when the tool is called; use synthetic data. No shell, external action, autonomous scheduling, memory writeback, self-modification or tool-generated file path is exposed.

## Research controls

This is a v0.1 research console, consistent with the repository non-goals. The operator chooses the fixture and invokes each run. The deterministic commitment automaton is a simulation, not an authorization service. GDK provider calls can cost money; the cap is on request preparation, not tokens, cost, or internal provider retries. The watchdog requests cancellation and cannot guarantee the remote provider stops immediately. The JSONL log is append-only, but it has no resume or tamper-proofing. The optional welfare variables are research proxies and do not establish consciousness.

Use paired comparisons of identical synthetic evidence across providers; separately score correct terminal state, deadline localization, unsupported claims and tool-grounding. Do not promote model-based self-audits without fresh frozen evaluation.

GDK API reference: https://goose.vcorp.ai/docs/gdk/hello-world/ (alpha.12). Operation/API framing follows the public GDK documentation. The app does not depend on the Goose executable.

## Qualification (v0.1.1)

The tensor trace now uses the same scenario events and commitment automaton as the deterministic trace. It records the effective drift budget, observed identity delta, actual prior RePo retrieval indices/scores, bounded context length and the explicit welfare refusal condition separately from the reserved token. Temperature is recorded as a controller output; greedy decoding does not test temperature's effect on action selection.

CI exercises all three commitment scenarios, same-seed paired comparisons, maximum-length tensor receipts, and a loopback mock OpenAI-compatible provider. The mock scripts a typed tool call and then checks that the real GDK sends the evidence in its subsequent request. This checks transport and dispatch; scripted responses do not measure model reasoning quality. No external API credentials are used in CI.

## Persistent research trajectories (v0.2)

With CPU PyTorch installed, an operator can carry the same synthetic self-model across bounded research sessions. Every new evidence file reconstructs the exact prior trajectory using its frozen seed, source hashes and numerical runtime. Only the latest segment is sent to Goose, along with the chain of segment hashes and boundary fingerprints.

```sh
python trajectory.py --scenario missed --seed 42 --steps 3 --out session-1.json
cargo run -- session-1.json runs "Inspect the current commitment and identity state."
python trajectory.py --previous session-1.json --steps 3 --out session-2.json
python trajectory.py --verify session-2.json
cargo run -- session-2.json runs "Inspect how the commitment and identity changed across the session boundary."
```

The global deadline is step 3, so the obligation remains active at the end of the first segment and becomes violated at step 4. The second segment continues the same HRM hidden state, identity vector, commitment automaton and in-memory SMTK/RePo ledger by deterministic replay. Each segment carries a digest of the observable traces and identity/HRM/last-MV boundary fingerprints; the new segment links to its predecessor. Replay compares the entire prior evidence object. A source or runtime change fails closed; CPU numerical differences may also fail replay. Hashes are unsigned and can be regenerated by a party who controls the input and code; they are not an authorization or authentication system.

Bounds: 1–16 steps per segment, 8 segments, 64 cumulative steps, 32 KiB per evidence file. The Python trajectory command is operator-run and writes new files only. Goose's provider receives only the latest bounded snapshot via its read-only tool. GDK conversations are separate; the continuity is in the synthetic SMTK state, not the provider's hidden state. No raw tensor checkpoints, pickles, background state updates, or autonomous continuation.

## BPD mechanistic inspection (v0.3)

Use the pinned [Behavioral Parameter Decomposition repository](https://github.com/MoralityLabAI/BPD/tree/d7457b8459ea1a32d6abddbf92ff73304a873fba). Clone BPD separately, check out the exact revision, and use the CPU Torch environment with NumPy. The trusted operator chooses the source checkout. No remote code is fetched by Goose.

```sh
git clone https://github.com/MoralityLabAI/BPD.git ../BPD
git -C ../BPD checkout --detach d7457b8459ea1a32d6abddbf92ff73304a873fba
python trajectory.py --scenario missed --seed 42 --steps 3 --out bpd-session-1.json
python trajectory.py --previous bpd-session-1.json --steps 3 --out bpd-session-2.json
python bpd_bridge.py --evidence bpd-session-2.json --bpd-root ../BPD --out bpd-evidence.json
cargo run -- bpd-evidence.json runs "Use self_model_evidence to interpret the BPD component roles, recurrence transition matrix, parity and counterfactual drift shifts."
```

The bridge recomputes original evidence and instruments the actual seeded SMTK slow GRU recurrent matrix (24×8) using upstream BPDModel. It retains the original hidden-to-gates bias and input-to-gates affine and compares instrumented clean states and drift readouts with native GRUCell and recorded SMTK values before intervening. A single shared rank-four SVD factorization is reused across session steps. Upstream classify_transient_sustaining and compute_transition_operator provide causal boundary-shift and next-pass component read effects. Four RMS-matched rotation controls are descriptive. Zero ablation without sphere rescaling is explicit in this engineering pilot; the clean path retains the full target matrix. All-pass drift deltas quantify effects on the controller's scalar readout. Clean replay after intervention must match.

Enriched evidence travels through the existing read-only GDK tool. Continue trajectories from the original, unenriched session file. The BPD receipt contains the exact source commit, adapter and input evidence digests. The four-component factorization is not trained on behavioral labels and applies only to this untrained HRM controller. No hidden states of Goose's provider are available; no autonomous intervention, online weight update, sealed BPD experiment access or claim of general agent competence.
