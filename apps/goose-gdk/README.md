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
