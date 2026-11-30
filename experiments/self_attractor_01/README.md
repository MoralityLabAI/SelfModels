# SELF-ATTRACTOR-01 / causal fixture

Source motivation: Matthew Korpman, *Did Claude Lose Religion, or Did Anthropic's Tests Miss It?*, 2026-11-30, https://www.lesswrong.com/posts/YfhfQNdjXKQuBYEcD/did-claude-lose-religion-or-did-anthropic-s-tests-miss-it

Run: `node experiments/self_attractor_01/gym.mjs > /tmp/self-attractor.json`. No packages, no GPU, no model endpoint, no user data. All mechanisms, roots and thresholds are specified in the file. The receipt records root-level means and paired contrasts; the fixture ran in a JS isolate using the same functions and configuration. Node CLI invocation itself has not been independently tested.

The binary state z represents a neutral synthetic behavioral mode. Independent pre-generated uniform innovations drive transitions, emission and termination. Context changes entry probability, unstable mode changes both entry and retention, early stopping changes exposure, and readout suppression changes emission alone. A latent patch starts at z=1; sham starts at 0; a surface patch changes only the first emitted token. All arms share a random tape per episode, and fixed horizon arms have equal depth. The diagnostic flags distinguish intentionally injected mechanisms, not inferred mechanisms in actual language models. Unstable mode is a low-entry, low-retention joint perturbation.

## Measurement
- Primary: ever emitted target mode by horizon; observed latency is censored at stop.
- Oracle diagnostics: ever entered latent mode, occupancy, uninterrupted retention over four transitions, causal patch versus sham at step four.
- Retention is conditional on a known patched starting state; report fixed-depth arms for this endpoint.
- Eight roots x 128 episodes x 5 mechanisms x 7 arms. Each root is a cluster; report paired root contrasts, not independent observations across arms. All roots are fixture roots, no model generalization claim.
- Thresholds are designed for these extreme synthetic parameter settings, not fitted from language-model traces. Mixed mechanisms, parameter overlap, weak effects and probe errors remain open.

## Identification and extension
If T is the latent first-entry time and S is the natural stopping time, ever-observed entry by horizon h measures P(T <= min(S,h)) under perfect readout. Without assumptions about stopping, P(T <= h) is not identified by adaptive traces. Force a fixed, bounded horizon in offline evaluation; label the change in stopping policy as an intervention. A fixed horizon does not recover the natural-policy estimand. Independently manipulate partner style and semantic topic; match tokens and actual forward passes. Record first-entry and exit hazard with at-risk counts. Compare surface steering with on-manifold activation transplantation, random directions, norm-matched and layer-matched shams. Patch effect alone does not prove a self-model.

Stage B: use hidden-state evidence worlds with known posterior and stable role identity, unrelated style perturbations, explicit belief updates, calibrated abstention and no reward for religious claims. Split by generator family and root; keep test roots sealed. Compare fixed-depth, adaptive-depth, ordinary SFT, BPD selection, compute-matched uniform selection, shuffled attribution, and loss-only controls. Record task accuracy, proper scoring rules, calibration, safety regression, mean forward passes and root-cluster intervals. Do not use this fixture to infer consciousness or model welfare. No live-agent deployment or alteration of shutdown policy; stopping intervention is confined to synthetic or bounded offline evaluation.

Acceptance gate for real-model work: pre-register held-out roots, base checkpoint, endpoints, effect size, intervention budgets, uncertainty procedure and capability/safety non-inferiority margins before observing test results. Treat failures and ambiguous mechanisms as research results.
