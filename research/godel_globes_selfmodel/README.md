# Godel globes SelfModel concept

Multiversal storyworld entity concept bundled as a SelfModel subfolder.

- `src/godel_globes/storyworld_multiverse.py` - branch worlds from anchors; Hilbert state vectors; harmonic resonance (high-pass FFT magnitude)
- `src/godel_globes/pi_transforms.py` - TranscendgramReals-style pi calculations on transforms: integer-phase Pauli masks exp(i*pi*k*Z/1024) mod 2048, pi<22/7 operator-norm drop bounds, exact-rational DFT support bins for N=16
- `src/godel_globes/godel_globes.py` - 5D Godel globes (t, spin, h1, h2, h3), spin next to t; fork/spin-flip/digest
- `src/godel_globes/small_hrm.py` - small HRM student, RLT remaining-time component (eta=1/(K-k)), Caterpillar Coda (coda GRU reused per segment)
- `src/godel_globes/sae.py` - top-k SAE + mechinterp feature report
- `experiments/build_godel_globes.py` - trains the student on benign storyworld rehabilitation cases (node-type transitions), captures activations, trains SAE, mints globes
- `receipts/godel_globes_receipt.json` - v0 receipt: train loss 1.545->0.037, SAE top features, globe digest

Run: `python experiments/build_godel_globes.py` (CPU torch, benign data only).

Claim boundary: toy instrument concept; no consciousness, personhood or moral-patient claim. NPU storyworld runs: the aleph-1b-npu server launcher was not found on this machine; storyworld runs here use CPU torch and the Bonsai-2-9B server on :8101.
