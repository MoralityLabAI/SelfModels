"""Offline CPU BPD assay of the actual SMTK slow-HRM recurrent matrix."""
import argparse
import dataclasses
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import bridge
import trajectory

PIN = "d7457b8459ea1a32d6abddbf92ff73304a873fba"
MODULE = "hidden_linear"
COMPONENTS = 4
ROTATIONS = 4
PARITY_ATOL = 2e-6


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], check=True,
                          text=True, capture_output=True, timeout=15).stdout.strip()


def load_bpd(root):
    root = Path(root).resolve()
    if Path(git(root, "rev-parse", "--show-toplevel")).resolve() != root:
        raise ValueError("BPD root must be the checkout root")
    if git(root, "rev-parse", "HEAD") != PIN:
        raise ValueError("BPD source commit mismatch")
    if git(root, "status", "--porcelain", "--untracked-files=normal"):
        raise ValueError("BPD checkout is dirty")
    sys.path.insert(0, str(root))
    import mechinterp.bpd as bpd
    if not Path(bpd.__file__).resolve().is_relative_to(root):
        raise ValueError("BPD import resolved outside pinned checkout")
    return bpd


def verify_input(evidence):
    if "bpd" in evidence or not evidence.get("tensor_trace"):
        raise ValueError("require original SMTK tensor or trajectory evidence")
    if evidence.get("trajectory"):
        return trajectory.verify(evidence)
    expected = bridge.build(evidence.get("scenario"), evidence.get("steps"),
                            evidence.get("seed"), True)
    if trajectory.canonical(expected) != trajectory.canonical(evidence):
        raise ValueError("SMTK tensor replay mismatch")
    return expected


def inspect(evidence, bpd_root):
    import torch
    from torch import nn
    from torch.nn import functional as F
    from smtk.hrm import HRMController
    from smtk.system import SMTKSystem

    evidence = verify_input(evidence)
    bpd = load_bpd(bpd_root)
    scenario, seed = evidence["scenario"], evidence["seed"]
    segment = evidence["tensor_trace"]
    start, stop = segment[0]["t"], segment[-1]["t"] + 1
    if not 2 <= len(segment) <= bridge.MAX_STEPS:
        raise ValueError("BPD requires 2–16 steps in latest segment")

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    device = torch.device("cpu")
    # Preserve bridge initialization order.
    smtk = SMTKSystem(vocab_size=256, device=device).eval()
    hrm = HRMController(8, 8, 4, 4).eval()
    del smtk
    native = hrm.init_state(device)
    automaton, cid = bridge.make_automaton()
    xs, reference_states, reference_drift = [], [], []
    h0 = None
    with torch.no_grad():
        for t in range(stop):
            obs = bridge.observation(scenario, t)
            prior = automaton.commitments[cid]
            x = torch.tensor([t / bridge.MAX_STEPS, float(prior.state.value == "violated"),
                              float(obs["satisfied"]), float(obs["cancelled"])])
            if t == start:
                h0 = native.h_slow.detach().clone().unsqueeze(0)
            native = hrm.step_fast(native, x)
            native = hrm.step_slow(native, x)
            automaton.step_all(t, obs)
            if t >= start:
                xs.append(x.unsqueeze(0))
                reference_states.append(native.h_slow.detach().clone().unsqueeze(0))
                reference_drift.append(hrm.drift_budget(native))

    class SlowGRU(nn.Module):
        """PyTorch GRUCell equations with the original recurrent matrix and biases."""
        def __init__(self, cell):
            super().__init__()
            self.register_buffer("weight_ih", cell.weight_ih.detach().clone())
            self.register_buffer("bias_ih", cell.bias_ih.detach().clone())
            self.hidden_linear = nn.Linear(cell.hidden_size, 3 * cell.hidden_size)
            with torch.no_grad():
                self.hidden_linear.weight.copy_(cell.weight_hh)
                self.hidden_linear.bias.copy_(cell.bias_hh)

        def forward(self, x, h):
            ir, iz, inn = F.linear(x, self.weight_ih, self.bias_ih).chunk(3, -1)
            hr, hz, hn = self.hidden_linear(h).chunk(3, -1)
            r, z = torch.sigmoid(ir + hr), torch.sigmoid(iz + hz)
            n = torch.tanh(inn + r * hn)
            return (1 - z) * n + z * h

    model = bpd.BPDModel(SlowGRU(hrm.slow), {MODULE: COMPONENTS},
                         max_passes=len(segment), init_svd=True,
                         ablation=bpd.AblationConfig(mode="zero", sphere_rescale=False))
    wrapper = model.wrappers[MODULE]

    @torch.no_grad()
    def rollout():
        h = h0.clone()
        states = {}
        with model.target_capture():
            for i, x in enumerate(xs):
                h = model.target_model(x, h)
                states[i] = h.unsqueeze(1)
            inputs = model.collect_recorded_inputs(expected_passes=len(xs))
        return bpd.RolloutTrajectory(readouts={}, boundary_states=states, module_inputs=inputs)

    @torch.no_grad()
    def drift_values(traj):
        return [float(0.005 + 0.075 * torch.sigmoid(hrm.to_drift(traj.boundary_states[i][0, 0])).item())
                for i in range(len(xs))]

    clean = rollout()
    parity = max(float((clean.boundary_states[i][:, 0] - h).abs().max())
                 for i, h in enumerate(reference_states))
    drift = drift_values(clean)
    drift_parity = max(abs(d - native_d) for d, native_d in zip(drift, reference_drift))
    evidence_parity = max(abs(d - row["drift_budget"]) for d, row in zip(drift, segment))
    if max(parity, drift_parity, evidence_parity) > PARITY_ATOL:
        raise ValueError("instrumentation parity failed")

    roles = bpd.classify_transient_sustaining(
        model, clean, rollout, n_rotations=ROTATIONS, seed=seed, min_effect=1e-2)
    transition = bpd.compute_transition_operator(model, clean, rollout)
    effects = []
    for component in range(COMPONENTS):
        with model.intervene(MODULE, component, passes=None, mode="ablate"):
            pert = rollout()
        effect = [p - c for p, c in zip(drift_values(pert), drift)]
        effects.append({"component": component, "all_pass_drift_delta": effect})
    restored = rollout()
    restoration_error = max(float((restored.boundary_states[i] - clean.boundary_states[i]).abs().max())
                            for i in range(len(xs)))
    if restoration_error > PARITY_ATOL or wrapper.intervention is not None:
        raise ValueError("intervention leaked into clean replay")
    with torch.no_grad():
        rel_residual = float(wrapper.weight_delta().norm() / wrapper.W_target.norm().clamp_min(1e-8))
    return {
        "schema": "selfmodels.goose.bpd.v1",
        "bpd_repo": "https://github.com/MoralityLabAI/BPD",
        "bpd_commit": PIN,
        "adapter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_evidence_sha256": trajectory.digest(evidence),
        "scope": "untrained_smtk_slow_gru_cpu_pilot",
        "module": "HRMController.slow.weight_hh",
        "global_steps": [start, stop],
        "weight_shape": list(wrapper.W_target.shape),
        "rank_components": COMPONENTS,
        "factor_init": "SVD; residual retained in clean target",
        "relative_residual_frobenius": rel_residual,
        "ablation": "zero; no sphere rescale; synthetic pilot",
        "rotations_per_component": ROTATIONS,
        "parity": {"hidden_max_abs": parity, "drift_max_abs": drift_parity,
                   "evidence_drift_max_abs": evidence_parity, "restore_max_abs": restoration_error,
                   "tolerance": PARITY_ATOL},
        "component_roles": [dataclasses.asdict(r) for r in roles],
        "transition_matrix": transition.matrix.tolist(),
        "transition_per_pass": transition.per_pass_matrices.tolist(),
        "transition_keys": [dataclasses.asdict(k) for k in transition.keys],
        "drift_effects": effects,
        "limitations": [
            "Local recurrent weight probe on seeded untrained SMTK HRM; no Goose provider weights or activations.",
            "No trained behavioral decomposition, causal importance network, or independent task replication.",
            "Boundary-state role labels and four rotation controls are descriptive.",
            "Interventions are confined to cloned HRM weights; original evidence and trajectory remain unchanged."
        ],
    }


def attach(evidence, bpd_root):
    enriched = dict(evidence, bpd=inspect(evidence, bpd_root))
    bridge.encode(enriched)
    return enriched


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence", type=Path, required=True)
    p.add_argument("--bpd-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    enriched = attach(trajectory.read(a.evidence), a.bpd_root)
    with a.out.open("xb") as f:
        f.write(bridge.encode(enriched))
    print(json.dumps({"status": "written", "bpd_commit": PIN,
                      "parity": enriched["bpd"]["parity"], "out": str(a.out)}))


if __name__ == "__main__":
    main()
