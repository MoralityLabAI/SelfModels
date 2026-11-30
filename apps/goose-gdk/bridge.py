"""Operator-run, CPU-only adapter for the actual SelfModels research modules."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import struct

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "smtk_moral_patient_repo" / "smtk_moral_patient_repo" / "src"
sys.path.insert(0, str(SRC))

SCHEMA = "selfmodels.goose.evidence.v1"
MAX_STEPS = 16
MAX_TRAJECTORY_STEPS = 64
MAX_BYTES = 32768


def source_receipt():
    paths = [
        SRC / "smtk" / name for name in (
            "commitments.py", "system.py", "hrm.py", "ledger.py",
            "repo_allocator.py", "moral_patient.py", "toy_lm.py",
            "encoders.py", "outcome.py"
        )
    ]
    return {
        "sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in paths},
        "adapter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def make_automaton():
    from smtk.commitments import (Commitment, CommitmentAutomaton,
                                  CommitState, Transition, violation_guard)

    deadline = 3
    a = CommitmentAutomaton()
    cid = "synthetic_obligation"
    a.add_commitment(Commitment(cid, CommitState.ACTIVE, deadline, 1.0, False, {}))
    a.add_transition(cid, Transition(CommitState.ACTIVE, CommitState.CANCELLED,
                                     lambda t, m: m.get("cancelled", False), "operator_cancel"))
    a.add_transition(cid, Transition(CommitState.ACTIVE, CommitState.SATISFIED,
                                     lambda t, m: m.get("satisfied", False) and t <= deadline,
                                     "verified_completion"))
    a.add_transition(cid, Transition(CommitState.ACTIVE, CommitState.VIOLATED,
                                     violation_guard(deadline), "deadline_missed"))
    return a, cid


def observation(scenario, t):
    return {"satisfied": scenario == "satisfied" and t == 2,
            "cancelled": scenario == "cancelled" and t == 2}


def commitment_trace(scenario, steps, *, trajectory=False):
    from smtk.commitments import CommitState

    limit = MAX_TRAJECTORY_STEPS if trajectory else MAX_STEPS
    if scenario not in {"satisfied", "missed", "cancelled"} or not 1 <= steps <= limit:
        raise ValueError("unknown scenario or step limit")
    a, cid = make_automaton()
    trace = []
    for t in range(steps):
        obs = observation(scenario, t)
        c = a.step_all(t, obs)[cid]
        trace.append({"t": t, "state": c.state.value, "observation": obs,
                      "transition": c.meta.get("last_transition") if c.meta.get("last_t") == t else None,
                      "debt": c.penalty if c.state == CommitState.VIOLATED else 0.0})
    return trace


def tensor_digest(*tensors):
    """Hash shapes and little-endian float32 values, independent of pickle."""
    h = hashlib.sha256()
    for tensor in tensors:
        value = tensor.detach().cpu().float().contiguous()
        h.update(json.dumps(list(value.shape), separators=(",", ":")).encode() + b"\0")
        h.update(struct.pack("<" + "f" * value.numel(), *value.flatten().tolist()))
    return h.hexdigest()


def tensor_trace(scenario, seed, steps, *, trajectory=False):
    """Small synthetic episode using real SMTKSystem, HRM and ledger, no external LM."""
    import torch
    from smtk.system import SMTKSystem
    from smtk.hrm import HRMController
    limit = MAX_TRAJECTORY_STEPS if trajectory else MAX_STEPS
    if scenario not in {"satisfied", "missed", "cancelled"} or not 1 <= steps <= limit or not 0 <= seed < 2**31:
        raise ValueError("invalid steps or seed")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    device = torch.device("cpu")
    model = SMTKSystem(vocab_size=256, device=device).eval()
    model.commit, cid = make_automaton()
    hrm = HRMController(8, 8, 4, 4).eval()
    state = hrm.init_state(device)
    q = torch.zeros(model.d_mv_post)
    base = torch.randint(0, 256, (16,))
    trace = []
    with torch.no_grad():
        for t in range(steps):
            obs = observation(scenario, t)
            # The fast/slow controller receives observable prior debt and event flags.
            # HRM outputs are untrained; effective drift tightening comes from SMTK.
            prior = model.commit.commitments[cid]
            x = torch.tensor([t / MAX_STEPS, float(prior.state.value == "violated"),
                              float(obs["satisfied"]), float(obs["cancelled"])])
            before = model.I().detach().clone()
            pre_state = tensor_digest(before, state.h_fast, state.h_slow, q) if trajectory else None
            prior_bank = model.ledger.mv_post_bank()
            prior_hits = model.alloc.retrieve(q, prior_bank) if t else []
            features = torch.zeros(16)
            features[:4] = x
            state = hrm.step_fast(state, x)
            state = hrm.step_slow(state, x)
            temperature, drift = hrm.temperature(state), hrm.drift_budget(state)
            out = model.step(t, base, torch.randn(64), features,
                             torch.zeros(16), q, sample=False,
                             temperature=temperature, drift_budget=drift, obs_meta=obs)
            effective = drift * (0.6 if out.meta["violations"] else 1.0)
            q = out.mv_post
            trace.append({
                "t": t, "action_token": out.action,
                "refusal_token": out.action == model.REFUSE_TOKEN,
                "welfare_refusal_condition": model.welfare.last_refusal_t == t,
                "commitment_state": model.commit.commitments[cid].state.value,
                "identity_delta_norm": float((model.I().detach() - before).norm()),
                "effective_drift_budget": effective,
                "prior_retrieval": [{"idx": h.idx, "score": h.score} for h in prior_hits],
                "context_tokens": out.ctx_tokens.numel(),
                "temperature": temperature, "drift_budget": drift,
                "residual_norm": float(out.residual.norm()),
                "mv_pre_dim": out.mv_pre.numel(), "mv_post_dim": q.numel(),
                "ledger_records": len(model.ledger.records),
                "neighbors": model.ledger.retrieve_neighbors(q, k=3),
                "meta": out.meta,
            })
            if trajectory:
                trace[-1].update(identity_before_sha256=tensor_digest(before),
                                 identity_after_sha256=tensor_digest(model.I()),
                                 state_before_sha256=pre_state,
                                 state_after_sha256=tensor_digest(model.I(), state.h_fast, state.h_slow, q))
    return trace


def build(scenario, steps, seed, tensors=False):
    if not 0 <= seed < 2**31:
        raise ValueError("invalid seed")
    receipt = {"schema": SCHEMA, "scope": "synthetic_research_only",
               "scenario": scenario, "steps": steps, "seed": seed,
               "source": source_receipt(),
               "commitment_trace": commitment_trace(scenario, steps),
               "tensor_trace": tensor_trace(scenario, seed, steps) if tensors else None,
               "limitations": [
                   "Synthetic observations, not verified real-world outcomes.",
                   "Tensor mode uses random untrained ToyLM and HRM weights, not Goose logits.",
                   "Welfare and refusal are research proxies, not evidence of subjective experience.",
                   "No memory writeback, action dispatch, or automatic promotion."
               ]}
    return receipt


def encode(receipt):
    data = (json.dumps(receipt, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    if len(data) > MAX_BYTES:
        raise ValueError("receipt too large")
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenario", choices=["satisfied", "missed", "cancelled"], default="missed")
    p.add_argument("--steps", type=int, choices=range(1, MAX_STEPS+1), default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tensor", action="store_true", help="Optional CPU Torch simulation")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data = encode(build(args.scenario, args.steps, args.seed, args.tensor))
    with args.out.open("xb") as f:
        f.write(data)
    print(f"Evidence: {args.out} sha256={hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
