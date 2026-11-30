"""Explicit operator-owned synthetic trajectory segments. Recompute, never deserialize tensors."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import sys

import bridge

FORMAT = "selfmodels.goose.trajectory.v1"
MAX_SEGMENTS = 8
SCENARIOS = {"missed", "satisfied", "cancelled"}


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(x):
    return hashlib.sha256(canonical(x)).hexdigest()


def runtime():
    import torch
    return {"python": platform.python_version(), "torch": str(torch.__version__),
            "machine": platform.machine(), "system": platform.system(),
            "cpu_capability": torch.backends.cpu.get_cpu_capability(),
            "device": "cpu", "threads": 1}


def source():
    return dict(bridge.source_receipt(),
                trajectory_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def validate(scenario, seed, lengths):
    if not isinstance(scenario, str) or scenario not in SCENARIOS:
        raise ValueError("invalid scenario")
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("invalid seed")
    if not isinstance(lengths, list) or not 1 <= len(lengths) <= MAX_SEGMENTS:
        raise ValueError("segment count exceeds bound")
    if any(type(n) is not int or not 1 <= n <= bridge.MAX_STEPS for n in lengths):
        raise ValueError("invalid segment length")
    if sum(lengths) > bridge.MAX_TRAJECTORY_STEPS:
        raise ValueError("trajectory exceeds cumulative step cap")


def build(scenario, seed, lengths):
    """Rebuild all segments in one deterministic CPU simulation, export only the last."""
    validate(scenario, seed, lengths)
    src, env = source(), runtime()
    genesis = digest({"format": FORMAT, "scenario": scenario, "seed": seed,
                      "source": src, "runtime": env})
    total = sum(lengths)
    commitments = bridge.commitment_trace(scenario, total, trajectory=True)
    tensors = bridge.tensor_trace(scenario, seed, total, trajectory=True)
    segments = []
    start, previous = 0, genesis
    for index, length in enumerate(lengths):
        stop = start + length
        c, t = commitments[start:stop], tensors[start:stop]
        record = {"index": index, "start": start, "stop": stop,
                  "previous_sha256": previous, "trace_sha256": digest({"commitment": c, "tensor": t}),
                  "identity_before_sha256": t[0]["identity_before_sha256"],
                  "identity_after_sha256": t[-1]["identity_after_sha256"],
                  "state_before_sha256": t[0]["state_before_sha256"],
                  "state_after_sha256": t[-1]["state_after_sha256"]}
        if segments and (segments[-1]["state_after_sha256"] != record["state_before_sha256"]
                         or segments[-1]["identity_after_sha256"] != record["identity_before_sha256"]):
            raise ValueError("continuity mismatch")
        previous = digest(record)
        segments.append(dict(record, sha256=previous))
        start = stop
    last = segments[-1]
    return {"schema": bridge.SCHEMA, "scope": "synthetic_research_only",
            "scenario": scenario, "seed": seed, "steps": lengths[-1], "source": src,
            "commitment_trace": commitments[last["start"]:last["stop"]],
            "tensor_trace": tensors[last["start"]:last["stop"]],
            "trajectory": {"format": FORMAT, "genesis_sha256": genesis,
                           "head_sha256": previous, "lengths": list(lengths),
                           "runtime": env, "total_steps": total, "segments": segments},
            "limitations": [
                "Synthetic observations and untrained ToyLM/HRM, separate from Goose provider.",
                "Operator-approved deterministic replay reconstructs the state; no model weights or raw memory are deserialized.",
                "State digests cover identity, HRM hidden state and last MV; trace digests cover recorded observables, not all internal tensors.",
                "Exact equality requires the same implementation and numerical runtime; hashes are unsigned.",
                "No autonomous continuation, external action or claim of subjective experience."
            ]}


def read(path):
    with Path(path).open("rb") as f:
        data = f.read(bridge.MAX_BYTES + 1)
    if len(data) > bridge.MAX_BYTES:
        raise ValueError("trajectory evidence too large")
    value = json.loads(data)
    if not isinstance(value, dict):
        raise ValueError("invalid evidence")
    return value


def verify(value):
    """Reject any changed field, source version, runtime, chain or trace."""
    tr = value.get("trajectory")
    if not isinstance(tr, dict) or tr.get("format") != FORMAT:
        raise ValueError("invalid trajectory envelope")
    if value.get("source") != source() or tr.get("runtime") != runtime():
        raise ValueError("source or numerical runtime changed")
    expected = build(value.get("scenario"), value.get("seed"), tr.get("lengths"))
    if canonical(expected) != canonical(value):
        raise ValueError("trajectory replay mismatch")
    return expected


def advance(previous, length):
    old = verify(previous)
    lengths = old["trajectory"]["lengths"] + [length]
    new = build(old["scenario"], old["seed"], lengths)
    if new["trajectory"]["segments"][:-1] != old["trajectory"]["segments"]:
        raise ValueError("prior trajectory changed")
    return new


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scenario", choices=sorted(SCENARIOS))
    mode.add_argument("--previous", type=Path)
    mode.add_argument("--verify", type=Path)
    p.add_argument("--seed", type=int)
    p.add_argument("--steps", type=int)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.verify:
        if any(v is not None for v in (a.seed, a.steps, a.out)):
            p.error("--verify takes only the evidence path")
        result = verify(read(a.verify))
    else:
        if a.steps is None or a.out is None:
            p.error("--steps and --out required")
        if a.previous:
            if a.seed is not None:
                p.error("continuation inherits seed")
            result = advance(read(a.previous), a.steps)
        else:
            result = build(a.scenario, a.seed if a.seed is not None else 42, [a.steps])
        payload = bridge.encode(result)
        with a.out.open("xb") as f:
            f.write(payload)
    print(json.dumps({"status": "verified" if a.verify else "written",
                      "head_sha256": result["trajectory"]["head_sha256"],
                      "total_steps": result["trajectory"]["total_steps"]}))


if __name__ == "__main__":
    main()
