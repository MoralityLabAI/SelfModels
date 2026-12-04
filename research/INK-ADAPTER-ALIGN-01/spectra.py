"""Compute LoRA update spectra from an authorized PEFT safetensors export."""

import argparse
from hashlib import sha256
from pathlib import Path
import re

from panel import write_json

FACTOR = re.compile(r"^(.*)\.lora_([AB])(\.[^.]+)?\.weight$")


def low_rank_spectrum(a, b):
    """Singular values of B @ A from two thin QR reductions."""
    import numpy as np

    if a.ndim < 2 or b.ndim < 2 or a.shape[:-2] != b.shape[:-2] or a.shape[-2] != b.shape[-1]:
        raise ValueError("incompatible LoRA factors or expert axes")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("non-finite LoRA factor")
    _, rb = np.linalg.qr(b, mode="reduced")
    _, ra = np.linalg.qr(a.swapaxes(-1, -2), mode="reduced")
    return np.linalg.svd(rb @ ra.swapaxes(-1, -2), compute_uv=False)


def inspect_adapter(path):
    from safetensors import safe_open

    modules = {}
    with safe_open(path, framework="pt", device="cpu") as weights:
        for name in weights.keys():
            matched = FACTOR.fullmatch(name)
            if matched:
                base, factor, slot = matched.groups()
                modules.setdefault((base, slot or ""), {})[factor] = name
        if not modules or any(set(pair) != {"A", "B"} for pair in modules.values()):
            raise ValueError("no complete PEFT LoRA factors")
        values = {
            base + slot: low_rank_spectrum(
                weights.get_tensor(pair["A"]).double().numpy(), weights.get_tensor(pair["B"]).double().numpy(),
            ).tolist()
            for (base, slot), pair in sorted(modules.items())
        }
    with path.open("rb") as stream:
        digest = sha256()
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return {"source_sha256": digest.hexdigest(), "matrix": "unscaled B @ A", "modules": values}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.out, inspect_adapter(args.adapter))
