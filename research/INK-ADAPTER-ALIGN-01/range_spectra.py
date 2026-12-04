"""Read selected LoRA factors from a private Tinker export via byte ranges."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen

import numpy as np

from live import read_rows
from panel import write_json
from spectra import low_rank_spectrum

ATTENTION = re.compile(r"^language_model\.layers\.(\d+)\.attn\.(wq_du|wo_ud)\.lora_A\.weight$")
MAX_RANGE = 8 * 1024 * 1024


def fetch(url, start, length):
    if not 0 < length <= MAX_RANGE:
        raise ValueError("requested range exceeds limits")
    end = start + length - 1
    request = Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urlopen(request, timeout=30) as response:
        if response.status != 206 or not response.headers.get("Content-Range", "").startswith(
            f"bytes {start}-{end}/"
        ):
            raise ValueError("storage returned a different byte range")
        raw = response.read(length + 1)
    if len(raw) != length:
        raise ValueError("short factor range")
    return raw


def decode(raw, dtype, shape):
    if dtype == "BF16":
        value = (np.frombuffer(raw, dtype="<u2").astype("<u4") << 16).view("<f4")
    else:
        types = {"F64": "<f8", "F32": "<f4", "F16": "<f2"}
        value = np.frombuffer(raw, dtype=types[dtype])
    return value.reshape(shape).astype(np.float64)


def inspect_ranges(url):
    prefix = fetch(url, 0, 8)
    header_size = int.from_bytes(prefix, "little")
    raw_header = fetch(url, 8, header_size)
    header = json.loads(raw_header)
    selected = [key for key in header if ATTENTION.fullmatch(key)]
    layers = sorted({int(ATTENTION.fullmatch(key)[1]) for key in selected})
    if len(layers) < 3:
        raise ValueError("fewer than three supported attention layers")
    sample = [layers[0], layers[len(layers) // 2], layers[-1]]
    modules = {}
    for layer in sample:
        for projection in ("wq_du", "wo_ud"):
            key = f"language_model.layers.{layer}.attn.{projection}"
            factors = []
            hashes = []
            for factor in ("A", "B"):
                meta = header[f"{key}.lora_{factor}.weight"]
                start, stop = meta["data_offsets"]
                raw = fetch(url, 8 + header_size + start, stop - start)
                hashes.append(sha256(raw).hexdigest())
                factors.append(decode(raw, meta["dtype"], meta["shape"]))
            spectrum = low_rank_spectrum(*factors)
            modules[key] = {"singular_values": spectrum.tolist(), "factor_shapes": [list(a.shape) for a in factors],
                            "factor_sha256": hashes, "frobenius_norm": float(np.linalg.norm(spectrum))}
    return {"header_sha256": sha256(raw_header).hexdigest(), "selection": "first, middle and last attention layers",
            "layers": sample, "matrix": "unscaled B @ A", "modules": modules}


def run(checkpoints, arm, out):
    import tinker

    row = next(row for row in read_rows(checkpoints) if row["arm"] == arm)
    export = row["path"].split("/sampler_weights/")[0] + "/external_weights/spectral-diagnostic"
    urls = tinker.RestClient().get_external_weights_urls(export).result(timeout=35).urls
    url = next(url for name, url in urls.items() if Path(name).name == "adapter_model.safetensors")
    write_json(out, {"arm": arm, **inspect_ranges(url)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        run(args.checkpoints, args.arm, args.out)
    except Exception as error:
        print("Range diagnostic failed:", type(error).__name__, getattr(error, "status_code", None))
        raise SystemExit(1)
