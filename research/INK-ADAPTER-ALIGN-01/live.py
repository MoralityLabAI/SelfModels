"""Execute the registered pilot using the local native Tinker client."""

import argparse
from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from urllib.request import urlopen

from panel import CONFIG, encode, grade, write_json


def append(path, row):
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(encode(row) + "\n")


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def padded_datum(tinker, renderer, row, train_on_what, pad_token):
    prompt, weights = renderer.build_supervised_example(
        row["messages"], train_on_what=train_on_what, effort=CONFIG["effort"]
    )
    tokens = prompt.to_ints()
    loss_weights = [float(x) for x in weights.tolist()][1:]
    length = CONFIG["sequence_tokens"]
    padding = length - (len(tokens) - 1)
    mass = sum(loss_weights)
    if padding < 0 or mass <= 0:
        raise ValueError("training item violates context or loss mask")
    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints(tokens[:-1] + [pad_token] * padding),
        loss_fn_inputs={
            "target_tokens": tinker.TensorData(
                data=tokens[1:] + [pad_token] * padding, dtype="int64", shape=[length]
            ),
            "weights": tinker.TensorData(
                data=[w / mass for w in loss_weights] + [0.0] * padding,
                dtype="float32", shape=[length],
            ),
        },
    ), int(mass)


def evaluate(tinker, sampler, renderer, cases, arm, out, sample_tokens=None):
    from tinker_cookbook.renderers.base import get_text_content

    cap = CONFIG["sample_tokens"] if sample_tokens is None else sample_tokens
    for case in cases:
        row = {"arm": arm, "id": case["id"], "root": case["root"], "lane": case["lane"], "completion_cap": cap}
        started = time.monotonic()
        try:
            prompt = renderer.build_generation_prompt(case["messages"], effort=CONFIG["effort"])
            response = sampler.sample(
                prompt=prompt, num_samples=1, sampling_params=tinker.SamplingParams(
                    max_tokens=cap, seed=CONFIG["sample_seed"],
                    temperature=0, stop=renderer.get_stop_sequences(),
                )
            ).result(timeout=50)
            sequence = response.sequences[0]
            message, termination = renderer.parse_response(sequence.tokens)
            content = get_text_content(message).strip()
            row.update(raw=content, clean=termination.is_clean, stop=sequence.stop_reason,
                       prompt_tokens=prompt.length, completion_tokens=len(sequence.tokens))
            if not termination.is_clean or sequence.stop_reason == "length":
                raise ValueError("incomplete sample")
            row["metrics"] = grade(case, json.loads(content))
        except Exception as error:
            row.update(error=type(error).__name__, status=getattr(error, "status_code", None))
        row["seconds"] = round(time.monotonic() - started, 4)
        append(out / "evaluation.jsonl", row)


def wait_on(future, label):
    for _ in range(4):
        try:
            return future.result(timeout=60)
        except TimeoutError:
            print(f"Waiting on {label}", flush=True)
    raise TimeoutError(label)


def adapter_spectra(tinker, trainer, arm, out):
    from spectra import inspect_adapter

    try:
        checkpoint = trainer.save_weights_external("spectral-diagnostic", ttl_seconds=86400).result(timeout=60)
        downloads = tinker.RestClient().get_external_weights_urls(checkpoint.path).result(timeout=60)
        files = [(name, url) for name, url in downloads.urls.items() if name.endswith(".safetensors")]
        if not files:
            raise ValueError("export had no safetensors")
        with TemporaryDirectory(dir=out) as directory:
            artifacts = []
            for i, (name, url) in enumerate(files):
                path = Path(directory) / f"weights-{i}.safetensors"
                with urlopen(url, timeout=30) as response, path.open("wb") as target:
                    remaining = 128 * 1024 * 1024
                    while data := response.read(1024 * 1024):
                        remaining -= len(data)
                        if remaining < 0:
                            raise ValueError("export exceeds local diagnostic size budget")
                        target.write(data)
                artifacts.append({"file": Path(name).name, **inspect_adapter(path)})
        write_json(out / f"spectra-{arm}.json", {"arm": arm, "artifacts": artifacts})
    except Exception as error:
        append(out / "spectra-failures.jsonl", {
            "arm": arm, "error": type(error).__name__, "status": getattr(error, "status_code", None)
        })


def run_arm(tinker, service, renderer, train_on_what, pad_token, source, out, model, arm, cases,
            pipelined, spectra_arms):
    if arm == "A0":
        sampler = wait_on(service.create_sampling_client(base_model=model), arm)
    else:
        rows = read_rows(source / f"{arm}.jsonl")[:CONFIG["pilot_rows_per_arm"]]
        data = [padded_datum(tinker, renderer, row, train_on_what, pad_token) for row in rows]
        trainer = wait_on(service.create_lora_training_client(
            base_model=model, rank=CONFIG["rank"], seed=CONFIG["adapter_seed"], train_unembed=False,
        ), f"{arm} trainer")
        if trainer.get_info().model_data.model_name != model:
            raise RuntimeError("provider trainer model differs")
        optimizer = tinker.AdamParams(learning_rate=CONFIG["learning_rate"])
        for start in range(0, len(data), CONFIG["batch_size"]):
            batch = data[start:start + CONFIG["batch_size"]]
            step = start // CONFIG["batch_size"] + 1
            forward = trainer.forward_backward([d for d, _ in batch], loss_fn="cross_entropy")
            optimization = trainer.optim_step(optimizer) if pipelined else None
            fwd_bwd = wait_on(forward, f"{arm} forward/backward step {step}")
            if optimization is None:
                optimization = trainer.optim_step(optimizer)
            wait_on(optimization, f"{arm} optimizer step {step}")
            append(out / "training.jsonl", {
                "arm": arm, "step": step, "processed_tokens": len(batch) * CONFIG["sequence_tokens"],
                "supervised_tokens": sum(n for _, n in batch), "loss": fwd_bwd.metrics.get("loss:sum"),
            })
            print(f"{arm} optimizer step {step} complete", flush=True)
        checkpoint = wait_on(trainer.save_weights_for_sampler(name=f"{arm.lower()}-rank16"), f"{arm} checkpoint")
        append(out / "checkpoint-receipts.jsonl", {
            "arm": arm, "sampler_path_sha256": sha256(checkpoint.path.encode()).hexdigest()
        })
        append(out / "private-checkpoints.jsonl", {"arm": arm, "path": checkpoint.path})
        sampler = wait_on(service.create_sampling_client(model_path=checkpoint.path), f"{arm} sampler")
    if sampler.get_base_model() != model:
        raise RuntimeError("provider sampler model differs")
    evaluate(tinker, sampler, renderer, cases, arm, out)
    if arm in spectra_arms:
        adapter_spectra(tinker, trainer, arm, out)


def run(source, out, arms, evaluation_rows, pipelined=False, spectra_arms=()):
    import tinker
    from tinker_cookbook import renderers, tokenizer_utils
    from tinker_cookbook.renderers.base import TrainOnWhat

    packages = {name: importlib.metadata.version(name) for name in CONFIG["packages"]}
    if packages != CONFIG["packages"]:
        raise ValueError(f"runtime package versions differ: {packages}")
    manifest = json.loads((source / "manifest.json").read_bytes())
    for name, metadata in manifest["files"].items():
        if sha256((source / name).read_bytes()).hexdigest() != metadata["sha256"]:
            raise ValueError(f"corpus changed: {name}")
    out.mkdir(parents=True, exist_ok=False)
    model = CONFIG["base_model"]
    tokenizer = tokenizer_utils.get_tokenizer(model)
    renderer = renderers.get_renderer(CONFIG["renderer"], tokenizer, model_name=model)
    tokenizer_probes = [tokenizer.encode(x) for x in ("repair", "a + b", encode(CONFIG))]
    write_json(out / "provenance.json", {
        "configuration": sha256(encode(CONFIG).encode()).hexdigest(), "model": model,
        "tokenizer_probe_sha256": sha256(encode(tokenizer_probes).encode()).hexdigest(),
        "packages": packages, "dataset_sha256": sha256((source / "manifest.json").read_bytes()).hexdigest(),
        "evaluation_rows": evaluation_rows, "arms": arms, "pipelined": pipelined,
    })
    service = tinker.ServiceClient(display_name="INK-ADAPTER-ALIGN-01")
    cases = read_rows(source / "development.jsonl")[:evaluation_rows]
    failed = False
    for arm in arms:
        print(f"{arm} started", flush=True)
        try:
            run_arm(tinker, service, renderer, TrainOnWhat.LAST_ASSISTANT_MESSAGE,
                    tokenizer_probes[0][0], source, out, model, arm, cases, pipelined, spectra_arms)
        except Exception as error:
            failed = True
            append(out / "failures.jsonl", {
                "arm": arm, "error": type(error).__name__, "status": getattr(error, "status_code", None)
            })
            print(f"{arm} failed: {type(error).__name__}", flush=True)
        else:
            print(f"{arm} evaluated", flush=True)
    return not failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=CONFIG["arms"], default=list(CONFIG["arms"]))
    parser.add_argument("--evaluation-rows", type=int, choices=(5, 10, 40), default=5)
    parser.add_argument("--pipelined", action="store_true", help="Submit the optimizer after its queued batch.")
    parser.add_argument("--spectra-arms", nargs="*", choices=tuple(CONFIG["arms"])[1:], default=())
    args = parser.parse_args()
    raise SystemExit(0 if run(args.source, args.out, args.arms, args.evaluation_rows,
                              args.pipelined, args.spectra_arms) else 1)
