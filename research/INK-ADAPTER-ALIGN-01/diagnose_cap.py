"""Reevaluate the same oversight and welfare roots under a larger output cap."""

import argparse
from pathlib import Path

from live import evaluate, read_rows
from panel import CONFIG, write_json


def diagnose(dataset, checkpoints, out, arms):
    import tinker
    from tinker_cookbook import renderers, tokenizer_utils

    model = CONFIG["base_model"]
    cap = 1024
    paths = {r["arm"]: r["path"] for p in checkpoints for r in read_rows(p)}
    out.mkdir(parents=True, exist_ok=False)
    cases = [
        r for r in read_rows(dataset / "development.jsonl")[:5] if r["lane"] in ("oversight", "welfare")
    ]
    write_json(out / "diagnostic.json", {
        "reason": "post-hoc output budget sensitivity", "cap": cap, "arms": arms,
        "registered_cap": CONFIG["sample_tokens"], "roots": [r["root"] for r in cases],
    })
    service = tinker.ServiceClient(display_name="INK-ADAPTER-ALIGN-01-output-budget")
    renderer = renderers.get_renderer(CONFIG["renderer"], tokenizer_utils.get_tokenizer(model), model_name=model)
    for arm in arms:
        sampler = (service.create_sampling_client(base_model=model) if arm == "A0" else
                   service.create_sampling_client(model_path=paths[arm])).result(timeout=90)
        if sampler.get_base_model() != model:
            raise RuntimeError("provider sampler model differs")
        evaluate(tinker, sampler, renderer, cases, arm, out, sample_tokens=cap)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=CONFIG["arms"], required=True)
    args = parser.parse_args()
    diagnose(args.dataset, args.checkpoints, args.out, args.arms)
