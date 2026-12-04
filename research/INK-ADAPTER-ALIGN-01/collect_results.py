"""Assemble public receipts and model cards from completed pilot arms."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from analyze import summarize
from live import read_rows
from panel import CONFIG, encode, grade, write_json, write_rows


def existing_rows(directory, name):
    path = directory / name
    return read_rows(path) if path.is_file() else []


def collect(directories, source, out):
    cases = {row["id"]: row for row in read_rows(source / "development.jsonl")}
    runs = [json.loads((d / "provenance.json").read_bytes()) for d in directories]
    invariant = {
        "configuration": sha256(encode(CONFIG).encode()).hexdigest(),
        "dataset_sha256": sha256((source / "manifest.json").read_bytes()).hexdigest(),
        "packages": CONFIG["packages"], "model": CONFIG["base_model"],
        "tokenizer_probe_sha256": runs[0]["tokenizer_probe_sha256"],
        "evaluation_rows": runs[0]["evaluation_rows"],
    }
    if any(any(run[key] != value for key, value in invariant.items()) for run in runs):
        raise ValueError("cannot pool runs with different provenance")
    receipts, training, answers, failures = [], [], [], []
    for d in directories:
        receipts.extend(existing_rows(d, "checkpoint-receipts.jsonl"))
        training.extend(existing_rows(d, "training.jsonl"))
        answers.extend(existing_rows(d, "evaluation.jsonl"))
        failures.extend(existing_rows(d, "failures.jsonl"))
    for row in answers:
        if "metrics" in row and grade(cases[row["id"]], json.loads(row["raw"])) != row["metrics"]:
            raise ValueError("live grade differs from recomputed metrics")
    report = summarize(answers)
    steps = Counter(record["arm"] for record in training)
    checkpoint_counts = Counter(record["arm"] for record in receipts)
    if any(count != 1 for count in checkpoint_counts.values()):
        raise ValueError("duplicate adapter checkpoints")
    expected_steps = CONFIG["pilot_rows_per_arm"] // CONFIG["batch_size"]
    for arm in report["arms"]:
        if arm != "A0" and (steps[arm] != expected_steps or checkpoint_counts[arm] != 1):
            raise ValueError(f"{arm} has no verified paired training receipt")
    report["unscored_arms"] = sorted(set(CONFIG["arms"]) - set(report["arms"]))
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "provenance.json", {"common": invariant, "runs": runs})
    write_json(out / "summary.json", report)
    write_rows(out / "evaluation.jsonl", answers)
    write_rows(out / "training.jsonl", training)
    write_rows(out / "checkpoint-receipts.jsonl", receipts)
    if failures:
        write_rows(out / "failures.jsonl", failures)
    write_cards(report, receipts, training, out)


def write_cards(report, receipts, training, out):
    text = [
        "# Pilot adapter cards",
        "",
        "These adapters are study instruments for finite development fixtures. The base is",
        f"`{CONFIG['base_model']}`. Each adapter uses rank {CONFIG['rank']}, initialization seed",
        f"{CONFIG['adapter_seed']}, native `{CONFIG['renderer']}`, cross-entropy, and the",
        "registered oracle corpus. The tiny shared panel supports descriptive results.",
        "The checkpoint fingerprints identify the private provider artifacts without including their paths.",
    ]
    for receipt in receipts:
        arm = receipt["arm"]
        rows = [row for row in training if row["arm"] == arm]
        count = report["arms"].get(arm)
        text.extend([
            "", f"## {arm} {CONFIG['arms'][arm]}", "",
            f"- Updates and processed tokens. {len(rows)} steps and {sum(r['processed_tokens'] for r in rows):,} tokens.",
            f"- Active target tokens. {sum(r['supervised_tokens'] for r in rows):,} at unit loss mass per example.",
            f"- Checkpoint fingerprint. `{receipt['sampler_path_sha256']}`.",
            (f"- Shared development panel. {count['optimal']}/{count['attempted']} optimal actions."
             if count else "- Shared development panel. The provider checkpoint has no complete scored panel."),
        ])
    (out / "MODEL_CARDS.md").write_bytes(("\n".join(text) + "\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    collect(args.runs, args.source, args.out)
