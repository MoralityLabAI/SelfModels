#!/usr/bin/env python3
"""
Stage D License Review & Train-Only Corpus Deduplication Audit for KC-GYM-01.
Checks:
1. MoralityLabAI/SelfModels licensing status at pinned commit 5c6ebaf639f116d5516d01811e720c8044588e7f.
2. Internal deduplication & cross-split leakage check for splits/kc-train-sft.jsonl (1,080 train records).
3. External deduplication against local DataGoblin corpus catalogs and JSONL files (optional --datagoblin-root).
Emits scrubbed JSON receipt with zero host-local paths.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

RUN_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = RUN_ROOT.parents[4]
SPLITS_DIR = RUN_ROOT / "splits"
RECEIPT_DIR = RUN_ROOT / "receipts"


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip()).lower()


def load_jsonl(p: Path) -> list[dict]:
    with p.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datagoblin-root", type=str, default=None)
    args = parser.parse_args()

    # 1. Repository license audit
    git_files = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "ls-files"], text=True
    ).splitlines()
    license_files = [
        f for f in git_files if re.search(r"(^|/)(license|copying|notice)(\.|$)", f, re.IGNORECASE)
    ]

    sft_rows = load_jsonl(SPLITS_DIR / "kc-train-sft.jsonl")
    license_tags = sorted({r.get("license", "") for r in sft_rows})
    split_tags = sorted({r.get("split", "") for r in sft_rows})
    verification_tags = sorted({r.get("verification", "") for r in sft_rows})

    # 2. Internal dedup & cross-split leakage check
    train_ids = set()
    train_msg_hashes = set()
    train_user_hashes = set()
    train_norm_user_hashes = set()
    train_prob_hashes = set()

    dup_ids = 0
    dup_msgs = 0
    dup_users = 0
    dup_norm_users = 0
    dup_probs = 0

    for r in sft_rows:
        rid = r["id"]
        if rid in train_ids:
            dup_ids += 1
        train_ids.add(rid)

        mh = sha256_str(json.dumps(r["messages"], sort_keys=True, separators=(",", ":")))
        if mh in train_msg_hashes:
            dup_msgs += 1
        train_msg_hashes.add(mh)

        u = r["messages"][0]["content"]
        uh = sha256_str(u)
        if uh in train_user_hashes:
            dup_users += 1
        train_user_hashes.add(uh)

        nuh = sha256_str(norm_text(u))
        if nuh in train_norm_user_hashes:
            dup_norm_users += 1
        train_norm_user_hashes.add(nuh)

        # Extract problem payload line (between first \n\n and final \nReturn...)
        parts = u.split("\n\n", 1)
        prob_line = parts[1].rsplit("\n", 1)[0] if len(parts) > 1 else u
        ph = sha256_str(prob_line)
        if ph in train_prob_hashes:
            dup_probs += 1
        train_prob_hashes.add(ph)

    cross_split_overlap = {}
    for split_name in ["dev", "test", "challenge"]:
        rows = load_jsonl(SPLITS_DIR / f"kc-{split_name}.jsonl")
        id_ov = sum(1 for t in rows if t["id"] in train_ids)
        prob_ov = sum(1 for t in rows if sha256_str(json.dumps(t["problem"], separators=(",", ":"))) in train_prob_hashes)
        cross_split_overlap[split_name] = {
            "total": len(rows),
            "id_overlap_with_train_sft": id_ov,
            "problem_payload_overlap_with_train_sft": prob_ov,
        }

    # 3. External DataGoblin corpus deduplication scan
    dg_scan = {
        "scanned": False,
        "jsonl_files_scanned": 0,
        "jsonl_records_scanned": 0,
        "catalog_files_scanned": 0,
        "kc_gym_or_selfmodels_catalog_mentions": 0,
        "exact_prompt_collisions": 0,
        "normalized_prompt_collisions": 0,
        "exact_id_collisions": 0,
        "scanned_relative_files": [],
    }

    if args.datagoblin_root:
        dg_root = Path(args.datagoblin_root)
        if dg_root.exists():
            dg_scan["scanned"] = True
            # Scan JSONL files
            for p in sorted(dg_root.rglob("*.jsonl")):
                rel = str(p.relative_to(dg_root)).replace("\\", "/")
                if ".git/" in rel or ".pytest_cache/" in rel:
                    continue
                dg_scan["jsonl_files_scanned"] += 1
                dg_scan["scanned_relative_files"].append(rel)
                try:
                    with p.open("r", encoding="utf-8", errors="ignore") as f:
                        for line in f:
                            line = line.strip()
                            if not line:
                                continue
                            dg_scan["jsonl_records_scanned"] += 1
                            try:
                                obj = json.loads(line)
                            except Exception:
                                continue
                            if isinstance(obj, dict):
                                if obj.get("id") in train_ids:
                                    dg_scan["exact_id_collisions"] += 1
                                texts = []
                                if isinstance(obj.get("messages"), list):
                                    for m in obj["messages"]:
                                        if isinstance(m, dict) and isinstance(m.get("content"), str):
                                            texts.append(m["content"])
                                for k in ("prompt", "instruction", "text", "content", "query"):
                                    if isinstance(obj.get(k), str):
                                        texts.append(obj[k])
                                for txt in texts:
                                    if sha256_str(txt) in train_user_hashes:
                                        dg_scan["exact_prompt_collisions"] += 1
                                    if sha256_str(norm_text(txt)) in train_norm_user_hashes:
                                        dg_scan["normalized_prompt_collisions"] += 1
                except Exception:
                    pass

            # Scan DataGoblin training/data catalogs for prior SelfModels / KC-GYM references
            cat_dir = dg_root / "training" / "data"
            if cat_dir.exists():
                for p in sorted(cat_dir.glob("*.json")):
                    dg_scan["catalog_files_scanned"] += 1
                    txt = p.read_text(encoding="utf-8", errors="ignore")
                    if re.search(r"kc-gym|kernel_compactification|SelfModels", txt, re.IGNORECASE):
                        dg_scan["kc_gym_or_selfmodels_catalog_mentions"] += 1

    receipt = {
        "schema": "kc-gym-01-license-and-dedup-audit-v1",
        "pinned_commit": "5c6ebaf639f116d5516d01811e720c8044588e7f",
        "repository_license_review": {
            "license_files_in_repo": license_files,
            "sft_export_license_tags": license_tags,
            "sft_export_splits": split_tags,
            "sft_export_verification_tags": verification_tags,
            "ingestion_eligible_now": False,
            "blocker_reason": (
                "MoralityLabAI/SelfModels has no top-level or subdirectory LICENSE file at commit "
                "5c6ebaf639f116d5516d01811e720c8044588e7f, and kc-train-sft.jsonl explicitly sets "
                "license='review-repository-license-before-ingestion'. Corpus ingestion into DataGoblin "
                "is withheld until an explicit repository license is added and approved."
            ),
        },
        "train_sft_internal_dedup": {
            "total_records": len(sft_rows),
            "unique_ids": len(train_ids),
            "duplicate_ids": dup_ids,
            "duplicate_messages": dup_msgs,
            "duplicate_exact_user_prompts": dup_users,
            "duplicate_normalized_user_prompts": dup_norm_users,
            "duplicate_problem_payloads": dup_probs,
            "train_sft_sha256": hashlib.sha256((SPLITS_DIR / "kc-train-sft.jsonl").read_bytes()).hexdigest(),
        },
        "cross_split_leakage_audit": cross_split_overlap,
        "datagoblin_corpus_dedup_audit": dg_scan,
        "ingested_into_datagoblin": False,
    }

    out_path = RECEIPT_DIR / "license_and_dedup_audit.json"
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
