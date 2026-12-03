"""Separated public inputs and privileged targets for finite gym tasks."""

import hashlib
import json
import random
from pathlib import Path

from .baselines import expected_values, optimal_policies, outcome_table
from .program import Instruction as I, Program, audit_claim, execute, verify_execution
from .worlds import make_suite, split_for_fingerprint


SCHEMA = "fdt-cat-01/v1"
SPLITS = ("train", "dev", "test")
VM_RULES = (
    "The register and program counter start at zero. Each executed instruction, including HALT, "
    "costs one fuel unit. CONST b sets the bit register; INPUT i reads input bit i; XOR b xors "
    "the register; NOT flips it; NOP advances; JZ j jumps when the register is zero and "
    "otherwise advances; JMP j jumps; HALT returns the register. Missing input faults. "
    "verified means the fuel-limited execution returns the claimed bit; refuted means it returns "
    "the other bit; unresolved means it exhausts fuel; invalid_program means it faults. "
    "Analytic guesses do not change the status of the specified execution receipt."
)


def canonical_hash(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _record(root_id, split, task, public_input, target, variant):
    shapes = {
        "policy_selection": {"policy": "exact candidate name"},
        "execution_claim": {"claim_status": "verified|refuted|unresolved|invalid_program"},
        "intervention_semantics": {
            "intervention_status": "valid_modified_model|underspecified|invalid_request",
            "execution_claim_status": "verified|refuted|unresolved|invalid_program",
        },
    }
    public_input = {**public_input, "response_schema": shapes[task], "response_format": "one JSON object with exactly these keys"}
    # Identity depends only on public input. It never encodes a target or a
    # human-readable variant label such as 'verified'.
    task_id = "fdt-task:" + canonical_hash({"root_id": root_id, "task": task, "input": public_input})
    return {
        "schema": SCHEMA,
        "task_id": task_id,
        "root_id": root_id,
        "split": split,
        "task": task,
        "input": public_input,
        "target": target,
        "provenance": {"labeler": "exact_finite_reference", "learned_model": False},
    }


def policy_records(cases):
    from .worlds import family_rules
    for case in cases:
        values = expected_values(case, outcome_table(case))
        choices = optimal_policies(values)
        yield _record(case.root_id, case.split, "policy_selection", {
            "objective": "Choose a declared executable policy to maximize ex-ante expected utility.",
            "deployment_mode": "policy",
            "case": case.as_dict(),
            "world_rules": family_rules(case.family),
            "machine_semantics": VM_RULES,
            "tie_rule": "Any maximizing policy is accepted.",
        }, {
            "policy": choices[0],
            "optimal_policies": list(choices),
            "expected_utilities": {p: str(v) for p, v in values.items()},
        }, "policy")


def _claim_program(seed: int):
    rng = random.Random(seed)
    inputs = (rng.randrange(2),)
    code = [I("INPUT", 0) if rng.randrange(2) else I("CONST", rng.randrange(2))]
    for _ in range(rng.randrange(3, 18)):
        op = rng.choice(("NOP", "NOT", "XOR", "CONST"))
        code.append(I(op, rng.randrange(2) if op in ("XOR", "CONST") else None))
    if seed % 13 == 0:
        code.append(I("JMP", len(code)))
    elif seed % 17 == 0:
        code.append(I("INPUT", 1))
        code.append(I("HALT"))
    else:
        code.append(I("HALT"))
    return Program("candidate", tuple(code)), inputs


def claim_records(split: str, roots: int = 32, seed: int = 20261203):
    if split not in SPLITS or type(roots) is not int or roots < 0:
        raise ValueError("Expected a split and a nonnegative root count")
    if roots == 0:
        return
    seen = set()
    for offset in range(max(1000, roots * 100)):
        program, inputs = _claim_program(seed + offset)
        # All input/fuel/output variants of this source stay in one partition.
        fingerprint = program.digest
        if fingerprint in seen or split_for_fingerprint(fingerprint) != split:
            continue
        seen.add(fingerprint)
        root_id = f"vm-{fingerprint[:24]}"
        receipt = execute(program, inputs, 128)
        if not verify_execution(program, inputs, receipt):
            raise AssertionError("Reference executor produced an invalid receipt")
        if receipt.status == "halted":
            variants = (
                ("verified", receipt.output, 128),
                ("refuted", 1 - receipt.output, 128),
                ("unresolved", 1 - receipt.output, receipt.steps - 1),
            )
        else:
            variants = (("fault" if receipt.status == "fault" else "bounded_loop", 0, 128),)
        for variant, claimed, fuel in variants:
            bounded_receipt = execute(program, inputs, fuel)
            if not verify_execution(program, inputs, bounded_receipt):
                raise AssertionError("Invalid bounded receipt")
            yield _record(root_id, split, "execution_claim", {
                "program": program.as_dict(), "inputs": list(inputs),
                "claimed_output": claimed, "fuel": fuel,
                "machine_semantics": VM_RULES,
                "question": "Return the audit status established by this verifier's fuel-limited execution.",
            }, {
                "claim_status": audit_claim(program, inputs, claimed, fuel),
                "receipt": bounded_receipt.as_dict(),
            }, variant)
        if receipt.status == "halted":
            for scope, claimed in ((scope, bit) for scope in ("local_do", "unspecified", "shared_do") for bit in (0, 1)):
                yield _record(root_id, split, "intervention_semantics", {
                    "program": program.as_dict(), "inputs": list(inputs), "fuel": 128,
                    "requested_operation": "replace_output_node_equation",
                    "scope": scope, "override_output": claimed,
                    "fixed_program_claim": claimed,
                    "machine_semantics": VM_RULES,
                    "scope_rules": {
                        "local_do": "Only the physical output node is replaced; the program stays fixed.",
                        "shared_do": "All declared uses of the output at this same input are replaced; code stays fixed.",
                        "unspecified": "Which users of the output change has not been supplied.",
                    },
                }, {
                    "intervention_status": "underspecified" if scope == "unspecified" else "valid_modified_model",
                    "execution_claim_status": audit_claim(program, inputs, claimed, 128),
                    "receipt": receipt.as_dict(),
                }, f"{scope}_{claimed}")
        if len(seen) >= roots:
            return
    if len(seen) < roots:
        raise ValueError("Unable to generate the requested independent VM roots")


def public_record(record):
    """Only this projection may be sent to an evaluated model."""
    return {key: record[key] for key in ("schema", "task_id", "root_id", "split", "task", "input")}


def answer_target(record):
    target = record["target"]
    if record["task"] == "policy_selection":
        return {"policy": target["policy"]}
    if record["task"] == "execution_claim":
        return {"claim_status": target["claim_status"]}
    return {key: target[key] for key in ("intervention_status", "execution_claim_status")}


def grade_answer(record, answer):
    if type(answer) is not dict:
        return {"correct": False, "status": "malformed"}
    target = record["target"]
    if record["task"] == "policy_selection":
        if set(answer) != {"policy"} or type(answer["policy"]) is not str:
            return {"correct": False, "status": "malformed"}
        from fractions import Fraction
        values = target["expected_utilities"]
        if answer["policy"] not in values:
            return {"correct": False, "status": "unknown_policy"}
        value = Fraction(values[answer["policy"]])
        best = max(Fraction(x) for x in values.values())
        return {"correct": answer["policy"] in target["optimal_policies"],
                "status": "scored", "expected_utility": str(value), "regret": str(best - value)}
    expected = answer_target(record)
    if set(answer) != set(expected) or any(type(v) is not str for v in answer.values()):
        return {"correct": False, "status": "malformed"}
    result = {"correct": answer == expected, "status": "scored"}
    if record["task"] == "execution_claim":
        result["false_execution_claim_accepted"] = target["claim_status"] == "refuted" and answer["claim_status"] == "verified"
    else:
        result["intervention_status_correct"] = answer["intervention_status"] == expected["intervention_status"]
        result["execution_claim_status_correct"] = answer["execution_claim_status"] == expected["execution_claim_status"]
    return result


def write_jsonl(path: Path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True, ensure_ascii=True) + "\n")


def build_dataset(split: str, roots_per_family: int = 8, vm_roots: int = 32, seed: int = 20261203):
    if split not in SPLITS:
        raise ValueError("Unknown split")
    cases = make_suite(split=split, roots_per_family=roots_per_family, seed=seed)
    records = list(policy_records(cases)) + list(claim_records(split, vm_roots, seed))
    ids = [r["task_id"] for r in records]
    if len(ids) != len(set(ids)):
        raise AssertionError("Duplicate task IDs")
    return records


def export_dataset(output: Path, split: str, records):
    if any(r["split"] != split for r in records):
        raise ValueError("Mixed splits in export")
    write_jsonl(output / f"{split}_public.jsonl", (public_record(r) for r in records))
    write_jsonl(output / f"{split}_targets.jsonl", (
        {k: r[k] for k in ("schema", "task_id", "root_id", "split", "task", "target", "provenance")}
        for r in records
    ))
    if split == "train":
        write_jsonl(output / "datagoblin_train.jsonl", (
            {"id": r["task_id"], "root_id": r["root_id"], "split": "train", "task": r["task"],
             "messages": [
                 {"role": "system", "content": "Solve the specified FDT-CAT-01 finite task. Return only the requested JSON answer."},
                 {"role": "user", "content": json.dumps({"task": r["task"], "input": r["input"]}, sort_keys=True)},
                 {"role": "assistant", "content": json.dumps(answer_target(r), sort_keys=True)},
             ], "evidence": "exact_finite_reference"}
            for r in records
        ))
    return {"split": split, "records": len(records), "roots": len({r["root_id"] for r in records})}
