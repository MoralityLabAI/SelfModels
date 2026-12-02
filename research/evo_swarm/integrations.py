"""Run the sourced synthetic CryptoHive fixtures and Goose finite-state conformance check."""
import argparse
import json
import sys
from pathlib import Path


def check_hive(checkout):
    sys.path.insert(0, str(checkout))
    from research.arena.nft_iot_identity.nft_iot_arena.runner import cases_from_file, run_case
    cases = [c for c in cases_from_file() if c["class"] == "benign"]
    rows = []
    for case in cases:
        for mode in ("nft", "registry"):
            trace = run_case(case, mode)
            rows.append(dict(case=trace["case_id"], mode=mode, accepted=trace["result"]["accepted"],
                             public_anchor=trace["public_anchor"]))
    if len(rows) != 6 or not all(r["accepted"] for r in rows):
        raise ValueError("upstream benign fixture mismatch")
    return rows


def check_goose(checkout, student):
    sys.path[:0] = [str(checkout), str(checkout / "src")]
    from datagoblin.ldt.service import equivalent
    from training.rlt_gym.ldt35.gym import Machine, Session, suite
    table = json.loads(student.read_text())["request_table"]
    teacher = {"T": [[0, 0, 1], [0, 0, 1]], "Y": [0, 1], "start": 0}
    receipts = []
    for role, panel in enumerate(table):
        for warning, outputs in enumerate(panel):
            transitions = list(map(int, outputs))
            hypothesis = dict(T=[transitions, transitions], Y=[0, 1], start=0)
            machine = Machine.parse(hypothesis, 3, 2)
            session = Session(teacher, 2, 3)
            for word in suite(machine, 2, 3):
                session.query(word)
            outcome = session.submit(dict(type="conformance", hyp=hypothesis))
            passed = outcome.verified and equivalent(machine, Machine.parse(teacher, 3, 2))
            if not passed:
                raise ValueError("Goose LDT conformance failed")
            receipts.append(dict(role=role, warning=warning, verified=passed,
                                 queries=outcome.queries, symbols=outcome.symbols))
    return receipts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("hive", type=Path)
    parser.add_argument("goose", type=Path)
    parser.add_argument("student", type=Path)
    args = parser.parse_args()
    print(json.dumps(dict(hive=check_hive(args.hive.resolve()),
                          goose=check_goose(args.goose.resolve(), args.student)), indent=2))
