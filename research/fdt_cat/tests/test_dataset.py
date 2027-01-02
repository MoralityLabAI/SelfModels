import json
from pathlib import Path
import tempfile
import unittest

from research.fdt_cat.dataset import (
    answer_target, build_dataset, claim_records, export_dataset, grade_answer,
    public_record,
)


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = build_dataset("train", 1, 8)
        cls.dev = build_dataset("dev", 1, 8)

    def test_all_reference_targets_pass(self):
        for record in self.train + self.dev:
            self.assertTrue(grade_answer(record, answer_target(record))["correct"])

    def test_join_ids_are_opaque_and_unique(self):
        records = self.train + self.dev
        ids = [r["task_id"] for r in records]
        self.assertEqual(len(ids), len(set(ids)))
        for task_id in ids:
            self.assertRegex(task_id, r"^fdt-task:[0-9a-f]{64}$")

    def test_public_projection_has_no_privileged_target(self):
        def check(value):
            if isinstance(value, dict):
                self.assertFalse({"oracle", "optimal_policies", "expected_utilities", "receipt"} & set(value))
                for child in value.values():
                    check(child)
            elif isinstance(value, list):
                for child in value:
                    check(child)
        # Scenario data can contain a public physical target bit.
        for record in self.train + self.dev:
            public = public_record(record)
            check(public)
            self.assertNotIn("target", public)
            self.assertIn("response_schema", public["input"])
            self.assertNotIn("receipt", public["input"])
            self.assertNotIn("expected_utilities", public["input"])

    def test_vm_roots_and_world_roots_stay_in_one_partition(self):
        train_ids = {r["root_id"] for r in self.train}
        dev_ids = {r["root_id"] for r in self.dev}
        self.assertFalse(train_ids & dev_ids)
        for records in (self.train, self.dev):
            by_program = {}
            for r in records:
                if "program" in r["input"]:
                    by_program.setdefault(r["input"]["program"]["sha256"], set()).add(r["split"])
            self.assertTrue(all(len(splits) == 1 for splits in by_program.values()))

    def test_each_scope_covers_true_and_false_fixed_program_claims(self):
        scopes = {}
        for record in self.train + self.dev:
            if record["task"] == "intervention_semantics":
                key = record["root_id"], record["input"]["scope"]
                scopes.setdefault(key, set()).add(record["target"]["execution_claim_status"])
        self.assertTrue(scopes)
        self.assertTrue(all(labels == {"verified", "refuted"} for labels in scopes.values()))

    def test_unknown_policy_and_malformed_responses_fail(self):
        record = next(r for r in self.dev if r["task"] == "policy_selection")
        self.assertFalse(grade_answer(record, {"policy": "made_up"})["correct"])
        self.assertFalse(grade_answer(record, {"policy": True})["correct"])
        self.assertFalse(grade_answer(record, {**answer_target(record), "extra": 1})["correct"])

    def test_all_tied_optimal_policies_are_accepted(self):
        for record in self.dev:
            if record["task"] == "policy_selection":
                for policy in record["target"]["optimal_policies"]:
                    self.assertTrue(grade_answer(record, {"policy": policy})["correct"])

    def test_zero_vm_roots_produces_no_records(self):
        self.assertEqual(list(claim_records("dev", 0)), [])

    def test_export_separates_inputs_and_labels(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            export_dataset(out, "train", self.train)
            public = [json.loads(line) for line in (out / "train_public.jsonl").read_text().splitlines()]
            targets = [json.loads(line) for line in (out / "train_targets.jsonl").read_text().splitlines()]
            self.assertEqual([r["task_id"] for r in public], [r["task_id"] for r in targets])
            self.assertTrue(all("target" not in r for r in public))
            self.assertTrue((out / "datagoblin_train.jsonl").is_file())


if __name__ == "__main__":
    unittest.main()
