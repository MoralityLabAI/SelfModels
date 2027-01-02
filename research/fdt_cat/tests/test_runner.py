import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from research.fdt_cat.model_client import ModelResponseError
from research.fdt_cat.runner import evaluate_model


class ModelRunnerTests(unittest.TestCase):
    def test_budget_public_inputs_task_interleaving_and_family_coverage(self):
        received = []

        def complete(public_input, task):
            self.assertNotIn("target", public_input)
            self.assertNotIn("expected_utilities", public_input)
            received.append((public_input, task))
            answer = ({"policy": "const0"} if task == "policy_selection" else
                      {"claim_status": "verified"} if task == "execution_claim" else
                      {"intervention_status": "valid_modified_model", "execution_claim_status": "verified"})
            return {"answer": answer, "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}}

        with tempfile.TemporaryDirectory() as temporary, patch("research.fdt_cat.model_client.ChatClient") as mock:
            mock.return_value.complete.side_effect = complete
            result = evaluate_model(Path(temporary), "http://localhost:8000/v1", "Inky-Mini", limit=36, roots=1)
            self.assertEqual(len(received), 36)
            self.assertEqual(result["attempted"], 36)
            self.assertEqual(set(t for _, t in received), {"policy_selection", "execution_claim", "intervention_semantics"})
            families = {data["case"]["family"] for data, task in received if task == "policy_selection"}
            self.assertEqual(len(families), 12)
            self.assertEqual(result["reported_usage"]["total_tokens"], {"calls_reporting": 36, "tokens": 432})

    def test_transport_errors_stay_in_denominator_and_receipts(self):
        with tempfile.TemporaryDirectory() as temporary, patch("research.fdt_cat.model_client.ChatClient") as mock:
            mock.return_value.complete.side_effect = ModelResponseError("transport")
            result = evaluate_model(Path(temporary), "http://localhost:8000/v1", "Inky-Mini", limit=3, roots=1)
            self.assertEqual((result["attempted"], result["errors"], result["correct"]), (3, 3, 0))
            rows = [json.loads(line) for line in (Path(temporary) / "model_calls.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 3)
            self.assertTrue(all(row["score"]["status"] == "request_error" for row in rows))

    def test_invalid_budgets_fail_before_transport(self):
        with tempfile.TemporaryDirectory() as temporary, patch("research.fdt_cat.model_client.ChatClient") as mock:
            for limit in (0, -1, 513, True):
                with self.assertRaises(ValueError):
                    evaluate_model(Path(temporary), "http://localhost:8000/v1", "Inky-Mini", limit=limit)
            mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
