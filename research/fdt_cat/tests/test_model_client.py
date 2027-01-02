"""Mocked transport tests; this suite performs no network requests."""

import io
from http.client import IncompleteRead
import json
import os
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

from research.fdt_cat.model_client import ChatClient, MAX_RESPONSE_BYTES, ModelResponseError, _NoRedirect


def envelope(content='{"policy":"const0"}', usage=None, finish_reason="stop"):
    result = {"choices": [{"finish_reason": finish_reason, "message": {"role": "assistant", "content": content}}]}
    if usage is not None:
        result["usage"] = usage
    return result


def response_bytes(value, status=200):
    response = Mock()
    response.getcode.return_value = status
    response.read.return_value = value if type(value) is bytes else json.dumps(value).encode()
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=False)
    return response


class ClientConfigurationTests(unittest.TestCase):
    def test_explicit_supported_endpoints(self):
        for base in ["http://localhost:8000/v1", "http://127.0.0.1:8000/v1/", "http://[::1]:8000/v1", "https://example.test/api/v1"]:
            with self.subTest(base=base):
                client = ChatClient(base, "Inky-Mini", api_key="")
                self.assertTrue(client.endpoint.endswith("/v1/chat/completions"))

    def test_unsafe_or_malformed_endpoints_rejected(self):
        urls = ["", "localhost:8000", "ftp://localhost/v1", "http://example.test/v1",
                "https://user:secret@example.test/v1", "https://example.test/v1?q=x",
                "https://example.test/v1?", "https://example.test/v1#x",
                "https://example.test/a/../v1", "https://example.test:99999/v1",
                "https://example.test/v1\n", "https:///v1", "http://localhost.evil/v1",
                "https://example.test/v1/chat/completions", "https://example.test\\evil/v1",
                "http://localhost../v1", "https://example..test/v1", "https://example>.test/v1"]
        for base in urls:
            with self.subTest(base=base), self.assertRaises(ValueError):
                ChatClient(base, "Inky-Mini")

    def test_invalid_model_budget_timeout_and_key(self):
        bad_kwargs = [{"model": ""}, {"model": "  "}, {"model": "inky\n"},
                      {"timeout": 0}, {"timeout": 61}, {"timeout": True},
                      {"timeout": float("nan")}, {"max_tokens": True},
                      {"max_tokens": 0}, {"api_key": "secret\n"}]
        for bad in bad_kwargs:
            kwargs = {"base_url": "http://localhost:8000/v1", "model": "inky"}
            kwargs.update(bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ChatClient(**kwargs)

    def test_redirect_handler_refuses_new_origin(self):
        self.assertIsNone(_NoRedirect().redirect_request(None, None, 302, "Found", {}, "https://other.test"))


class ClientRequestTests(unittest.TestCase):
    def setUp(self):
        self.client = ChatClient("http://localhost:8000/v1", "Inky-Mini", api_key="test-api-secret", timeout=13, max_tokens=123)

    def complete_with(self, value, task_input=None, task_type="policy_selection"):
        response = response_bytes(value)
        with patch.object(self.client._opener, "open", return_value=response) as mocked:
            result = self.client.complete(task_input or {"candidates": ["const0", "const1"]}, task_type)
        return result, mocked, response

    def test_routes_one_request_with_exact_model_and_auth(self):
        result, mocked, response = self.complete_with(envelope(usage={"prompt_tokens": 20, "completion_tokens": 4, "total_tokens": 24}))
        mocked.assert_called_once()
        request = mocked.call_args.args[0]
        self.assertEqual(request.full_url, "http://localhost:8000/v1/chat/completions")
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-api-secret")
        self.assertEqual(mocked.call_args.kwargs["timeout"], 13)
        body = json.loads(request.data)
        self.assertEqual(body["model"], "Inky-Mini")
        self.assertEqual(body["max_tokens"], 123)
        self.assertEqual(body["messages"][1]["role"], "user")
        self.assertEqual(json.loads(body["messages"][1]["content"]), {"candidates": ["const0", "const1"]})
        self.assertNotIn("test-api-secret", request.data.decode())
        self.assertEqual(result["answer"], {"policy": "const0"})
        self.assertEqual(result["usage"]["total_tokens"], 24)
        self.assertEqual(result["raw_response"], '{"policy":"const0"}')
        self.assertGreaterEqual(result["latency_seconds"], 0)
        response.read.assert_called_once_with(MAX_RESPONSE_BYTES + 1)
        self.assertNotIn("test-api-secret", json.dumps(result))

    def test_environment_key_is_optional_and_explicit_key_wins(self):
        with patch.dict(os.environ, {"FDT_CAT_API_KEY": "environment-key"}):
            inherited = ChatClient("http://localhost/v1", "inky")
            explicit = ChatClient("http://localhost/v1", "inky", api_key="explicit-key")
            disabled = ChatClient("http://localhost/v1", "inky", api_key="")
        for client, expected in [(inherited, "Bearer environment-key"), (explicit, "Bearer explicit-key"), (disabled, None)]:
            with patch.object(client._opener, "open", return_value=response_bytes(envelope())) as mocked:
                client.complete({}, "policy_selection")
            self.assertEqual(mocked.call_args.args[0].get_header("Authorization"), expected)

    def test_reference_labels_rejected_before_network(self):
        for task_input in [{"target": 0}, {"world": {"oracle": "answer"}},
                           {"items": [{"optimal_policies": ["const1"]}]},
                           {"expected_utilities": {}}, {"Target": "hidden"},
                           {"wrapper": {"target": 0}},
                           {"case": {"params": {"target": {"policy": "const0"}}}},
                           {"case": {"params": {"target": True}}},
                           {"case": {"params": {"nested": {"target": 0}}}},
                           {"case": {"params": {"bindings": {"target": "const1"}}}},
                           {"case": {"params": {"oracle": 0}}},
                           {"case": {"scenarios": [{"data": {"optimal_policies": ["const0"]}}]}}]:
            with self.subTest(task_input=task_input), patch.object(self.client._opener, "open") as mocked:
                with self.assertRaises(ValueError):
                    self.client.complete(task_input, "policy_selection")
                mocked.assert_not_called()

    def test_real_public_inputs_for_every_policy_family(self):
        from research.fdt_cat.dataset import answer_target, policy_records
        from research.fdt_cat.worlds import FAMILIES, make_case

        seen = set()
        for index, family in enumerate(FAMILIES):
            case = make_case(family, seed=20261203 + index, split="dev")
            record = next(policy_records((case,)))
            answer = answer_target(record)
            with self.subTest(family=family):
                result, mocked, _ = self.complete_with(
                    envelope(json.dumps(answer)), task_input=record["input"], task_type=record["task"],
                )
                self.assertEqual(result["answer"], answer)
                sent_input = json.loads(json.loads(mocked.call_args.args[0].data)["messages"][1]["content"])
                self.assertEqual(sent_input, record["input"])
                self.assertNotIn("target", sent_input)
                self.assertNotIn("expected_utilities", sent_input)
            seen.add(family)
        self.assertEqual(seen, set(FAMILIES))

    def test_real_generated_claim_and_intervention_inputs(self):
        from research.fdt_cat.dataset import answer_target, claim_records

        seen = set()
        for record in claim_records("dev", roots=2, seed=20261203):
            answer = answer_target(record)
            with self.subTest(task=record["task"], task_id=record["task_id"]):
                result, mocked, _ = self.complete_with(
                    envelope(json.dumps(answer)), task_input=record["input"], task_type=record["task"],
                )
                self.assertEqual(result["answer"], answer)
                mocked.assert_called_once()
            seen.add(record["task"])
        self.assertEqual(seen, {"execution_claim", "intervention_semantics"})

    def test_whole_reference_record_stays_rejected(self):
        from research.fdt_cat.dataset import policy_records
        from research.fdt_cat.worlds import make_case

        record = next(policy_records((make_case("source_inspection", 20261203),)))
        with patch.object(self.client._opener, "open") as mocked:
            with self.assertRaises(ValueError):
                self.client.complete(record, "policy_selection")
            mocked.assert_not_called()

    def test_input_must_be_json_and_task_type_known(self):
        for task_input, task_type in [(None, "policy_selection"), ({}, "unknown"),
                                      ({"x": float("inf")}, "policy_selection"),
                                      ({1: "number key"}, "policy_selection"),
                                      ({"x": object()}, "policy_selection")]:
            with patch.object(self.client._opener, "open") as mocked:
                with self.assertRaises(ValueError):
                    self.client.complete(task_input, task_type)
                mocked.assert_not_called()

    def test_all_task_answer_schemas(self):
        pairs = [("execution_claim", {"claim_status": "unresolved"})]
        for status in ("valid_modified_model", "underspecified", "invalid_request"):
            pairs.append(("intervention_semantics", {"intervention_status": status, "execution_claim_status": "refuted"}))
        for task_type, answer in pairs:
            result, _, _ = self.complete_with(envelope(json.dumps(answer)), task_type=task_type)
            self.assertEqual(result["answer"], answer)

    def test_response_routing_metadata_is_preserved(self):
        for model, response_id in [("server-inky-build", "chatcmpl-42"), (None, None)]:
            value = envelope()
            value.update({"model": model, "id": response_id})
            result, _, _ = self.complete_with(value)
            self.assertEqual(result["response_model"], model)
            self.assertEqual(result["response_id"], response_id)
            self.assertEqual(result["finish_reason"], "stop")


class ClientFailureTests(unittest.TestCase):
    def setUp(self):
        self.client = ChatClient("http://localhost:8000/v1", "Inky-Mini", api_key="never-print-this-key")

    def assert_failure(self, value, code, task_type="policy_selection"):
        with patch.object(self.client._opener, "open", return_value=response_bytes(value)) as mocked:
            with self.assertRaises(ModelResponseError) as caught:
                self.client.complete({}, task_type)
            self.assertEqual(caught.exception.code, code)
            self.assertNotIn("never-print-this-key", str(caught.exception))
            mocked.assert_called_once()

    def test_invalid_choice_envelopes(self):
        for value in [[], {}, {"choices": []}, {"choices": {}}, {"choices": [None]}, {"choices": [{}, {}]}]:
            code = "invalid_response_schema" if type(value) is list else "invalid_choices"
            self.assert_failure(value, code)

    def test_truncation_and_refusal(self):
        self.assert_failure(envelope(finish_reason="length"), "truncated")
        refused = envelope()
        refused["choices"][0]["message"]["refusal"] = "refused content with never-print-this-key"
        self.assert_failure(refused, "refused")
        self.assert_failure(envelope(finish_reason="tool_calls"), "unsupported_finish_reason")
        for finish_reason in ([], {}, True):
            self.assert_failure(envelope(finish_reason=finish_reason), "unsupported_finish_reason")

    def test_empty_and_nonstring_content(self):
        for content in [None, "", "   ", []]:
            self.assert_failure(envelope(content), "empty_content")

    def test_answer_must_be_strict_single_json_object(self):
        for content in ['```json\n{"policy":"const0"}\n```', 'Answer: {"policy":"const0"}',
                        '{"policy":"const0"} extra', '{"policy":"const0","policy":"const1"}', '<html>error</html>']:
            self.assert_failure(envelope(content), "invalid_answer_json")
        for content in ['[]', '{"policy":true}', '{"policy":""}', '{"policy":"const0","reason":"because"}']:
            self.assert_failure(envelope(content), "invalid_answer_schema")

    def test_status_values_and_extra_keys_rejected(self):
        self.assert_failure(envelope('{"claim_status":"nonterminating"}'), "invalid_answer_schema", "execution_claim")
        self.assert_failure(envelope('{"intervention_status":"valid","execution_claim_status":"verified"}'), "invalid_answer_schema", "intervention_semantics")

    def test_malformed_token_usage(self):
        for usage in [{"prompt_tokens": True}, {"completion_tokens": -1}, {"total_tokens": 3.5},
                      {"total_tokens": "4"}, {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 6}, []]:
            self.assert_failure(envelope(usage=usage), "invalid_usage")

    def test_invalid_response_bytes_and_body_limit(self):
        self.assert_failure(b"<html>never-print-this-key</html>", "invalid_response_json")
        self.assert_failure(b"\xff", "invalid_response_json")
        self.assert_failure(b"x" * (MAX_RESPONSE_BYTES + 1), "response_size_limit")

    def test_http_and_transport_errors_have_no_sensitive_details(self):
        errors = [
            HTTPError("https://example.test", 429, "never-print-this-key", {}, io.BytesIO(b"secret response")),
            URLError("never-print-this-key"),
            TimeoutError("never-print-this-key"),
            IncompleteRead(b"never-print-this-key"),
        ]
        for error in errors:
            with patch.object(self.client._opener, "open", side_effect=error) as mocked:
                with self.assertRaises(ModelResponseError) as caught:
                    self.client.complete({}, "policy_selection")
                self.assertNotIn("never-print-this-key", str(caught.exception))
                self.assertNotIn("secret response", str(caught.exception))
                mocked.assert_called_once()

    def test_key_echo_is_not_returned(self):
        self.assert_failure(envelope('{"policy":"never-print-this-key"}'), "credential_in_response")
        for field in ("model", "id"):
            value = envelope()
            value[field] = "never-print-this-key"
            self.assert_failure(value, "credential_in_response")

    def test_malformed_routing_metadata_is_rejected(self):
        for field in ("model", "id"):
            value = envelope()
            value[field] = 123
            self.assert_failure(value, "invalid_response_metadata")


if __name__ == "__main__":
    unittest.main()
