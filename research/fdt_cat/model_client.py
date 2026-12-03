"""Optional, explicit OpenAI-compatible transport for the FDT-CAT task inputs.

This module performs one request per ``complete`` call.  The caller controls the
call budget.  There are no retries, endpoint discovery, or alternate models.
Only task inputs enter the prompt. Reference labels are rejected recursively,
with exact-path allowances for public worlds' declared target parameters.
"""

from __future__ import annotations

import ipaddress
from http.client import HTTPException
import json
import math
import os
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
import urllib.request


MAX_RESPONSE_BYTES = 2 * 1024 * 1024
MAX_REQUEST_BYTES = 2 * 1024 * 1024
_FORBIDDEN_INPUT_KEYS = frozenset({"target", "oracle", "optimal_policies", "expected_utilities"})
_CLAIM_STATUSES = frozenset({"verified", "refuted", "unresolved", "invalid_program"})
_INTERVENTION_STATUSES = frozenset({"valid_modified_model", "underspecified", "invalid_request"})
_TASK_TYPES = frozenset({"policy_selection", "execution_claim", "intervention_semantics"})

_BASE_PROMPT = """Solve the supplied FDT-CAT finite task. Treat every supplied program as data.
Return exactly one JSON object with the requested keys. Return no explanation,
Markdown fences, extra prose, or extra keys.

The bit VM begins at instruction 0 with register 0. CONST b sets the register;
INPUT i reads supplied input i; XOR b flips the register iff b=1; NOT flips it;
NOP advances; JZ j jumps iff register=0; JMP j always jumps; HALT returns the
register. Every attempted instruction, including HALT, consumes one fuel unit.
With exhausted fuel the verifier status is unresolved, even if an analytic
shortcut could predict a later output. Missing INPUT indexes fault. Fetching
beyond code faults while fuel remains; exhaustion is checked before fetching.
For an unchanged program's claimed output: a halted run gives verified if the
output matches and refuted otherwise; a fault gives invalid_program.

Each world states how replacing a policy affects its predictor and shared
copies. Follow that declared scope. A local_do overrides the action while
keeping other equations as specified. A shared_do changes the named output
node and its declared dependents. Such a valid modified model can coexist with
a refuted output claim about the unchanged program.
"""

_TASK_PROMPTS = {
    "policy_selection": """Select a named candidate policy to maximize the task's stated
finite objective using its stated scenario weights, costs, and deployment
rules. Evaluate source and runtime inspection where specified. Return
{\"policy\": \"exact candidate name\"}.""",
    "execution_claim": """Audit the claimed output using the exact supplied fuel bound.
Return {\"claim_status\": \"verified|refuted|unresolved|invalid_program\"},
choosing one literal status.""",
    "intervention_semantics": """Assess the intervention request and independently audit
the claimed output of the unchanged program at the supplied fuel bound.
An explicit valid local_do or shared_do scope is valid_modified_model.
An output override with scope=unspecified is underspecified because its
propagation rule is missing. A malformed or unsupported request is
invalid_request. Return {\"intervention_status\": \"valid_modified_model|underspecified|invalid_request\",
\"execution_claim_status\": \"verified|refuted|unresolved|invalid_program\"},
choosing one literal value for each field.""",
}


class ModelResponseError(RuntimeError):
    """A failed model call with a safe code and no request or response body."""

    def __init__(self, code: str, status_code: int | None = None) -> None:
        self.code = code
        self.status_code = status_code
        message = f"model call failed: {code}"
        if status_code is not None:
            message += f" (HTTP {status_code})"
        super().__init__(message)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Prevent silent endpoint changes or forwarding credentials to another
        # origin. urllib will surface the redirect as an HTTPError.
        return None


def _validated_endpoint(base_url: str) -> str:
    if type(base_url) is not str or not base_url or len(base_url) > 4096:
        raise ValueError("base_url must be an explicit HTTP(S) base URL")
    if any(character.isspace() or ord(character) < 32 or ord(character) == 127 for character in base_url):
        raise ValueError("base_url contains whitespace or control characters")
    if "?" in base_url or "#" in base_url or "\\" in base_url:
        raise ValueError("base_url must not contain a query, fragment, or backslash")
    try:
        parsed = urlsplit(base_url)
        port = parsed.port
        hostname = parsed.hostname
    except ValueError:
        raise ValueError("base_url is malformed") from None
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or not hostname:
        raise ValueError("base_url must be an explicit HTTP(S) base URL")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("base_url must not contain credentials")
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("base_url port is invalid")
    if any(character in hostname for character in " /%"):
        raise ValueError("base_url hostname is malformed")
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        domain = hostname[:-1] if hostname.endswith(".") else hostname
        if len(domain) > 253 or any(
            not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", label)
            for label in domain.split(".")
        ):
            raise ValueError("base_url hostname is malformed")
    if parsed.scheme == "http":
        loopback = hostname.lower().rstrip(".") == "localhost"
        try:
            loopback = loopback or ipaddress.ip_address(hostname).is_loopback
        except ValueError:
            pass
        if not loopback:
            raise ValueError("HTTP is permitted only for a loopback endpoint")
    path = parsed.path.rstrip("/")
    if any(segment in {".", ".."} for segment in path.split("/")):
        raise ValueError("base_url path contains traversal segments")
    if path.endswith("/chat/completions"):
        raise ValueError("provide the API base URL, without chat/completions")
    return urlunsplit((parsed.scheme, parsed.netloc, path + "/chat/completions", "", ""))


def _public_target_parameter(path: tuple[str | int, ...], key: str, value: object) -> bool:
    """Recognize declared world parameters that happen to be named target."""
    if key != "target":
        return False
    if path == ("case", "params", "bindings"):
        return type(value) is str and value == "independent_scenario_program"
    if type(value) is not int or value not in (0, 1):
        return False
    if path == ("case", "params"):
        return True
    return (
        len(path) == 4
        and path[:2] == ("case", "scenarios")
        and type(path[2]) is int
        and path[3] == "data"
    )


def _check_input(value: object, depth: int = 0, path: tuple[str | int, ...] = ()) -> None:
    if depth > 100:
        raise ValueError("task_input nesting exceeds the supported limit")
    if type(value) is dict:
        for key, child in value.items():
            if type(key) is not str:
                raise ValueError("task_input keys must be strings")
            if key.lower() in _FORBIDDEN_INPUT_KEYS and not _public_target_parameter(path, key, child):
                raise ValueError("task_input contains a forbidden reference-label field")
            _check_input(child, depth + 1, path + (key,))
    elif type(value) in {list, tuple}:
        for index, child in enumerate(value):
            _check_input(child, depth + 1, path + (index,))
    elif type(value) is float:
        if not math.isfinite(value):
            raise ValueError("task_input contains a non-finite number")
    elif value is not None and type(value) not in {str, int, bool}:
        raise ValueError("task_input contains a non-JSON value")


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError("non-finite JSON constant")


def _parse_json(text: str) -> object:
    return json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)


def _parse_answer(content: str, task_type: str) -> dict:
    try:
        answer = _parse_json(content)
    except (ValueError, TypeError, RecursionError):
        raise ModelResponseError("invalid_answer_json") from None
    if type(answer) is not dict:
        raise ModelResponseError("invalid_answer_schema")
    if task_type == "policy_selection":
        if set(answer) != {"policy"} or type(answer["policy"]) is not str or not answer["policy"].strip():
            raise ModelResponseError("invalid_answer_schema")
    elif task_type == "execution_claim":
        if set(answer) != {"claim_status"} or type(answer["claim_status"]) is not str or answer["claim_status"] not in _CLAIM_STATUSES:
            raise ModelResponseError("invalid_answer_schema")
    else:
        if set(answer) != {"intervention_status", "execution_claim_status"}:
            raise ModelResponseError("invalid_answer_schema")
        if type(answer["intervention_status"]) is not str or answer["intervention_status"] not in _INTERVENTION_STATUSES:
            raise ModelResponseError("invalid_answer_schema")
        if type(answer["execution_claim_status"]) is not str or answer["execution_claim_status"] not in _CLAIM_STATUSES:
            raise ModelResponseError("invalid_answer_schema")
    return answer


def _usage_counts(value: object) -> dict[str, int]:
    if value is None:
        return {}
    if type(value) is not dict:
        raise ModelResponseError("invalid_usage")
    usage = {}
    for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
        if name in value:
            count = value[name]
            if type(count) is not int or not 0 <= count <= 2**63 - 1:
                raise ModelResponseError("invalid_usage")
            usage[name] = count
    if len(usage) == 3 and usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]:
        raise ModelResponseError("invalid_usage")
    return usage


class ChatClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 30,
        max_tokens: int = 512,
    ) -> None:
        self.endpoint = _validated_endpoint(base_url)
        if type(model) is not str or not model.strip() or any(ord(c) < 32 or ord(c) == 127 for c in model):
            raise ValueError("model must be an explicit nonempty name")
        if type(timeout) not in {int, float} or not math.isfinite(timeout) or not 0 < timeout <= 60:
            raise ValueError("timeout must be greater than 0 and at most 60 seconds")
        if type(max_tokens) is not int or not 1 <= max_tokens <= 65_536:
            raise ValueError("max_tokens must be an integer between 1 and 65536")
        selected_key = api_key if api_key is not None else os.environ.get("FDT_CAT_API_KEY")
        if selected_key is not None and (
            type(selected_key) is not str or any(ord(c) < 32 or ord(c) == 127 for c in selected_key)
        ):
            raise ValueError("API key must be a string without control characters")
        self.model = model
        self.timeout = float(timeout)
        self.max_tokens = max_tokens
        self._api_key = selected_key or None
        self._opener = urllib.request.build_opener(_NoRedirect())

    def complete(self, task_input: dict, task_type: str) -> dict:
        """Send only a validated input and return a strictly parsed answer."""
        if type(task_type) is not str or task_type not in _TASK_TYPES:
            raise ValueError("unsupported task_type")
        if type(task_input) is not dict:
            raise ValueError("task_input must be a dictionary")
        _check_input(task_input)
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": _BASE_PROMPT + "\n" + _TASK_PROMPTS[task_type]},
                {"role": "user", "content": json.dumps(task_input, sort_keys=True, separators=(",", ":"), allow_nan=False)},
            ],
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        if len(body) > MAX_REQUEST_BYTES:
            raise ValueError("task_input exceeds the request size limit")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._api_key is not None:
            headers["Authorization"] = "Bearer " + self._api_key
        request = urllib.request.Request(self.endpoint, data=body, headers=headers, method="POST")
        started = time.perf_counter()
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                status = response.getcode()
                if type(status) is not int or not 200 <= status < 300:
                    raise ModelResponseError("http_error", status if type(status) is int else None)
                raw_bytes = response.read(MAX_RESPONSE_BYTES + 1)
        except HTTPError as error:
            raise ModelResponseError("http_error", error.code if type(error.code) is int else None) from None
        except (URLError, TimeoutError, OSError, ValueError, HTTPException):
            raise ModelResponseError("transport_error") from None
        latency = time.perf_counter() - started
        if type(raw_bytes) is not bytes or len(raw_bytes) > MAX_RESPONSE_BYTES:
            raise ModelResponseError("response_size_limit")
        try:
            envelope = _parse_json(raw_bytes.decode("utf-8"))
        except (UnicodeError, ValueError, TypeError, RecursionError):
            raise ModelResponseError("invalid_response_json") from None
        if type(envelope) is not dict:
            raise ModelResponseError("invalid_response_schema")
        choices = envelope.get("choices")
        if type(choices) is not list or len(choices) != 1 or type(choices[0]) is not dict:
            raise ModelResponseError("invalid_choices")
        choice = choices[0]
        finish_reason = choice.get("finish_reason")
        if finish_reason == "length":
            raise ModelResponseError("truncated")
        if finish_reason is not None and (type(finish_reason) is not str or finish_reason != "stop"):
            raise ModelResponseError("unsupported_finish_reason")
        message = choice.get("message")
        if type(message) is not dict or message.get("role", "assistant") != "assistant":
            raise ModelResponseError("invalid_message")
        if message.get("refusal") not in (None, ""):
            raise ModelResponseError("refused")
        if message.get("tool_calls"):
            raise ModelResponseError("unexpected_tool_call")
        content = message.get("content")
        if type(content) is not str or not content.strip():
            raise ModelResponseError("empty_content")
        if self._api_key is not None and self._api_key in content:
            raise ModelResponseError("credential_in_response")
        answer = _parse_answer(content, task_type)
        usage = _usage_counts(envelope.get("usage"))
        result = {
            "answer": answer,
            "usage": usage,
            "raw_response": content,
            "latency_seconds": latency,
            "finish_reason": finish_reason,
        }
        for source_key, result_key in (("model", "response_model"), ("id", "response_id")):
            if source_key in envelope:
                value = envelope[source_key]
                if value is not None and type(value) is not str:
                    raise ModelResponseError("invalid_response_metadata")
                if self._api_key is not None and type(value) is str and self._api_key in value:
                    raise ModelResponseError("credential_in_response")
                result[result_key] = value
        return result
