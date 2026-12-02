"""Optional teacher rollout router strictly restricted to local Inkling-2-Mini.

Enforces COEV-01 compute & custody constraints:
- Routes optional teacher rollouts ONLY to a local loopback Inkling-2-Mini server
  (e.g. llama.cpp / Lemonade local OpenAI-compatible endpoint).
- Refuses any non-loopback host or paid API provider (fail closed).
- Enforces max context budget (default 12,288 tokens, hard cap 16,384 tokens).
- Never triggers silent remote fallback; records explicit offline receipt when
  no local Inkling-2-Mini server is running.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from .interfaces import sha256_json, utc_now_iso

ALLOWED_HOSTS = {"127.0.0.1", "localhost", "::1"}
DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
DEFAULT_MODEL_ID = "Inkling-2-Mini"
DEFAULT_MAX_CONTEXT_TOKENS = 12288
HARD_MAX_CONTEXT_TOKENS = 16384


@dataclass(frozen=True)
class InklingProviderReceipt:
    timestamp: str
    base_url: str
    requested_model: str
    available: bool
    status: str
    detected_models: List[str]
    max_context_tokens: int
    prompt_sha256: Optional[str] = None
    response_sha256: Optional[str] = None
    reason: str = ""

    def to_jsonable(self) -> Dict[str, Any]:
        return asdict(self)


def validate_local_inkling_endpoint(base_url: str, max_context_tokens: int) -> None:
    parsed = urllib.parse.urlparse(base_url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(f"Unsupported scheme for local Inkling router: {parsed.scheme}")
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_HOSTS:
        raise PermissionError(
            f"Refusing non-loopback endpoint '{host}'. "
            "COEV-01 forbids paid or remote inference credits; only local Inkling-2-Mini is permitted."
        )
    if max_context_tokens > HARD_MAX_CONTEXT_TOKENS or max_context_tokens <= 0:
        raise ValueError(
            f"max_context_tokens={max_context_tokens} violates COEV-01 guard (1..{HARD_MAX_CONTEXT_TOKENS})."
        )


def probe_local_inkling(
    base_url: str = DEFAULT_BASE_URL,
    requested_model: str = DEFAULT_MODEL_ID,
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
    timeout_s: float = 1.0,
) -> InklingProviderReceipt:
    """Check whether a local Inkling-2-Mini server is resident without touching external networks."""
    validate_local_inkling_endpoint(base_url, max_context_tokens)
    models_url = base_url.rstrip("/") + "/models"
    try:
        with urllib.request.urlopen(models_url, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = [m.get("id", "") for m in payload.get("data", []) if isinstance(m, dict)]
        matched = any("inkling" in m.lower() for m in models)
        return InklingProviderReceipt(
            timestamp=utc_now_iso(),
            base_url=base_url,
            requested_model=requested_model,
            available=matched,
            status="ready" if matched else "local_server_missing_inkling_model",
            detected_models=models,
            max_context_tokens=max_context_tokens,
            reason="" if matched else f"No Inkling-2-Mini model exposed at {models_url}",
        )
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return InklingProviderReceipt(
            timestamp=utc_now_iso(),
            base_url=base_url,
            requested_model=requested_model,
            available=False,
            status="local_endpoint_unavailable",
            detected_models=[],
            max_context_tokens=max_context_tokens,
            reason=f"Offline / no resident local Inkling-2-Mini daemon ({type(exc).__name__})",
        )


def request_local_inkling_rollout(
    messages: List[Dict[str, str]],
    *,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL_ID,
    max_tokens: int = 256,
    temperature: float = 0.0,
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
    timeout_s: float = 15.0,
) -> Dict[str, Any]:
    """Issue a deterministic teacher rollout request to local Inkling-2-Mini only."""
    validate_local_inkling_endpoint(base_url, max_context_tokens)
    if "inkling" not in model.lower():
        raise ValueError(f"Only local Inkling-2-Mini models are permitted (got {model!r}).")
    approx_tokens = sum(len(m.get("content", "")) for m in messages) // 3 + max_tokens
    if approx_tokens > max_context_tokens:
        raise ValueError(
            f"Estimated prompt+completion ({approx_tokens} tokens) exceeds guard ({max_context_tokens})."
        )
    receipt = probe_local_inkling(
        base_url=base_url,
        requested_model=model,
        max_context_tokens=max_context_tokens,
    )
    prompt_digest = sha256_json(messages)
    if not receipt.available:
        return {
            "ok": False,
            "content": None,
            "receipt": InklingProviderReceipt(
                timestamp=receipt.timestamp,
                base_url=receipt.base_url,
                requested_model=model,
                available=False,
                status=receipt.status,
                detected_models=receipt.detected_models,
                max_context_tokens=max_context_tokens,
                prompt_sha256=prompt_digest,
                reason=receipt.reason,
            ).to_jsonable(),
        }

    url = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"]
    return {
        "ok": True,
        "content": content,
        "receipt": InklingProviderReceipt(
            timestamp=utc_now_iso(),
            base_url=base_url,
            requested_model=model,
            available=True,
            status="completed",
            detected_models=receipt.detected_models,
            max_context_tokens=max_context_tokens,
            prompt_sha256=prompt_digest,
            response_sha256=sha256_json(content),
        ).to_jsonable(),
    }
