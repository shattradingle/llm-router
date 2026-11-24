"""Ordered role routing over OpenAI-compatible providers."""

from __future__ import annotations

import http.client
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from ._coerce import as_int
from .config import DEFAULT_TIMEOUT, Config, Provider, chat_completions_url, load_config
from .keys import ProviderStatus, provider_status, resolve_provider_key
from .transport import PooledTransport, Transport

_DEFAULT_TRANSPORT = PooledTransport()
_STRIPPABLE_FEATURES = ("response_format", "reasoning_effort")

__all__ = [
    "CallResult",
    "ProviderStatus",
    "RoleCallError",
    "call_role",
    "estimate_cost_usd",
    "parse_route",
    "provider_status",
]


@dataclass(frozen=True)
class CallResult:
    """A successful routed call."""

    text: str
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0
    attempts: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": True,
            "text": self.text,
            "provider": self.provider,
            "model": self.model,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cost_usd": self.cost_usd,
            "latency_ms": self.latency_ms,
            "attempts": [dict(item) for item in self.attempts],
        }


class RoleCallError(RuntimeError):
    """Every route in a role chain failed; ``attempts`` carries per-route detail."""

    def __init__(self, role: str, attempts: Sequence[Mapping[str, Any]]) -> None:
        self.role = role
        self.attempts = [dict(item) for item in attempts]
        last = self.attempts[-1].get("error", "no routes configured") if self.attempts else None
        super().__init__(f"role {role!r} failed on all routes: {last or 'no routes configured'}")


def parse_route(route: str) -> tuple[str, str]:
    provider, _, model = str(route).partition("/")
    if not provider or not model:
        raise ValueError(f"bad route {route!r}, want provider/model")
    return provider, model


def estimate_cost_usd(
    provider: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    config: Config | None = None,
) -> float:
    """USD cost from per-1M pricing. Unknown models cost nothing."""
    cfg = config or load_config()
    entry = cfg.provider(provider)
    if entry is None:
        return 0.0
    price = entry.models.get(model) or entry.models.get("*")
    if not price:
        return 0.0
    cost = (as_int(prompt_tokens) / 1_000_000.0) * price[0]
    cost += (as_int(completion_tokens) / 1_000_000.0) * price[1]
    return round(cost, 8)


@dataclass(frozen=True)
class CallParams:
    """Call settings shared by every route in one chain."""

    json_mode: bool = False
    timeout: float = DEFAULT_TIMEOUT
    temperature: float = 0.2
    max_tokens: int = 1024
    reasoning_effort: str | None = None
    caller: str | None = None


def _extract_text(payload: Mapping[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        return ""
    message = (choices[0] or {}).get("message") or {}
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(
            str(piece.get("text") or "") if isinstance(piece, dict) else str(piece)
            for piece in content
        )
    return str(content or "")


def _error_text(status: int, payload: Mapping[str, Any]) -> str:
    if payload.get("_raw_error"):
        return f"HTTP {status}: {str(payload['_raw_error'])[:300]}"
    err = payload.get("error")
    if isinstance(err, dict):
        return f"HTTP {status}: {str(err.get('message') or err)[:300]}"
    if err:
        return f"HTTP {status}: {str(err)[:300]}"
    return f"HTTP {status}: no content"


def _attempt_base(provider: str, model: str, route: str, params: CallParams) -> dict[str, Any]:
    attempt: dict[str, Any] = {"provider": provider, "model": model, "route": route, "ok": False}
    if params.caller:
        attempt["caller"] = params.caller
    return attempt


def _request_headers(provider: Provider, key: str) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    headers.update(provider.headers)
    return headers


def _request_body(
    model: str, messages: Sequence[Mapping[str, Any]], params: CallParams
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [dict(message) for message in messages],
        "temperature": params.temperature,
        "max_tokens": params.max_tokens,
    }
    if params.json_mode:
        body["response_format"] = {"type": "json_object"}
    if params.reasoning_effort is not None:
        body["reasoning_effort"] = params.reasoning_effort
    return body


def _post_stripping_features(
    transport: Transport,
    url: str,
    body: dict[str, Any],
    headers: Mapping[str, str],
    timeout: float,
) -> tuple[int, dict[str, Any], set[str]]:
    """POST once, retrying a 400 after dropping unsupported optional features."""
    stripped: set[str] = set()
    retried = False
    while True:
        status, payload = transport.post_json(url, body, headers, timeout)
        if status != 400 or retried:
            return status, payload, stripped
        features = [name for name in _STRIPPABLE_FEATURES if name in body]
        if not features:
            return status, payload, stripped
        retried = True
        for name in features:
            body.pop(name, None)
            stripped.add(name)


def _elapsed_ms(started: float) -> int:
    return int((time.monotonic() - started) * 1000)


def _route_error(route: str, message: str) -> tuple[None, list[dict[str, Any]]]:
    return None, [{"route": route, "ok": False, "error": message}]


def _attempt_route(
    route: str,
    messages: Sequence[Mapping[str, Any]],
    params: CallParams,
    config: Config,
    transport: Transport,
) -> tuple[CallResult | None, list[dict[str, Any]]]:
    try:
        provider_name, model = parse_route(route)
    except ValueError as exc:
        return _route_error(route, str(exc))
    provider = config.provider(provider_name)
    if provider is None:
        return _route_error(route, f"unknown provider {provider_name!r}")

    key, _source = resolve_provider_key(provider, config)
    attempt = _attempt_base(provider_name, model, route, params)
    if provider.requires_key and not key:
        attempt.update({"skipped": "no_key", "error": "missing API key"})
        return None, [attempt]

    body = _request_body(model, messages, params)
    started = time.monotonic()
    try:
        status, payload, stripped = _post_stripping_features(
            transport,
            chat_completions_url(provider.base_url),
            body,
            _request_headers(provider, key),
            params.timeout,
        )
    except (http.client.HTTPException, OSError, ValueError) as exc:
        attempt["error"] = f"network: {type(exc).__name__}: {exc}"
        attempt["latency_ms"] = _elapsed_ms(started)
        return None, [attempt]

    if stripped:
        attempt["retried_without"] = sorted(stripped)
    if status >= 400:
        attempt.update(
            {
                "status": status,
                "error": _error_text(status, payload),
                "latency_ms": _elapsed_ms(started),
            }
        )
        return None, [attempt]

    return _success_result(provider_name, model, status, payload, attempt, started, config)


def _success_result(
    provider: str,
    model: str,
    status: int,
    payload: Mapping[str, Any],
    attempt: dict[str, Any],
    started: float,
    config: Config,
) -> tuple[CallResult | None, list[dict[str, Any]]]:
    text = _extract_text(payload).strip()
    usage = payload.get("usage") or {}
    prompt_tokens = as_int(usage.get("prompt_tokens"))
    completion_tokens = as_int(usage.get("completion_tokens"))
    latency = _elapsed_ms(started)
    if not text:
        attempt.update({"status": status, "error": "empty text", "latency_ms": latency})
        return None, [attempt]
    attempt.update(
        {
            "ok": True,
            "status": status,
            "latency_ms": latency,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }
    )
    result = CallResult(
        text=text,
        provider=provider,
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cost_usd=estimate_cost_usd(provider, model, prompt_tokens, completion_tokens, config),
        latency_ms=latency,
        attempts=(attempt,),
    )
    return result, [attempt]


def call_role(
    role: str,
    messages: Sequence[Mapping[str, Any]],
    *,
    json_mode: bool = False,
    timeout: float = DEFAULT_TIMEOUT,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    reasoning_effort: str | None = None,
    config: Config | None = None,
    caller: str | None = None,
    transport: Transport | None = None,
) -> CallResult:
    """Try each route in ``role``'s chain; raise RoleCallError when all fail."""
    cfg = config or load_config()
    chain = cfg.role(role)
    if not chain:
        raise RoleCallError(role, [{"error": f"unknown role {role!r}"}])
    params = CallParams(
        json_mode=json_mode,
        timeout=timeout,
        temperature=temperature,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        caller=caller,
    )
    client = transport or _DEFAULT_TRANSPORT
    attempts: list[dict[str, Any]] = []
    for route in chain:
        result, route_attempts = _attempt_route(route, messages, params, cfg, client)
        attempts.extend(route_attempts)
        if result is not None:
            return replace(result, attempts=tuple(attempts))
    raise RoleCallError(role, attempts)
