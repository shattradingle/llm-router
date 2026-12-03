"""Key resolution, provider readiness, routing fallbacks, and cost estimation."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import FakeTransport, chat_payload, config_with, write_config

from llm_router.config import load_config
from llm_router.keys import provider_status
from llm_router.roles import (
    RoleCallError,
    call_role,
    estimate_cost_usd,
    parse_route,
)
from llm_router.transport import PooledTransport

MESSAGES = [{"role": "user", "content": "hi"}]


def test_parse_route_splits_once() -> None:
    assert parse_route("openrouter/z-ai/glm-5.3-flash") == (
        "openrouter",
        "z-ai/glm-5.3-flash",
    )
    with pytest.raises(ValueError):
        parse_route("bare-model")
    with pytest.raises(ValueError):
        parse_route("/model")


def test_estimate_cost_from_pricing_table() -> None:
    cfg = load_config()
    assert estimate_cost_usd("ollama", "qwen2.5:7b", 10**6, 10**6, cfg) == 0.0
    assert estimate_cost_usd("openrouter", "z-ai/glm-5.3-flash", 10**6, 10**6, cfg) == (
        pytest.approx(0.12)
    )
    assert estimate_cost_usd("openrouter", "z-ai/glm-5.3", 500_000, 500_000, cfg) == (
        pytest.approx(0.735)
    )
    assert estimate_cost_usd("deepseek", "deepseek-chat", 10**6, 10**6, cfg) == (
        pytest.approx(1.37)
    )
    assert estimate_cost_usd("openrouter", "not/a-model", 10**6, 10**6, cfg) == 0.0
    assert estimate_cost_usd("ghost", "whatever", 10**6, 10**6, cfg) == 0.0


def test_negative_token_counts_are_clamped() -> None:
    cfg = load_config()
    assert estimate_cost_usd("deepseek", "deepseek-chat", -10, -10, cfg) == 0.0


def test_skips_unready_provider_and_uses_next_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-deepseek")
    cfg = config_with(t=["openrouter/z-ai/glm-5.3-flash", "deepseek/deepseek-chat"])
    transport = FakeTransport(lambda url, payload, headers: (200, chat_payload("from deepseek")))

    result = call_role("t", MESSAGES, config=cfg, transport=transport)

    assert result.provider == "deepseek"
    assert result.text == "from deepseek"
    assert result.attempts[0]["skipped"] == "no_key"
    assert result.attempts[0]["provider"] == "openrouter"
    assert transport.requests[0]["url"] == "https://api.deepseek.com/v1/chat/completions"
    assert transport.requests[0]["headers"]["Authorization"] == "Bearer sk-test-deepseek"


def test_openrouter_headers_and_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    cfg = config_with(t=["openrouter/z-ai/glm-5.3-flash"])
    transport = FakeTransport(lambda url, payload, headers: (200, chat_payload("via openrouter")))

    result = call_role("t", MESSAGES, config=cfg, transport=transport)

    request = transport.requests[0]
    assert request["headers"]["HTTP-Referer"] == "http://localhost"
    assert request["headers"]["X-Title"] == "llm-router"
    assert request["headers"]["Authorization"] == "Bearer sk-or-test"
    assert result.cost_usd == pytest.approx((11 * 0.04 + 7 * 0.08) / 10**6)
    assert result.prompt_tokens == 11 and result.completion_tokens == 7


def test_http_400_strips_json_mode_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_ROUTER_LOCAL_API_KEY", "sk-local")
    cfg = config_with(t=["ollama/qwen2.5:7b"])
    calls: list[dict] = []

    def handler(url, payload, headers):
        calls.append(dict(payload))
        if "response_format" in payload:
            return 400, {"error": {"message": "response_format unsupported"}}
        return 200, chat_payload('{"ok": true}')

    result = call_role("t", MESSAGES, json_mode=True, config=cfg, transport=FakeTransport(handler))

    assert len(calls) == 2
    assert "response_format" in calls[0]
    assert "response_format" not in calls[1]
    assert result.attempts[-1]["retried_without"] == ["response_format"]


def test_reasoning_effort_is_sent_and_stripped_on_400(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_ROUTER_LOCAL_API_KEY", "sk-local")
    cfg = config_with(t=["ollama/qwen2.5:7b"])

    def handler(url, payload, headers):
        if "reasoning_effort" in payload:
            return 400, {"error": "unsupported reasoning_effort"}
        return 200, chat_payload("fine")

    result = call_role(
        "t", MESSAGES, reasoning_effort="high", config=cfg, transport=FakeTransport(handler)
    )

    assert result.text == "fine"
    assert result.attempts[-1]["retried_without"] == ["reasoning_effort"]


def test_all_routes_fail_raises_with_every_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    cfg = config_with(t=["ollama/qwen2.5:7b", "deepseek/deepseek-chat"])
    transport = FakeTransport(lambda url, payload, headers: ConnectionResetError("refused"))

    with pytest.raises(RoleCallError) as error:
        call_role("t", MESSAGES, config=cfg, transport=transport)

    assert len(error.value.attempts) == 2
    assert error.value.attempts[0]["error"].startswith("network: ConnectionResetError")
    assert "role 't'" in str(error.value)


def test_missing_key_is_skipped_without_a_request(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    cfg = config_with(t=["deepseek/deepseek-chat"])
    transport = FakeTransport()

    with pytest.raises(RoleCallError) as error:
        call_role("t", MESSAGES, config=cfg, transport=transport)

    assert error.value.attempts[0]["skipped"] == "no_key"
    assert transport.requests == []


def test_unknown_role_and_provider_are_reported() -> None:
    cfg = config_with(t=["nope/model"])
    with pytest.raises(RoleCallError) as error:
        call_role("t", MESSAGES, config=cfg, transport=FakeTransport())
    assert "unknown provider" in error.value.attempts[0]["error"]

    with pytest.raises(RoleCallError) as missing:
        call_role("absent", MESSAGES, config=cfg, transport=FakeTransport())
    assert "unknown role" in missing.value.attempts[0]["error"]


def test_list_content_is_flattened() -> None:
    payload = {
        "choices": [{"message": {"content": [{"text": "a"}, {"text": "b"}, "c"]}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 2},
    }
    cfg = config_with(t=["ollama/qwen2.5:7b"])
    transport = FakeTransport(lambda *_: (200, payload))
    result = call_role("t", MESSAGES, config=cfg, transport=transport)
    assert result.text == "abc"


def test_empty_text_is_an_error() -> None:
    cfg = config_with(t=["ollama/qwen2.5:7b"])
    transport = FakeTransport(lambda *_: (200, {"choices": []}))
    with pytest.raises(RoleCallError) as error:
        call_role("t", MESSAGES, config=cfg, transport=transport)
    assert error.value.attempts[0]["error"] == "empty text"


def test_key_file_is_found_and_never_returned(tmp_path: Path) -> None:
    config_file = write_config(
        {"providers": {"openrouter": {"key_files": ["keys/openrouter.key"]}}}
    )
    key_path = config_file.parent / "keys" / "openrouter.key"
    key_path.parent.mkdir()
    key_path.write_text("sk-file-sentinel\n")
    cfg = load_config()

    status = provider_status(cfg)["openrouter"]
    assert status.ready is True
    assert status.key_source == str(key_path)
    assert "sentinel" not in json.dumps(status.__dict__)


def test_keys_env_file_is_the_last_fallback() -> None:
    write_config({"providers": {"deepseek": {"key_files": []}}})
    cfg = load_config()
    (cfg.path.parent / "keys.env").write_text('export DEEPSEEK_API_KEY="sk-from-env-file"\n')
    status = provider_status(cfg)["deepseek"]
    assert status.ready is True
    assert status.key_source.endswith("keys.env:DEEPSEEK_API_KEY")


def test_local_provider_not_ready_reason_mentions_file() -> None:
    write_config({"providers": {"openrouter": {"key_files": ["keys/missing.key"]}}})
    status = provider_status(load_config())["openrouter"]
    assert status.ready is False
    assert status.reason.endswith("keys/missing.key")


def test_transport_error_on_bad_url() -> None:
    cfg = config_with(t=["ollama/qwen2.5:7b"])
    provider = replace(cfg.providers["ollama"], base_url="ftp://bad")
    cfg = replace(cfg, providers={**cfg.providers, "ollama": provider})
    transport = PooledTransport()
    with pytest.raises(RoleCallError) as error:
        call_role("t", MESSAGES, config=cfg, transport=transport)
    assert "unsupported URL" in error.value.attempts[0]["error"]


def test_usage_values_coerce_from_strings(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {
        "choices": [{"message": {"content": "ok"}}],
        "usage": {"prompt_tokens": "5", "completion_tokens": "bad"},
    }
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    cfg = config_with(t=["deepseek/deepseek-chat"])
    transport = FakeTransport(lambda *_: (200, payload))
    result = call_role("t", MESSAGES, config=cfg, transport=transport)
    assert (result.prompt_tokens, result.completion_tokens) == (5, 0)
