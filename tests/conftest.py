"""Shared fixtures: isolated XDG directories and a scripted HTTP transport."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from llm_router.config import load_config
from llm_router.roles import CallResult

CLEARED_ENV = (
    "OPENROUTER_API_KEY",
    "DEEPSEEK_API_KEY",
    "LLM_ROUTER_LOCAL_API_KEY",
    "LLM_ROUTER_LOCAL_URL",
    "LLM_ROUTER_CONFIG",
    "LLM_ROUTER_USAGE_LOG",
    "LLM_ROUTER_KEYS_FILE",
)


@pytest.fixture(autouse=True)
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Every test gets its own HOME and XDG roots, with no real credentials."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(home / ".local/share"))
    for name in CLEARED_ENV:
        monkeypatch.delenv(name, raising=False)
    return home


def chat_payload(text: str, prompt_tokens: int = 11, completion_tokens: int = 7) -> dict[str, Any]:
    return {
        "choices": [{"message": {"content": text}}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
    }


def call_result(
    text: str, *, provider: str = "fake", model: str = "m", cost: float = 0.0
) -> CallResult:
    return CallResult(
        text=text,
        provider=provider,
        model=model,
        prompt_tokens=3,
        completion_tokens=2,
        cost_usd=cost,
        latency_ms=1,
    )


class FakeTransport:
    """Records requests and answers through a handler ``(url, payload, headers)``."""

    def __init__(self, handler: Callable[..., Any] | None = None):
        self.handler = handler or (lambda url, payload, headers: (200, chat_payload("ok")))
        self.requests: list[dict[str, Any]] = []

    def post_json(
        self, url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float
    ) -> tuple[int, dict[str, Any]]:
        self.requests.append(
            {
                "url": url,
                "payload": json.loads(json.dumps(payload)),
                "headers": dict(headers),
                "timeout": timeout,
            }
        )
        outcome = self.handler(url, payload, headers)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def write_config(payload: dict[str, Any]) -> Path:
    """Write a config at the XDG path and return it."""
    path = Path(os.environ["XDG_CONFIG_HOME"]) / "llm-router" / "config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def config_with(**roles: list[str]):
    """Default config with extra role chains and no on-disk overrides."""
    cfg = load_config()
    merged = dict(cfg.roles)
    merged.update(roles)
    return replace(cfg, roles=merged)
