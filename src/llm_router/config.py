"""Configuration schema, XDG paths, and default role routing."""

from __future__ import annotations

import copy
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

APP_NAME = "llm-router"
CONFIG_ENV = "LLM_ROUTER_CONFIG"
USAGE_ENV = "LLM_ROUTER_USAGE_LOG"
KEYS_ENV = "LLM_ROUTER_KEYS_FILE"
FREELLM_URL_ENV = "FREELLM_BASE_URL"
DEFAULT_TIMEOUT = 45.0


def _xdg(env_name: str, fallback: str) -> Path:
    raw = (os.environ.get(env_name) or "").strip()
    return Path(raw).expanduser() if raw else Path.home() / fallback


def config_dir() -> Path:
    """Directory holding config.json and per-provider key files."""
    return _xdg("XDG_CONFIG_HOME", ".config") / APP_NAME


def data_dir() -> Path:
    """Directory holding the usage log."""
    return _xdg("XDG_DATA_HOME", ".local/share") / APP_NAME


def _env_path(env_name: str, default: Path) -> Path:
    raw = (os.environ.get(env_name) or "").strip()
    return Path(raw).expanduser() if raw else default


def config_path() -> Path:
    return _env_path(CONFIG_ENV, config_dir() / "config.json")


def usage_log_path() -> Path:
    return _env_path(USAGE_ENV, data_dir() / "usage.jsonl")


def keys_file_path() -> Path:
    return _env_path(KEYS_ENV, config_dir() / "keys.env")


def chat_completions_url(base_url: str) -> str:
    """Accept either an API root or a full chat-completions URL."""
    url = str(base_url or "").strip().rstrip("/")
    if not url:
        return ""
    return url if url.endswith("/chat/completions") else f"{url}/chat/completions"


DEFAULT_CONFIG: dict[str, Any] = {
    "providers": {
        "freellmapi": {
            "base_url": "http://127.0.0.1:3001/v1",
            "env_keys": ["FREELLM_API_KEY"],
            "key_files": [],
            "headers": {},
            "requires_key": False,
            "models": {
                "auto": [0.0, 0.0],
                "qwen3.8-flash": [0.0, 0.0],
                "deepseek-v4-flash": [0.0, 0.0],
                "glm-5.3-flash": [0.0, 0.0],
                "gemini-3.8-flash": [0.0, 0.0],
                "glm-5.3": [0.0, 0.0],
            },
        },
        "openrouter": {
            "base_url": "https://openrouter.ai/api/v1",
            "env_keys": ["OPENROUTER_API_KEY"],
            "key_files": ["keys/openrouter.key"],
            "headers": {"HTTP-Referer": "http://localhost", "X-Title": "llm-router"},
            "models": {
                "z-ai/glm-5.3-flash": [0.04, 0.08],
                "xiaomi/mimo-v2.6-flash": [0.14, 0.28],
                "qwen/qwen3.8-flash": [0.15, 0.47],
                "z-ai/glm-5.3": [0.07, 1.40],
                "deepseek/deepseek-v4.1-flash": [0.05, 0.20],
            },
        },
        "deepseek": {
            "base_url": "https://api.deepseek.com/v1",
            "env_keys": ["DEEPSEEK_API_KEY"],
            "key_files": ["keys/deepseek.key"],
            "headers": {},
            "models": {"deepseek-flash": [0.30, 1.20]},
        },
    },
    "roles": {
        "bulk-free": [
            "freellmapi/auto",
            "freellmapi/qwen3.8-flash",
            "freellmapi/deepseek-v4-flash",
        ],
        "bulk-fallback": [
            "openrouter/z-ai/glm-5.3-flash",
            "openrouter/xiaomi/mimo-v2.6-flash",
            "deepseek/deepseek-flash",
        ],
        "vision": [
            "freellmapi/glm-5.3-flash",
            "freellmapi/gemini-3.8-flash",
            "openrouter/z-ai/glm-5.3-flash",
        ],
        "fast": [
            "freellmapi/qwen3.8-flash",
            "freellmapi/gemini-3.8-flash",
            "openrouter/z-ai/glm-5.3-flash",
        ],
        "sec": [
            "freellmapi/glm-5.3",
            "openrouter/z-ai/glm-5.3",
            "deepseek/deepseek-flash",
        ],
    },
}


@dataclass(frozen=True)
class Provider:
    """One OpenAI-compatible endpoint plus its pricing table (USD per 1M tokens)."""

    name: str
    base_url: str
    env_keys: tuple[str, ...] = ()
    key_files: tuple[str, ...] = ()
    headers: Mapping[str, str] = field(default_factory=dict)
    models: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    requires_key: bool = True

    @classmethod
    def from_dict(cls, name: str, payload: Mapping[str, Any], base_dir: Path) -> Provider:
        models: dict[str, tuple[float, float]] = {}
        for model, price in (payload.get("models") or {}).items():
            values = list(price or [])
            if len(values) >= 2:
                models[str(model)] = (float(values[0]), float(values[1]))
        key_files = tuple(
            str(Path(item).expanduser() if str(item).startswith("~") else base_dir / item)
            for item in (payload.get("key_files") or [])
        )
        return cls(
            name=name,
            base_url=str(payload.get("base_url") or ""),
            env_keys=tuple(str(item) for item in (payload.get("env_keys") or [])),
            key_files=key_files,
            headers={str(k): str(v) for k, v in (payload.get("headers") or {}).items()},
            models=models,
            requires_key=bool(payload.get("requires_key", True)),
        )


@dataclass(frozen=True)
class Config:
    """Resolved router configuration."""

    providers: Mapping[str, Provider]
    roles: Mapping[str, tuple[str, ...]]
    path: Path

    def role(self, name: str) -> tuple[str, ...]:
        return tuple(self.roles.get(name, ()))

    def provider(self, name: str) -> Provider | None:
        return self.providers.get(name)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _build_config(raw: Mapping[str, Any], path: Path) -> Config:
    merged = copy.deepcopy(DEFAULT_CONFIG)
    overrides = raw.get("providers") or {}
    if isinstance(overrides, dict):
        for name, payload in overrides.items():
            if isinstance(payload, dict):
                merged["providers"].setdefault(name, {}).update(payload)
    roles = {name: list(chain) for name, chain in merged["roles"].items()}
    override_roles = raw.get("roles") or {}
    if isinstance(override_roles, dict):
        roles.update({str(k): [str(r) for r in v] for k, v in override_roles.items()})
    free_url = (os.environ.get(FREELLM_URL_ENV) or "").strip()
    if free_url and "freellmapi" in merged["providers"]:
        merged["providers"]["freellmapi"]["base_url"] = free_url
    base_dir = path.parent
    providers = {
        name: Provider.from_dict(name, payload, base_dir)
        for name, payload in merged["providers"].items()
        if isinstance(payload, dict)
    }
    return Config(
        providers=providers,
        roles={name: tuple(chain) for name, chain in roles.items()},
        path=path,
    )


def load_config(path: Path | None = None) -> Config:
    """Load config.json merged over built-in defaults. Missing file means defaults."""
    cfg_path = Path(path).expanduser() if path else config_path()
    return _build_config(_read_json(cfg_path), cfg_path)


def write_default_config(path: Path | None = None, *, overwrite: bool = False) -> bool:
    """Write the built-in defaults; return False when the file already exists."""
    cfg_path = Path(path).expanduser() if path else config_path()
    if cfg_path.exists() and not overwrite:
        return False
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "providers": DEFAULT_CONFIG["providers"],
        "roles": DEFAULT_CONFIG["roles"],
    }
    cfg_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    cfg_path.chmod(0o600)
    return True
