"""API-key discovery and provider readiness, without ever exposing key values."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .config import Config, Provider, keys_file_path, load_config


@dataclass(frozen=True)
class ProviderStatus:
    """Readiness view that never contains key material."""

    name: str
    ready: bool
    base_url: str
    key_source: str = ""
    models: tuple[str, ...] = ()
    reason: str = ""


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse KEY=VALUE lines; values are returned but never logged."""
    values: dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return values
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        name, _, value = line.partition("=")
        if name.strip():
            values[name.strip()] = value.strip().strip("'").strip('"')
    return values


def read_key_file(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return ""


def resolve_provider_key(provider: Provider, config: Config | None = None) -> tuple[str, str]:
    """Return ``(key, source_label)``; an empty key means no credential was found."""
    env_keys = provider.env_keys
    for env_name in env_keys:
        value = (os.environ.get(env_name) or "").strip()
        if value:
            return value, f"env:{env_name}"
    for path in provider.key_files:
        value = read_key_file(path)
        if value:
            return value, str(path)
    env_path = config.path.parent / "keys.env" if config else keys_file_path()
    env_values = parse_env_file(env_path)
    for env_name in env_keys:
        value = (env_values.get(env_name) or "").strip()
        if value:
            return value, f"{env_path}:{env_name}"
    return "", ""


def provider_status(config: Config | None = None) -> dict[str, ProviderStatus]:
    """Readiness for every configured provider."""
    cfg = config or load_config()
    result: dict[str, ProviderStatus] = {}
    for name, provider in cfg.providers.items():
        key, source = resolve_provider_key(provider, cfg)
        ready = bool(key) or not provider.requires_key
        reason = ""
        if not ready:
            if provider.key_files:
                reason = f"missing -> {provider.key_files[0]}"
            else:
                reason = f"missing -> ${(provider.env_keys or ('key',))[0]}"
        result[name] = ProviderStatus(
            name=name,
            ready=ready,
            base_url=provider.base_url,
            key_source=source,
            models=tuple(provider.models),
            reason=reason,
        )
    return result
