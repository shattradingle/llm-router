"""Config defaults, XDG paths, merge rules, and env overrides."""

from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest

from llm_router.config import (
    Config,
    chat_completions_url,
    config_path,
    data_dir,
    load_config,
    usage_log_path,
    write_default_config,
)
from llm_router.keys import provider_status


def test_defaults_without_a_file() -> None:
    cfg = load_config()
    assert isinstance(cfg, Config)
    assert {"freellmapi", "openrouter", "deepseek"} <= set(cfg.providers)
    assert cfg.role("bulk-free")[0] == "freellmapi/auto"
    assert cfg.role("missing") == ()
    assert cfg.providers["freellmapi"].requires_key is False
    assert cfg.providers["openrouter"].requires_key is True


def test_xdg_paths_follow_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_home = tmp_path / "cfg"
    data_home = tmp_path / "data"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config_home))
    monkeypatch.setenv("XDG_DATA_HOME", str(data_home))
    assert config_path() == config_home / "llm-router" / "config.json"
    assert usage_log_path() == data_home / "llm-router" / "usage.jsonl"
    assert data_dir() == data_home / "llm-router"


def test_explicit_environment_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom = tmp_path / "custom.json"
    log = tmp_path / "usage.jsonl"
    monkeypatch.setenv("LLM_ROUTER_CONFIG", str(custom))
    monkeypatch.setenv("LLM_ROUTER_USAGE_LOG", str(log))
    assert config_path() == custom
    assert usage_log_path() == log


def test_user_file_merges_over_defaults(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "providers": {"openrouter": {"base_url": "https://proxy.invalid/v1"}},
                "roles": {"custom": ["openrouter/z-ai/glm-5.3-flash"]},
            }
        )
    )
    cfg = load_config(path)
    assert cfg.providers["openrouter"].base_url == "https://proxy.invalid/v1"
    # Unspecified provider fields survive the merge.
    assert cfg.providers["openrouter"].env_keys == ("OPENROUTER_API_KEY",)
    assert cfg.role("custom") == ("openrouter/z-ai/glm-5.3-flash",)
    assert "bulk-free" in cfg.roles


def test_relative_key_files_resolve_against_config_dir(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"providers": {"openrouter": {"key_files": ["keys/or.key"]}}}))
    provider = load_config(path).providers["openrouter"]
    assert provider.key_files == (str(tmp_path / "keys" / "or.key"),)


def test_malformed_file_falls_back_to_defaults(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text("{not json")
    assert load_config(path).role("bulk-free")[0] == "freellmapi/auto"
    path.write_text(json.dumps(["not", "an", "object"]))
    assert load_config(path).role("fast")


def test_free_router_url_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FREELLM_BASE_URL", "http://127.0.0.1:9999/v1")
    assert load_config().providers["freellmapi"].base_url == "http://127.0.0.1:9999/v1"


def test_chat_completions_url_accepts_root_or_full_path() -> None:
    assert chat_completions_url("http://x/v1") == "http://x/v1/chat/completions"
    full = "http://x/v1/chat/completions"
    assert chat_completions_url(full) == full
    assert chat_completions_url("") == ""


def test_write_default_config_is_owner_only_and_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "config.json"
    assert write_default_config(path) is True
    assert write_default_config(path) is False
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    payload = json.loads(path.read_text())
    assert payload["roles"]["bulk-free"][0] == "freellmapi/auto"
    payload["roles"]["custom"] = ["freellmapi/auto"]
    path.write_text(json.dumps(payload))
    assert write_default_config(path, overwrite=True) is True
    assert "custom" not in json.loads(path.read_text())["roles"]


def test_provider_status_never_needs_a_key_for_local_pool() -> None:
    statuses = provider_status(load_config())
    assert statuses["freellmapi"].ready is True
    assert statuses["openrouter"].ready is False
    assert "missing ->" in statuses["openrouter"].reason
    assert statuses["openrouter"].reason.endswith("openrouter.key")


@pytest.mark.parametrize("bad", ["", "   "])
def test_empty_override_values_are_ignored(
    bad: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_ROUTER_CONFIG", bad)
    assert config_path().name == "config.json"
