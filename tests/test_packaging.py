"""Packaging metadata, public API, and console script smoke tests."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
import tomllib

import llm_router

ROOT = Path(__file__).resolve().parents[1]


def test_console_scripts_are_declared_and_resolvable() -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = data["project"]["scripts"]
    assert scripts == {
        "llm-bulk": "llm_router.cli:main_bulk",
        "llm-role": "llm_router.cli:main_role",
        "llm-quota": "llm_router.cli:main_quota",
    }
    assert data["project"]["name"] == "llm-router"
    assert data["tool"]["pytest"]["ini_options"]["pythonpath"] == ["src"]

    for target in scripts.values():
        module_name, attr_name = target.split(":", 1)
        module = importlib.import_module(module_name)
        assert callable(getattr(module, attr_name))


@pytest.mark.parametrize("entry_name", ["main_role", "main_bulk", "main_quota"])
def test_console_entrypoints_support_help(entry_name: str, capsys) -> None:
    cli_mod = importlib.import_module("llm_router.cli")
    entry = getattr(cli_mod, entry_name)
    with pytest.raises(SystemExit) as exc:
        entry(["--help"])
    assert exc.value.code == 0
    assert "usage:" in capsys.readouterr().out.lower()


def test_package_version_matches_the_metadata() -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert llm_router.__version__ == data["project"]["version"]


def test_public_api_names_resolve() -> None:
    for name in llm_router.__all__:
        assert getattr(llm_router, name) is not None
