"""Packaging metadata, public API, and the repository size budget."""

from __future__ import annotations

import ast
from pathlib import Path

import tomllib

import llm_router

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "llm_router"


def test_console_scripts_are_declared() -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    scripts = data["project"]["scripts"]
    assert scripts == {
        "llm-bulk": "llm_router.cli:main_bulk",
        "llm-role": "llm_router.cli:main_role",
        "llm-quota": "llm_router.cli:main_quota",
    }
    assert data["project"]["name"] == "llm-router"
    assert data["tool"]["pytest"]["ini_options"]["pythonpath"] == ["src"]


def test_package_version_matches_the_metadata() -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert llm_router.__version__ == data["project"]["version"]


def test_public_api_names_resolve() -> None:
    for name in llm_router.__all__:
        assert getattr(llm_router, name) is not None


def test_every_source_file_is_under_350_lines() -> None:
    offenders = {
        path.name: len(path.read_text().splitlines())
        for path in SRC.glob("*.py")
        if len(path.read_text().splitlines()) > 350
    }
    assert offenders == {}


def test_every_function_is_under_80_lines() -> None:
    offenders: list[str] = []
    for path in SRC.glob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                span = node.end_lineno - node.lineno + 1
                if span > 80:
                    offenders.append(f"{path.name}:{node.name} ({span})")
    assert offenders == []


def test_readme_documents_the_contract() -> None:
    text = (ROOT / "README.md").read_text()
    for heading in (
        "## Architecture",
        "## Pilot gate",
        "## Validation",
        "## Checkpointing",
        "## Configuration",
        "## CLI",
    ):
        assert heading in text
    assert "LLM_ROUTER_CONFIG" in text
    assert "OPENROUTER_API_KEY" in text
    assert "FREELLM_BASE_URL" in text
