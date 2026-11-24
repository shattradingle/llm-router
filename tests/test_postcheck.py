"""Repository post-check: touched files, lint, size caps, and the test gate."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.email=t@example.com",
            "-c",
            "user.name=t",
            *args,
        ],
        check=False,
        capture_output=True,
        text=True,
    )


def write_files(root: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def make_repo(tmp_path: Path, files: dict[str, str]) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    assert git(root, "init", "-q").returncode == 0
    write_files(root, files)
    assert git(root, "add", "-A").returncode == 0
    assert git(root, "commit", "-q", "-m", "init").returncode == 0
    return root


def tool(*args: str) -> subprocess.CompletedProcess[str]:
    env = {key: value for key, value in os.environ.items() if not key.startswith("POSTCHECK_")}
    env.pop("PYTEST_ADDOPTS", None)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    return subprocess.run(
        [sys.executable, "-m", "llm_router.postcheck", *args],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )


def snapshot(root: Path, out: Path) -> Path:
    result = tool("snapshot", "--cwd", str(root), "--out", str(out))
    assert result.returncode == 0, result.stderr
    return out


def test_non_git_dir_is_a_noop(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    result = tool("check", "--cwd", str(plain))
    assert result.returncode == 0
    assert result.stdout == ""


def test_snapshot_records_head(tmp_path: Path) -> None:
    root = make_repo(tmp_path, {"main.py": "x = 1\n"})
    out = snapshot(root, tmp_path / "before.json")
    text = out.read_text()
    assert '"is_git": true' in text
    assert '"head"' in text


def test_untouched_dirty_file_is_ignored(tmp_path: Path) -> None:
    root = make_repo(tmp_path, {"main.py": "x = 1\n"})
    (root / "main.py").write_text("x = 2\n")
    before = snapshot(root, tmp_path / "before.json")
    result = tool("check", "--cwd", str(root), "--before", str(before))
    assert result.returncode == 0
    assert result.stdout == ""


def test_clean_edit_passes_with_tests(tmp_path: Path) -> None:
    root = make_repo(
        tmp_path,
        {
            "main.py": "def add(a, b):\n    return a + b\n",
            "test_add.py": (
                "from main import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n"
            ),
        },
    )
    before = snapshot(root, tmp_path / "before.json")
    (root / "main.py").write_text("def add(a, b):\n    return a + b + 0\n")
    result = tool("check", "--cwd", str(root), "--before", str(before))
    assert result.returncode == 0, result.stdout
    assert "[postcheck] PASS" in result.stdout
    assert "diff:" in result.stdout
    assert "tests: PASS" in result.stdout


def test_unused_import_fails_lint(tmp_path: Path) -> None:
    if not shutil.which("ruff"):
        pytest.skip("ruff is not installed")
    root = make_repo(tmp_path, {"main.py": "x = 1\n"})
    before = snapshot(root, tmp_path / "before.json")
    (root / "main.py").write_text("import os\n\nx = 1\n")
    result = tool("check", "--cwd", str(root), "--before", str(before))
    assert result.returncode == 3, result.stdout
    assert "lint: FAIL" in result.stdout


def test_shellcheck_warning_fails_lint(tmp_path: Path) -> None:
    if not shutil.which("shellcheck"):
        pytest.skip("shellcheck is not installed")
    root = make_repo(tmp_path, {"main.py": "x = 1\n"})
    (root / "run.sh").write_text("#!/bin/sh\nUNUSED=1\necho hello\n")
    result = tool("check", "--cwd", str(root))
    assert result.returncode == 3, result.stdout
    assert "lint: FAIL" in result.stdout


def test_oversized_file_fails_size(tmp_path: Path) -> None:
    root = make_repo(tmp_path, {"main.py": "x = 1\n"})
    text = "\n".join(f"X_{index} = {index}" for index in range(400)) + "\n"
    (root / "long_mod.py").write_text(text)
    result = tool("check", "--cwd", str(root))
    assert result.returncode == 3, result.stdout
    assert "size: FAIL" in result.stdout
    assert "400 lines > 350" in result.stdout


def test_oversized_function_fails_size(tmp_path: Path) -> None:
    root = make_repo(tmp_path, {"main.py": "x = 1\n"})
    body = "\n".join("    value = value + 1" for _ in range(90))
    (root / "big_fn.py").write_text(f"def big(value):\n{body}\n    return value\n")
    result = tool("check", "--cwd", str(root))
    assert result.returncode == 3, result.stdout
    assert "size: FAIL" in result.stdout
    assert "big()" in result.stdout


def test_test_files_are_exempt_from_size(tmp_path: Path) -> None:
    root = make_repo(tmp_path, {"main.py": "x = 1\n"})
    filler = "\n".join(f"BIG_{index} = {index}" for index in range(360))
    text = f"{filler}\n\n\ndef test_ok():\n    assert BIG_0 == 0\n"
    write_files(root, {"tests/test_big.py": text})
    result = tool("check", "--cwd", str(root))
    assert result.returncode == 0, result.stdout
    assert "[postcheck] PASS" in result.stdout


def test_failing_pytest_fails_the_gate(tmp_path: Path) -> None:
    root = make_repo(
        tmp_path,
        {
            "main.py": "def f():\n    return 1\n",
            "test_bad.py": "def test_bad():\n    assert 1 == 2\n",
        },
    )
    before = snapshot(root, tmp_path / "before.json")
    (root / "main.py").write_text("def f():\n    return 2\n")
    result = tool("check", "--cwd", str(root), "--before", str(before))
    assert result.returncode == 3, result.stdout
    assert "tests: FAIL" in result.stdout


def test_non_strict_size_does_not_fail(tmp_path: Path) -> None:
    root = make_repo(tmp_path, {"main.py": "x = 1\n"})
    text = "\n".join(f"X_{index} = {index}" for index in range(400)) + "\n"
    (root / "long_mod.py").write_text(text)
    env = {key: value for key, value in os.environ.items() if not key.startswith("POSTCHECK_")}
    env["POSTCHECK_STRICT"] = "0"
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    result = subprocess.run(
        [sys.executable, "-m", "llm_router.postcheck", "check", "--cwd", str(root)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0, result.stdout
    assert "FAIL (non-strict)" in result.stdout
