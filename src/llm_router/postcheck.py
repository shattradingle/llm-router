"""Repository post-check: touched files, lint, size caps, and the local test suite."""

from __future__ import annotations

import argparse
import ast
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

CODE_EXTS = {
    ".py", ".sh", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".c", ".cpp", ".kt", ".java"
}
EXEMPT_DIRS = {"tests", "test", "dist", "build", "node_modules"}
EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
MAX_FILE_ENV = "POSTCHECK_MAX_FILE_LINES"
MAX_FN_ENV = "POSTCHECK_MAX_FN_LINES"
STRICT_ENV = "POSTCHECK_STRICT"


def run_command(
    cmd: Sequence[str], cwd: Path, timeout: float | None = None
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            list(cmd),
            check=False,
            cwd=str(cwd),
            timeout=timeout,
            capture_output=True,
            text=True,
            errors="replace",
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return subprocess.CompletedProcess(list(cmd), 1, "", str(exc))


def git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return run_command(["git", "-C", str(root), *args], root)


def repo_root(cwd: Path) -> Path | None:
    result = git(cwd, "rev-parse", "--show-toplevel")
    if result.returncode != 0 or not result.stdout.strip():
        return None
    return Path(result.stdout.strip())


def status_paths(root: Path) -> list[str]:
    result = git(root, "status", "--porcelain", "-uall")
    if result.returncode != 0:
        return []
    paths: list[str] = []
    for line in result.stdout.splitlines():
        path = line[3:]
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        if len(path) >= 2 and path.startswith('"') and path.endswith('"'):
            path = path[1:-1]
        paths.append(path)
    return paths


def stat_of(root: Path, path: str) -> list[int] | None:
    try:
        info = (root / path).stat()
    except OSError:
        return None
    return [info.st_mtime_ns, info.st_size]


def touched_files(root: Path, before: dict[str, Any] | None) -> list[str]:
    dirty = status_paths(root)
    if before is None or not before.get("is_git"):
        return dirty
    old = before.get("files") or {}
    touched: set[str] = set()
    for path in set(dirty) | set(old):
        previous = old.get(path, "missing")
        if previous == "missing" or stat_of(root, path) != previous:
            touched.add(path)
    head = git(root, "rev-parse", "HEAD").stdout.strip()
    if head and head != before.get("head", ""):
        base = before.get("head") or EMPTY_TREE
        touched.update(git(root, "diff", "--name-only", f"{base}..{head}").stdout.splitlines())
    return sorted(touched)


def diff_lines(root: Path, paths: Sequence[str]) -> list[str]:
    tracked = {p for p in git(root, "ls-files", "-z", "--", *paths).stdout.split("\0") if p}
    lines: list[str] = []
    if tracked:
        result = git(root, "diff", "--stat", "--", *sorted(tracked))
        lines.extend(line for line in result.stdout.splitlines() if line.strip())
    for path in paths:
        full = root / path
        if path not in tracked and full.is_file():
            count = len(full.read_text(errors="replace").splitlines())
            lines.append(f" {path} (new, {count} lines)")
    return lines[:15]


def lint_touched(root: Path, paths: Sequence[str]) -> tuple[bool, str]:
    python_files = [path for path in paths if path.endswith(".py")]
    shell_files = [path for path in paths if path.endswith(".sh")]
    output: list[str] = []
    failed = False
    for path in python_files:
        try:
            ast.parse((root / path).read_text(errors="replace"))
        except SyntaxError as exc:
            failed = True
            output.append(f"{path}:{exc.lineno}: syntax error: {exc.msg}")
    checks = (
        (python_files, ["ruff", "check", "--no-fix"]),
        (shell_files, ["shellcheck", "-S", "warning"]),
    )
    for files, command in checks:
        if files and shutil.which(command[0]):
            result = run_command([*command, *files], root)
            if result.returncode != 0:
                failed = True
                output.append(result.stdout.strip() or result.stderr.strip())
    return failed, "\n".join(output)


def size_issues(root: Path, paths: Sequence[str]) -> list[str]:
    max_file = int(os.environ.get(MAX_FILE_ENV) or 350)
    max_fn = int(os.environ.get(MAX_FN_ENV) or 80)
    issues: list[str] = []
    for path in paths:
        full = root / path
        parts = Path(path).parts
        name = parts[-1]
        skip = any(part in EXEMPT_DIRS for part in parts[:-1])
        skip = skip or name.startswith("test_")
        skip = skip or name.endswith(("_test.py", ".min.js", ".min.css"))
        if full.suffix not in CODE_EXTS or skip or not full.is_file():
            continue
        text = full.read_text(errors="replace")
        count = len(text.splitlines())
        if count > max_file:
            issues.append(f"{path}: {count} lines > {max_file}")
        if full.suffix != ".py":
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                span = node.end_lineno - node.lineno + 1
                if span > max_fn:
                    issues.append(f"{path}: {node.name}() {span} lines > {max_fn}")
    return issues


def run_tests(root: Path) -> tuple[bool, str]:
    pyproject = root / "pyproject.toml"
    has_suite = (root / "tests").exists() or (root / "pytest.ini").exists()
    has_suite = has_suite or bool(list(root.glob("test_*.py")))
    if pyproject.is_file() and "pytest" in pyproject.read_text(errors="replace"):
        has_suite = True
    local = root / ".venv" / "bin" / "pytest"
    pytest_bin = str(local) if local.is_file() else shutil.which("pytest")
    if has_suite and pytest_bin:
        result = run_command([pytest_bin, "-q", "--tb=short"], root, timeout=120)
        if result.returncode == 0:
            return True, "PASS"
        return False, (result.stdout + result.stderr).strip()
    runner = root / "tests" / "run_tests.sh"
    if runner.is_file() and os.access(runner, os.X_OK):
        result = run_command([str(runner)], root, timeout=120)
        return result.returncode == 0, "PASS" if result.returncode == 0 else "FAIL"
    return True, "skipped (no suite)"


def cmd_snapshot(args: argparse.Namespace) -> int:
    root = repo_root(Path(args.cwd))
    data: dict[str, Any] = {"is_git": False}
    if root is not None:
        head = git(root, "rev-parse", "HEAD").stdout.strip()
        files = {path: stat_of(root, path) for path in status_paths(root)}
        data = {"is_git": True, "head": head, "files": files}
    Path(args.out).write_text(json.dumps(data))
    return 0


def _load_before(path: str | None) -> dict[str, Any] | None:
    if not path:
        return None
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def cmd_check(args: argparse.Namespace) -> int:
    root = repo_root(Path(args.cwd))
    if root is None:
        return 0
    touched = touched_files(root, _load_before(args.before))
    if not touched:
        return 0
    existing = [path for path in touched if (root / path).is_file()]
    bad_lint, lint_output = lint_touched(root, existing)
    issues = size_issues(root, existing)
    code_touched = any(Path(path).suffix in CODE_EXTS for path in touched)
    good_tests, test_output = run_tests(root) if code_touched else (True, "skipped (no suite)")
    issues_are_fatal = bool(issues) and os.environ.get(STRICT_ENV, "1") != "0"
    failed = bad_lint or not good_tests or issues_are_fatal
    diff = diff_lines(root, touched)
    if not failed:
        size_state = "OK" if not issues else "FAIL (non-strict)"
        print(
            f"[postcheck] PASS (touched: {len(touched)} files | lint: OK | size: {size_state}"
            f" | tests: {test_output})"
        )
        print("diff:")
        print("\n".join(diff))
        return 0
    print(f"[postcheck] FAIL (touched: {len(touched)} files)")
    print("diff:")
    print("\n".join(diff))
    if bad_lint:
        print("lint: FAIL")
        for line in lint_output.splitlines()[:12]:
            print(f"  {line}")
    else:
        print("lint: OK")
    if issues:
        print("size: FAIL")
        for line in issues:
            print(f"  {line}")
    else:
        print("size: OK")
    if good_tests:
        print(f"tests: {test_output}")
    else:
        print("tests: FAIL")
        for line in test_output.splitlines()[-15:]:
            print(f"  {line}")
    return 3


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="postcheck")
    sub = parser.add_subparsers(dest="command", required=True)
    snapshot = sub.add_parser("snapshot", help="record HEAD and dirty-file stats")
    snapshot.add_argument("--cwd", required=True)
    snapshot.add_argument("--out", required=True)
    snapshot.set_defaults(func=cmd_snapshot)
    check = sub.add_parser("check", help="check touched files")
    check.add_argument("--cwd", required=True)
    check.add_argument("--before", default=None)
    check.set_defaults(func=cmd_check)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
