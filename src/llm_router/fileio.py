"""Filesystem and JSON helpers shared across the package."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any


class JsonlError(ValueError):
    """Malformed JSONL input, with the source line number."""

    def __init__(self, line: int, message: str) -> None:
        self.line = line
        super().__init__(f"bad JSONL at line {line}: {message}")


def expand_path(value: str | Path, *, base: Path | None = None) -> Path:
    """Expand ``~`` and resolve a relative path against ``base`` when given."""
    path = Path(value).expanduser()
    if base is not None and not path.is_absolute():
        path = base / path
    return path


def read_text(path: str | Path, *, errors: str = "strict") -> str:
    """Read UTF-8 text; a missing or unreadable file yields an empty string."""
    try:
        return Path(path).read_text(encoding="utf-8", errors=errors)
    except OSError:
        return ""


def read_json(path: str | Path) -> Any | None:
    """Parse one JSON file; unreadable or malformed content yields ``None``."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _parse_jsonl_line(
    raw: str, number: int, *, strict: bool, wrap_scalars: bool
) -> dict[str, Any] | None:
    """Parse one stripped JSONL line into a dict, or None if skipped."""
    line = raw.strip()
    if not line:
        return None
    try:
        value = json.loads(line)
    except ValueError as exc:
        if strict:
            raise JsonlError(number, str(exc)) from exc
        return None
    if isinstance(value, dict):
        return value
    return {"value": value} if wrap_scalars else None


def _yield_parsed_lines(
    handle: Iterator[str], *, strict: bool, wrap_scalars: bool
) -> Iterator[dict[str, Any]]:
    for number, raw in enumerate(handle, start=1):
        parsed = _parse_jsonl_line(raw, number, strict=strict, wrap_scalars=wrap_scalars)
        if parsed is not None:
            yield parsed


def iter_json_rows(
    path: str | Path, *, strict: bool = False, wrap_scalars: bool = False
) -> Iterator[dict[str, Any]]:
    """Yield one JSON object per line, skipping blank lines.

    ``strict`` raises :class:`JsonlError` with the line number; otherwise malformed
    lines are skipped. Non-object values become ``{"value": ...}`` when
    ``wrap_scalars`` is set, and are skipped otherwise.
    """
    try:
        with Path(path).open("r", encoding="utf-8", errors="ignore") as handle:
            yield from _yield_parsed_lines(handle, strict=strict, wrap_scalars=wrap_scalars)
    except OSError:
        if strict:
            raise


def read_json_rows(
    path: str | Path, *, strict: bool = False, wrap_scalars: bool = False
) -> list[dict[str, Any]]:
    """Eager form of :func:`iter_json_rows`."""
    return list(iter_json_rows(path, strict=strict, wrap_scalars=wrap_scalars))


def encode_row(row: Mapping[str, Any]) -> str:
    """One compact, newline-terminated JSONL row."""
    return json.dumps(dict(row), ensure_ascii=False, separators=(",", ":")) + "\n"


def append_jsonl(path: str | Path, row: Mapping[str, Any], *, fsync: bool = False) -> None:
    """Append one compact row, creating the parent directory as needed."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(encode_row(row))
        if fsync:
            handle.flush()
            os.fsync(handle.fileno())
