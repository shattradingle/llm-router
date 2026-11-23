"""JSONL item input, resume sets, checkpoint appends, and telemetry."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any


class InputError(ValueError):
    """A malformed input file; the CLI turns this into exit code 2."""


def load_items(path: Path) -> list[dict[str, Any]]:
    """Read one JSON object per line; scalars are wrapped as ``{"value": ...}``."""
    items: list[dict[str, Any]] = []
    try:
        handle = path.open("r", encoding="utf-8")
    except OSError as exc:
        raise InputError(f"cannot read input {path}: {exc}") from exc
    with handle:
        for index, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except ValueError as exc:
                raise InputError(f"bad JSONL at line {index}: {exc}") from exc
            items.append(value if isinstance(value, dict) else {"value": value})
    return items


def load_done_ids(path: Path) -> set[str]:
    """Ids already checkpointed with ``status == "ok"``."""
    done: set[str] = set()
    if not path.exists():
        return done
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as handle:
            for raw in handle:
                line = raw.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict) and row.get("status") == "ok":
                    done.add(str(row.get("id")))
    except OSError:
        return set()
    return done


def append_row(path: Path, row: Mapping[str, Any]) -> None:
    """Append one compact JSON object and flush it to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(dict(row), ensure_ascii=False, separators=(",", ":")) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def write_telemetry(path: Path, event: Mapping[str, Any]) -> bool:
    """Best-effort one-line telemetry append; returns False on OS failure."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(event), separators=(",", ":")) + "\n")
    except OSError:
        return False
    return True
