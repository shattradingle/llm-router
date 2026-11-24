"""JSONL item input, resume sets, checkpoint appends, and telemetry."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from threading import Lock
from typing import Any, TextIO

from .fileio import JsonlError, append_jsonl, encode_row, read_json_rows


class InputError(ValueError):
    """A malformed input file; the CLI turns this into exit code 2."""


def load_items(path: Path) -> list[dict[str, Any]]:
    """Read one JSON object per line; scalars are wrapped as ``{"value": ...}``."""
    try:
        return read_json_rows(path, strict=True, wrap_scalars=True)
    except JsonlError as exc:
        raise InputError(str(exc)) from exc
    except OSError as exc:
        raise InputError(f"cannot read input {path}: {exc}") from exc


def load_done_ids(path: Path) -> set[str]:
    """Ids already checkpointed with ``status == "ok"``."""
    return {str(row.get("id")) for row in read_json_rows(path) if row.get("status") == "ok"}


class CheckpointWriter:
    """Append-only JSONL sink that keeps one handle open for the whole run.

    Every append is flushed and fsynced under a lock, so a crash cannot leave a
    half-written row and concurrent workers cannot interleave lines.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = Lock()
        self._handle: TextIO | None = None

    def _open(self) -> TextIO:
        if self._handle is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = self.path.open("a", encoding="utf-8")
        return self._handle

    def append(self, row: Mapping[str, Any]) -> None:
        line = encode_row(row)
        with self._lock:
            handle = self._open()
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())

    def close(self) -> None:
        with self._lock:
            if self._handle is not None:
                self._handle.close()
                self._handle = None

    def __enter__(self) -> CheckpointWriter:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def append_row(path: Path, row: Mapping[str, Any]) -> None:
    """Append one compact JSON object and flush it to disk."""
    with CheckpointWriter(path) as writer:
        writer.append(row)


def write_telemetry(path: Path, event: Mapping[str, Any]) -> bool:
    """Best-effort one-line telemetry append; returns False on OS failure."""
    try:
        append_jsonl(path, event)
    except OSError:
        return False
    return True
