"""Shared file, JSONL, coercion, and checkpoint-writer helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm_router import checkpoint, fileio
from llm_router._coerce import as_float, as_int


def test_expand_path_handles_home_relative_and_absolute(tmp_path: Path) -> None:
    assert fileio.expand_path("~/x") == Path.home() / "x"
    assert fileio.expand_path("x", base=tmp_path) == tmp_path / "x"
    assert fileio.expand_path(tmp_path / "x", base=Path("/ignored")) == tmp_path / "x"


def test_read_helpers_tolerate_missing_and_malformed_files(tmp_path: Path) -> None:
    assert fileio.read_text(tmp_path / "missing") == ""
    assert fileio.read_json(tmp_path / "missing") is None
    bad = tmp_path / "bad.json"
    bad.write_text("{oops")
    assert fileio.read_json(bad) is None


def test_json_rows_skip_or_report_bad_lines(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text('{"a": 1}\n\n[2]\nnot json\n3\n')
    assert fileio.read_json_rows(path) == [{"a": 1}]
    assert fileio.read_json_rows(path, wrap_scalars=True) == [
        {"a": 1},
        {"value": [2]},
        {"value": 3},
    ]
    with pytest.raises(fileio.JsonlError, match="line 4"):
        fileio.read_json_rows(path, strict=True)


def test_append_jsonl_creates_parent_and_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "rows.jsonl"
    fileio.append_jsonl(path, {"id": "a", "text": "x"})
    assert json.loads(path.read_text()) == {"id": "a", "text": "x"}


def test_checkpoint_writer_appends_and_reopens_after_close(tmp_path: Path) -> None:
    path = tmp_path / "out.jsonl"
    writer = checkpoint.CheckpointWriter(path)
    writer.append({"id": "1", "status": "ok"})
    writer.close()
    writer.close()
    writer.append({"id": "2", "status": "failed"})
    writer.close()
    assert checkpoint.load_done_ids(path) == {"1"}
    assert [row["id"] for row in fileio.read_json_rows(path)] == ["1", "2"]


def test_append_row_writes_one_fsynced_line(tmp_path: Path) -> None:
    path = tmp_path / "out.jsonl"
    checkpoint.append_row(path, {"id": "a", "status": "ok"})
    assert fileio.read_json_rows(path) == [{"id": "a", "status": "ok"}]


def test_numeric_coercion_defaults_and_clamps() -> None:
    assert as_int("5") == 5
    assert as_int("bad") == 0
    assert as_int(-5) == 0
    assert as_int(-5, minimum=None) == -5
    assert as_float("1.5") == 1.5
    assert as_float("bad", 2.0) == 2.0
    assert as_float(-1.5, minimum=None) == -1.5
