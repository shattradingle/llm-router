"""Bulk pipeline: validation retries, pilot gate, spend cap, resume, checkpoints."""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from conftest import FakeTransport, call_result, chat_payload, config_with

from llm_router.bulk import run_bulk
from llm_router.roles import call_role

PROMPT = '{"n": {n}}'


def write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "input_path": tmp_path / "items.jsonl",
        "output_path": tmp_path / "out.jsonl",
        "prompt": PROMPT,
        "json_mode": True,
        "require_keys": ["ok"],
        "pilot": 1,
        "workers": 1,
        "usage_log": tmp_path / "usage.jsonl",
    }
    kwargs.update(overrides)
    return run_bulk(**kwargs)


def test_free_invalid_then_repair_then_fallback(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "items.jsonl", [{"id": "a1", "n": 1}])
    calls: list[tuple[str, list[dict[str, Any]]]] = []

    def call_fn(role: str, messages: list[dict[str, Any]], **kwargs: Any):
        calls.append((role, [dict(message) for message in messages]))
        if role == "bulk-free":
            return call_result("not json at all", provider="free", model="auto")
        return call_result('{"ok": true, "tags": ["a"]}', provider="fallback", model="m")

    summary = run_bulk(
        input_path=tmp_path / "items.jsonl",
        output_path=tmp_path / "out.jsonl",
        prompt="{item_json}",
        json_mode=True,
        require_keys=["ok"],
        pilot=1,
        workers=1,
        call_fn=call_fn,
        usage_log=tmp_path / "usage.jsonl",
    )

    assert summary["exit_code"] == 0
    assert summary["ok_fallback"] == 1
    assert [role for role, _ in calls] == ["bulk-free"] * 3 + ["bulk-fallback"]
    assert "failed validation" in calls[1][1][-1]["content"]
    assert "invalid JSON" in calls[1][1][-1]["content"]

    rows = read_jsonl(tmp_path / "out.jsonl")
    assert len(rows) == 1
    row = rows[0]
    assert row["id"] == "a1" and row["status"] == "ok" and row["tier"] == "fallback"
    assert row["output"] == {"ok": True, "tags": ["a"]}
    assert row["error"] is None
    assert len(row["attempts"]) == 4
    assert row["attempts"][0]["validation_error"].startswith("invalid JSON")

    telemetry = read_jsonl(tmp_path / "usage.jsonl")
    assert telemetry[-1]["event"] == "bulk_run"
    assert telemetry[-1]["ok_fallback"] == 1


def test_pilot_circuit_breaker_exits_3(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "items.jsonl", [{"id": index, "n": index} for index in range(6)])

    def call_fn(role: str, messages: list[dict[str, Any]], **kwargs: Any):
        raise RuntimeError("provider down")

    summary = run(tmp_path, pilot=4, pilot_max_fail=0.5, call_fn=call_fn)

    assert summary["exit_code"] == 3
    assert summary["aborted"] == "pilot"
    rows = read_jsonl(tmp_path / "out.jsonl")
    assert len(rows) == 4
    assert all(row["status"] == "failed" for row in rows)


def test_failed_primary_below_threshold_does_not_abort(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "items.jsonl", [{"id": index, "n": index} for index in range(6)])

    def call_fn(role: str, messages: list[dict[str, Any]], **kwargs: Any):
        number = json.loads(messages[-1]["content"])["n"]
        if role == "bulk-free" and number in (0, 1):
            return call_result("garbage")
        return call_result('{"ok": true}')

    summary = run(tmp_path, pilot=4, free_retries=0, call_fn=call_fn)

    assert summary["exit_code"] == 0
    assert summary["failed"] == 0
    assert summary["ok_free"] == 4
    assert summary["ok_fallback"] == 2
    assert len(read_jsonl(tmp_path / "out.jsonl")) == 6


def test_max_usd_cap_exits_4_and_keeps_earlier_rows(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "items.jsonl", [{"id": index, "n": index} for index in range(3)])

    def call_fn(role: str, messages: list[dict[str, Any]], **kwargs: Any):
        if role == "bulk-free":
            return call_result("still not json", provider="free", model="auto")
        return call_result('{"ok": true}', provider="paid", model="m", cost=0.60)

    summary = run(tmp_path, max_usd=0.50, call_fn=call_fn)

    assert summary["exit_code"] == 4
    assert summary["aborted"] == "max_usd"
    assert summary["cost_usd"] == pytest.approx(0.60)
    rows = read_jsonl(tmp_path / "out.jsonl")
    assert len(rows) == 1
    assert rows[0]["status"] == "ok" and rows[0]["id"] == "0"


def test_resume_skips_ids_already_ok(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "items.jsonl", [{"id": "1", "n": 1}, {"id": "2", "n": 2}])
    existing = {
        "id": "1",
        "status": "ok",
        "tier": "free",
        "provider": "x",
        "model": "y",
        "cost_usd": 0.0,
        "output": {"ok": True},
        "raw": "{}",
        "error": None,
        "attempts": [],
    }
    (tmp_path / "out.jsonl").write_text(json.dumps(existing) + "\n")
    calls: list[str] = []

    def call_fn(role: str, messages: list[dict[str, Any]], **kwargs: Any):
        calls.append(role)
        return call_result('{"ok": true}')

    summary = run(tmp_path, pilot=2, call_fn=call_fn)

    assert summary["total"] == 1
    assert calls == ["bulk-free"]
    assert [row["id"] for row in read_jsonl(tmp_path / "out.jsonl")] == ["1", "2"]


def test_batch_escalation_after_ten_primary_failures(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "items.jsonl", [{"id": index, "n": index} for index in range(15)])
    roles: list[str] = []

    def call_fn(role: str, messages: list[dict[str, Any]], **kwargs: Any):
        roles.append(role)
        if role == "bulk-free":
            return call_result("garbage", provider="free", model="auto")
        return call_result('{"ok": true}', provider="paid", model="m")

    summary = run(tmp_path, pilot=0, free_retries=0, escalate_rate=0.20, call_fn=call_fn)

    assert summary["exit_code"] == 0
    assert summary["batch_escalated"] is True
    assert roles.count("bulk-free") == 10
    assert roles.count("bulk-fallback") == 15
    rows = read_jsonl(tmp_path / "out.jsonl")
    assert len(rows) == 15
    assert rows[-1]["attempts"][0]["stage"] == "fallback"
    assert len(rows[-1]["attempts"]) == 1


def test_bad_primary_transport_falls_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_jsonl(tmp_path / "items.jsonl", [{"id": "s1", "n": 1}])
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    cfg = config_with(
        **{
            "bulk-free": ["ollama/qwen2.5:7b"],
            "bulk-fallback": ["deepseek/deepseek-chat"],
        }
    )

    def handler(url: str, payload: dict[str, Any], headers: dict[str, str]):
        if "11434" in url:
            return 200, chat_payload("not valid json")
        return 200, chat_payload('{"ok": true}')

    transport = FakeTransport(handler)
    summary = run(
        tmp_path,
        free_retries=1,
        call_fn=partial(call_role, config=cfg, transport=transport),
    )

    assert summary["exit_code"] == 0
    assert summary["ok_fallback"] == 1
    row = read_jsonl(tmp_path / "out.jsonl")[0]
    assert row["tier"] == "fallback"
    assert row["provider"] == "deepseek"
    assert [a["provider"] for a in row["attempts"]] == ["ollama", "ollama", "deepseek"]


def test_checkpoint_row_shape(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "items.jsonl", [{"id": "z", "n": 1}])

    def call_fn(role: str, messages: list[dict[str, Any]], **kwargs: Any):
        return call_result("plain answer", provider="free", model="auto")

    run(tmp_path, json_mode=False, require_keys=[], call_fn=call_fn)
    row = read_jsonl(tmp_path / "out.jsonl")[0]
    for key in (
        "id",
        "status",
        "tier",
        "provider",
        "model",
        "cost_usd",
        "output",
        "raw",
        "error",
        "attempts",
    ):
        assert key in row
    assert row["output"] == "plain answer"
    assert row["tier"] == "free"


def test_prompt_file_is_read_once(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "items.jsonl", [{"id": "p", "n": 7}])
    template = tmp_path / "prompt.txt"
    template.write_text("number {n}", encoding="utf-8")
    seen: list[str] = []

    def call_fn(role: str, messages: list[dict[str, Any]], **kwargs: Any):
        seen.append(messages[-1]["content"])
        return call_result("ok")

    run(
        tmp_path,
        prompt=None,
        prompt_file=template,
        json_mode=False,
        require_keys=[],
        call_fn=call_fn,
    )
    assert seen == ["number 7"]


def test_missing_prompt_is_a_value_error(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "items.jsonl", [{"id": 1}])
    with pytest.raises(ValueError, match="prompt or prompt_file"):
        run(tmp_path, prompt=None)


def test_negative_free_retries_is_rejected(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "items.jsonl", [{"id": 1}])
    with pytest.raises(ValueError, match="free_retries"):
        run(tmp_path, free_retries=-1)


def test_bad_input_jsonl_reports_the_line(tmp_path: Path) -> None:
    (tmp_path / "items.jsonl").write_text('{"id": 1}\n{oops\n')
    with pytest.raises(ValueError, match="line 2"):
        run(tmp_path)


def test_cost_of_failed_primary_attempt_is_charged(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "items.jsonl", [{"id": 1, "n": 1}])

    def call_fn(role: str, messages: list[dict[str, Any]], **kwargs: Any):
        if role == "bulk-free":
            return call_result("garbage", provider="free", cost=0.10)
        return call_result('{"ok": true}', provider="paid", cost=0.20)

    summary = run(tmp_path, free_retries=0, call_fn=call_fn)
    assert summary["cost_usd"] == pytest.approx(0.30)
    assert read_jsonl(tmp_path / "out.jsonl")[0]["cost_usd"] == pytest.approx(0.30)


def test_parallel_workers_write_complete_rows(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "items.jsonl", [{"id": index, "n": index} for index in range(25)])

    def call_fn(role: str, messages: list[dict[str, Any]], **kwargs: Any):
        return call_result('{"ok": true}')

    summary = run(tmp_path, pilot=0, workers=4, call_fn=call_fn)

    assert summary["processed"] == 25
    rows = read_jsonl(tmp_path / "out.jsonl")
    assert len(rows) == 25
    assert {row["id"] for row in rows} == {str(index) for index in range(25)}
    assert all(line for line in (tmp_path / "out.jsonl").read_text().splitlines())
