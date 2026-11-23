"""Usage windows, spend totals, provider readiness, and the quota CLI."""

from __future__ import annotations

import json
from pathlib import Path

from llm_router import quota
from llm_router.config import usage_log_path

NOW = 1_700_000_000


def sample_rows() -> list[dict]:
    return [
        {
            "ts": NOW - 100,
            "event": "bulk_run",
            "ok_free": 3,
            "ok_fallback": 1,
            "failed": 2,
            "cost_usd": 0.5,
            "model": "auto",
        },
        {
            "ts": NOW - 6 * 3600,
            "event": "call",
            "cost_usd": 0.25,
            "model": "deepseek-flash",
        },
        {"ts": NOW - 2 * 86400, "event": "bulk_run", "failed": 1, "cost_usd": 1.0},
        {"ts": NOW - 8 * 86400, "event": "call", "cost_usd": 9.0},
    ]


def test_load_usage_skips_malformed_lines(tmp_path: Path) -> None:
    path = tmp_path / "usage.jsonl"
    path.write_text('{"a": 1}\n\nnot json\n[1,2]\n{"b": 2}\n')
    assert quota.load_usage(path) == [{"a": 1}, {"b": 2}]
    assert quota.load_usage(tmp_path / "absent.jsonl") == []


def test_windows_filter_and_aggregate() -> None:
    report = quota.summarize(sample_rows(), now=NOW, path=Path("/tmp/usage.jsonl"))
    windows = {window.label: window for window in report.windows}

    assert report.rows == 4
    assert windows["5h"].events == 1
    assert windows["5h"].ok_free == 3
    assert windows["5h"].ok_fallback == 1
    assert windows["5h"].failed == 2
    assert windows["5h"].cost_usd == 0.5
    assert windows["5h"].models == (("auto", 1),)

    assert windows["24h"].events == 2
    assert windows["24h"].calls == 1
    assert windows["24h"].cost_usd == 0.75

    assert windows["7d"].events == 3
    assert windows["7d"].cost_usd == 1.75


def test_summary_reports_provider_readiness() -> None:
    report = quota.summarize([], now=NOW, path=Path("/tmp/x"))
    providers = {item.name: item for item in report.providers}
    assert providers["freellmapi"].ready is True
    assert providers["openrouter"].ready is False


def test_format_report_has_one_line_per_window() -> None:
    text = quota.format_report(quota.summarize(sample_rows(), now=NOW, path=Path("/tmp/x")))
    lines = text.splitlines()
    assert lines[0].startswith("usage: /tmp/x (4 rows)")
    assert any(line.startswith("5h") for line in lines)
    assert any(line.startswith("24h") for line in lines)
    assert any(line.startswith("7d") for line in lines)
    assert lines[-1].startswith("roles:")


def test_cli_emits_json(tmp_path: Path, capsys) -> None:
    path = tmp_path / "usage.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in sample_rows()) + "\n")
    code = quota.main(
        ["--usage-log", str(path), "--now", str(NOW), "--json"]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["rows"] == 4
    assert {window["label"] for window in payload["windows"]} == {"5h", "24h", "7d"}


def test_cli_uses_the_xdg_data_path_by_default(capsys) -> None:
    path = usage_log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"ts": NOW, "event": "call", "cost_usd": 0.1}) + "\n")
    assert quota.main(["--now", str(NOW)]) == 0
    output = capsys.readouterr().out
    assert str(path) in output
    assert "calls=1" in output


def test_missing_timestamps_are_ignored_in_windows() -> None:
    rows = [{"event": "call", "cost_usd": 1.0}, {"ts": "bad", "event": "call"}]
    report = quota.summarize(rows, now=NOW, path=Path("/tmp/x"))
    assert all(window.events == 0 for window in report.windows)
