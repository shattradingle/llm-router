"""Console entrypoints: init, status, role calls, bulk exit codes, quota passthrough."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm_router import cli
from llm_router.config import config_path, load_config
from llm_router.roles import CallResult, RoleCallError


def test_init_writes_then_refuses_to_overwrite(capsys) -> None:
    assert cli.main_role(["init"]) == 0
    assert config_path().is_file()
    assert "wrote" in capsys.readouterr().out

    assert cli.main_role(["init"]) == 0
    assert "exists" in capsys.readouterr().out

    assert cli.main_role(["init", "--force"]) == 0
    assert "wrote" in capsys.readouterr().out


def test_status_shows_readiness_without_leaking_keys(capsys) -> None:
    cfg = load_config()
    key_file = Path(cfg.providers["openrouter"].key_files[0])
    key_file.parent.mkdir(parents=True, exist_ok=True)
    key_file.write_text("sk-OR-SENTINEL-abc\n")
    (cfg.path.parent / "keys.env").write_text("DEEPSEEK_API_KEY=sk-DS-SENTINEL-123\n")

    assert cli.main_role(["status"]) == 0
    captured = capsys.readouterr()
    combined = captured.out + captured.err
    assert "openrouter" in captured.out and "READY" in captured.out
    assert "bulk-free" in captured.out
    for sentinel in ("OR-SENTINEL", "DS-SENTINEL"):
        assert sentinel not in combined


def test_role_call_prints_text_and_metadata(capsys, monkeypatch: pytest.MonkeyPatch) -> None:
    result = CallResult(
        text="hello",
        provider="openrouter",
        model="z-ai/glm-5.3-flash",
        prompt_tokens=4,
        completion_tokens=2,
        cost_usd=0.000001,
        latency_ms=12,
    )
    calls: list[dict] = []

    def fake_call(role, messages, **kwargs):
        calls.append({"role": role, "messages": messages, "kwargs": kwargs})
        return result

    monkeypatch.setattr(cli, "call_role", fake_call)
    code = cli.main_role(["call", "--role", "fast", "--prompt", "hi", "--json"])

    assert code == 0
    out, err = capsys.readouterr()
    assert out.strip() == "hello"
    assert "openrouter/z-ai/glm-5.3-flash" in err
    assert calls[0]["role"] == "fast"
    assert calls[0]["kwargs"]["json_mode"] is True


def test_role_call_failure_lists_attempts(capsys, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_call(role, messages, **kwargs):
        raise RoleCallError(role, [{"provider": "x", "error": "boom"}])

    monkeypatch.setattr(cli, "call_role", fake_call)
    assert cli.main_role(["call", "--role", "fast", "--prompt", "hi"]) == 1
    assert "boom" in capsys.readouterr().err


def test_missing_image_is_a_clean_error(capsys) -> None:
    code = cli.main_role(
        ["call", "--role", "vision", "--prompt", "describe", "--image", "/no/such.png"]
    )
    assert code == 1
    assert "image not found" in capsys.readouterr().err


def test_read_image_builds_a_data_uri(tmp_path: Path) -> None:
    path = tmp_path / "pixel.png"
    path.write_bytes(b"\x89PNG\r\n")
    assert cli._read_image(str(path)).startswith("data:image/png;base64,")


def test_bulk_error_maps_to_exit_2(capsys, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(**kwargs):
        raise ValueError("prompt or prompt_file is required")

    monkeypatch.setattr(cli, "run_bulk", fake_run)
    assert cli.main_bulk(["--in", "items.jsonl", "--out", "out.jsonl"]) == 2
    assert "prompt or prompt_file" in capsys.readouterr().err


def test_bulk_exit_code_is_passed_through(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict = {}

    def fake_run(**kwargs):
        seen.update(kwargs)
        return {"exit_code": 3}

    monkeypatch.setattr(cli, "run_bulk", fake_run)
    code = cli.main_bulk(
        [
            "--in",
            "items.jsonl",
            "--out",
            "out.jsonl",
            "--prompt",
            "summarise {item_json}",
            "--require-keys",
            "a, b",
            "--no-batch-escalate",
            "--workers",
            "2",
        ]
    )
    assert code == 3
    assert seen["require_keys"] == ["a", "b"]
    assert seen["batch_escalate"] is False
    assert seen["workers"] == 2


def test_quota_entrypoint_delegates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli.quota, "main", lambda argv: 7)
    assert cli.main_quota(["--json"]) == 7


def test_bulk_defaults_parse() -> None:
    args = cli._bulk_parser().parse_args(["--in", "i.jsonl", "--out", "o.jsonl"])
    assert args.pilot == 5
    assert args.max_usd == 1.0
    assert json.loads(json.dumps({"input": args.input_path})) == {"input": "i.jsonl"}
