"""Deterministic reply validation and prompt formatting."""

from __future__ import annotations

import json
import shlex
import sys

from llm_router.validators import (
    FENCE_RE,
    format_prompt,
    repair_message,
    strip_fences,
    validate_reply,
)


def test_strip_fences_handles_language_tags_and_plain_text() -> None:
    assert strip_fences('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_fences("```\nplain\n```") == "plain"
    assert strip_fences("  no fence  ") == "no fence"
    assert strip_fences("") == ""
    assert FENCE_RE.match("```python\nx = 1\n```")


def test_valid_json_with_required_keys() -> None:
    result = validate_reply(
        '```json\n{"title": "a", "tags": ["x"]}\n```',
        json_mode=True,
        require_keys=["title", "tags"],
    )
    assert result.ok is True
    assert result.parsed == {"title": "a", "tags": ["x"]}
    assert result.reason == ""


def test_empty_required_values_are_rejected_together() -> None:
    result = validate_reply('{"title": "", "tags": []}', json_mode=True,
                            require_keys=["title", "tags"])
    assert result.ok is False
    assert "title" in result.reason and "tags" in result.reason


def test_json_array_is_rejected_when_keys_are_required() -> None:
    result = validate_reply("[1, 2]", json_mode=True, require_keys=["title"])
    assert result.ok is False
    assert "expected an object" in result.reason


def test_invalid_json_reports_the_parser_message() -> None:
    result = validate_reply("not json", json_mode=True)
    assert result.ok is False
    assert result.reason.startswith("invalid JSON:")


def test_length_bounds() -> None:
    short = validate_reply("short", min_chars=20)
    assert short.ok is False and "too short" in short.reason

    long = validate_reply("x" * 30, max_chars=10)
    assert long.ok is False and "too long" in long.reason

    exact = validate_reply("x" * 10, min_chars=10, max_chars=10)
    assert exact.ok is True


def test_subprocess_validator_uses_the_documented_payload() -> None:
    script = (
        "import sys,json; d=json.load(sys.stdin); "
        'sys.exit(0 if d["output"] == "good" and d["item"]["id"] == "1" else 7)'
    )
    command = f"{sys.executable} -c {shlex.quote(script)}"
    assert validate_reply("good", validator_cmd=command, item={"id": "1"}).ok is True
    failed = validate_reply("bad", validator_cmd=command, item={"id": "1"})
    assert failed.ok is False
    assert "7" in failed.reason


def test_validator_that_cannot_run_is_a_failure() -> None:
    result = validate_reply("x", validator_cmd="echo \x00")
    assert result.ok is False
    assert "validator failed to run" in result.reason


def test_format_prompt_keeps_unknown_placeholders() -> None:
    item = {"id": "a1", "name": "widget"}
    out = format_prompt("{item_json} | {name} | {missing}", item)
    assert json.loads(out.split(" | ")[0]) == item
    assert "{missing}" in out


def test_format_prompt_survives_bad_templates() -> None:
    assert format_prompt("{unclosed", {"a": 1}) == "{unclosed"
    assert format_prompt("{0}", {"a": 1}) == "{0}"


def test_repair_message_mentions_the_error_and_json() -> None:
    message = repair_message("missing key: title", True)
    assert message["role"] == "user"
    assert "missing key: title" in message["content"]
    assert "valid JSON" in message["content"]
    assert "valid JSON" not in repair_message("short", False)["content"]
