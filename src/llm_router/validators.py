"""Deterministic reply validation: fences, JSON shape, bounds, subprocess gate."""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

FENCE_RE = re.compile(r"^\s*```[a-zA-Z0-9_-]*[ \t]*\r?\n(.*?)\r?\n?```\s*$", re.DOTALL)
FIELD_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of one reply check."""

    ok: bool
    parsed: object
    reason: str
    cleaned: str


def strip_fences(text: str) -> str:
    """Drop one surrounding markdown fence, if present."""
    match = FENCE_RE.match(text or "")
    return match.group(1).strip() if match else (text or "").strip()


def format_prompt(template: str, item: Mapping[str, Any]) -> str:
    """Fill ``{item_json}`` and top-level item keys; unknown fields stay literal.

    Substitution is token-based rather than ``str.format`` so JSON templates such
    as ``{"title": {title}}`` need no brace escaping.
    """
    data = {str(key): value for key, value in item.items()}
    data["item_json"] = json.dumps(item, ensure_ascii=False)

    def replace(match: re.Match[str]) -> str:
        key = match.group(1)
        return str(data[key]) if key in data else match.group(0)

    return FIELD_RE.sub(replace, template)


def _non_empty(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip() != ""
    if isinstance(value, (list, tuple, dict, set)):
        return len(value) > 0
    return True


def _run_validator(command: str, item: Mapping[str, Any], parsed: object,
                    raw: str) -> str:
    payload = json.dumps({"item": item, "output": parsed, "raw": raw})
    try:
        proc = subprocess.run(
            command,
            shell=True,
            input=payload,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return f"validator failed to run: {exc}"
    if proc.returncode == 0:
        return ""
    return ((proc.stderr or proc.stdout or "").strip() or f"validator exit {proc.returncode}")[:500]


def validate_reply(
    text: str,
    *,
    json_mode: bool = False,
    require_keys: Sequence[str] | None = None,
    min_chars: int = 0,
    max_chars: int | None = None,
    validator_cmd: str | None = None,
    item: Mapping[str, Any] | None = None,
) -> ValidationResult:
    """Check a reply without any model in the loop."""
    cleaned = strip_fences(text)
    parsed: object = cleaned
    if json_mode or require_keys:
        try:
            parsed = json.loads(cleaned)
        except ValueError as exc:
            return ValidationResult(False, None, f"invalid JSON: {exc}", cleaned)

    if require_keys:
        if not isinstance(parsed, dict):
            reason = "invalid JSON: expected an object with required keys"
            return ValidationResult(False, None, reason, cleaned)
        missing = [key for key in require_keys if key not in parsed or not _non_empty(parsed[key])]
        if missing:
            reason = "missing/empty required key(s): " + ", ".join(missing)
            return ValidationResult(False, parsed, reason, cleaned)

    length = len(cleaned)
    if min_chars and length < min_chars:
        return ValidationResult(False, parsed, f"response too short: {length} < {min_chars} chars",
                                cleaned)
    if max_chars is not None and length > max_chars:
        return ValidationResult(False, parsed, f"response too long: {length} > {max_chars} chars",
                                cleaned)

    if validator_cmd:
        reason = _run_validator(validator_cmd, item or {}, parsed, text)
        if reason:
            return ValidationResult(False, parsed, reason, cleaned)

    return ValidationResult(True, parsed, "", cleaned)


def repair_message(reason: str, json_mode: bool) -> dict[str, str]:
    """A user turn that hands the model its own validation error."""
    tail = " Return valid JSON only." if json_mode else ""
    content = (
        f"Your previous reply failed validation: {reason} "
        f"Return only a corrected answer that satisfies the requirement.{tail}"
    ).strip()
    return {"role": "user", "content": content}
