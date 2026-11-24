"""Defensive numeric coercion for untrusted JSON payloads."""

from __future__ import annotations

from typing import Any


def as_int(value: Any, default: int = 0, *, minimum: int | None = 0) -> int:
    """Coerce to ``int``, falling back to ``default`` and clamping if asked."""
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return number if minimum is None else max(minimum, number)


def as_float(value: Any, default: float = 0.0, *, minimum: float | None = 0.0) -> float:
    """Coerce to ``float``, falling back to ``default`` and clamping if asked."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if minimum is None else max(minimum, number)
