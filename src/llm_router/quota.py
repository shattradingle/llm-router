"""Usage and spend reporting from the JSONL telemetry log."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ._coerce import as_float, as_int
from .config import Config, usage_log_path
from .fileio import expand_path, read_json_rows
from .keys import ProviderStatus, provider_status

WINDOWS: tuple[tuple[str, int], ...] = (
    ("5h", 5 * 3600),
    ("24h", 24 * 3600),
    ("7d", 7 * 86400),
)
CALL_EVENTS = frozenset({"call", "role_call"})


@dataclass(frozen=True)
class WindowSummary:
    label: str
    events: int = 0
    calls: int = 0
    bulk_runs: int = 0
    ok_free: int = 0
    ok_fallback: int = 0
    failed: int = 0
    cost_usd: float = 0.0
    models: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True)
class UsageReport:
    path: str
    rows: int
    windows: tuple[WindowSummary, ...] = ()
    providers: tuple[ProviderStatus, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_usage(path: Path) -> list[dict[str, Any]]:
    """Read telemetry rows, skipping blank and malformed lines."""
    return read_json_rows(path)


def summarize_window(label: str, rows: Sequence[Mapping[str, Any]]) -> WindowSummary:
    """Aggregate one time window from already-filtered rows."""
    counts: dict[str, int] = {}
    calls = bulk_runs = ok_free = ok_fallback = failed = 0
    cost = 0.0
    for row in rows:
        event = str(row.get("event") or "")
        if event in CALL_EVENTS:
            calls += 1
        if event == "bulk_run":
            bulk_runs += 1
            ok_free += as_int(row.get("ok_free"))
            ok_fallback += as_int(row.get("ok_fallback"))
            failed += as_int(row.get("failed"))
        model = str(row.get("model") or "")
        if model:
            counts[model] = counts.get(model, 0) + 1
        cost += as_float(row.get("cost_usd"))
    return WindowSummary(
        label=label,
        events=len(rows),
        calls=calls,
        bulk_runs=bulk_runs,
        ok_free=ok_free,
        ok_fallback=ok_fallback,
        failed=failed,
        cost_usd=round(cost, 8),
        models=tuple(sorted(counts.items())),
    )


def summarize(
    rows: Sequence[Mapping[str, Any]],
    *,
    now: float | None = None,
    path: Path | None = None,
    config: Config | None = None,
) -> UsageReport:
    """Bucket rows into the standard windows and attach provider readiness."""
    moment = time.time() if now is None else float(now)
    stamped = [(as_float(row.get("ts"), minimum=None), row) for row in rows]
    windows = tuple(
        summarize_window(label, [r for stamp, r in stamped if stamp >= moment - seconds])
        for label, seconds in WINDOWS
    )
    statuses = tuple(provider_status(config).values())
    return UsageReport(
        path=str(path or usage_log_path()),
        rows=len(rows),
        windows=windows,
        providers=statuses,
    )


def format_report(report: UsageReport) -> str:
    """Human-readable, one line per window plus provider readiness."""
    lines = [f"usage: {report.path} ({report.rows} rows)"]
    for window in report.windows:
        lines.append(
            f"{window.label:<4}: events={window.events} calls={window.calls} "
            f"bulk_runs={window.bulk_runs} ok_free={window.ok_free} "
            f"ok_fallback={window.ok_fallback} failed={window.failed} "
            f"cost=${window.cost_usd:.6f}"
        )
    providers = "  ".join(
        f"{item.name}={'READY' if item.ready else (item.reason or 'missing')}"
        for item in report.providers
    )
    lines.append(f"roles: {providers or 'none configured'}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-quota", description="Usage and spend report for routed LLM calls"
    )
    parser.add_argument("--usage-log", default=None, help="telemetry JSONL path")
    parser.add_argument(
        "--now", type=float, default=None, help="override the clock (epoch seconds)"
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="emit JSON")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    path = expand_path(args.usage_log) if args.usage_log else usage_log_path()
    report = summarize(load_usage(path), now=args.now, path=path)
    if args.as_json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
