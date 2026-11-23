"""Run-wide bookkeeping: spend cap, batch escalation, checkpoints, telemetry."""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event, Lock
from typing import Any

from . import checkpoint


@dataclass
class Stats:
    ok_free: int = 0
    ok_fallback: int = 0
    failed: int = 0
    primary_tried: int = 0
    primary_failed: int = 0
    cost_usd: float = 0.0
    processed: int = 0


@dataclass
class ItemContext:
    """Per-item state carried between the primary and fallback stages."""

    item_id: str
    item: Mapping[str, Any]
    messages: list[dict[str, Any]]
    attempts: list[dict[str, Any]] = field(default_factory=list)
    cost_usd: float = 0.0
    last_error: str = ""
    raw: str = ""


class RunState:
    """Thread-safe state shared by the pilot and every worker."""

    def __init__(
        self,
        output_path: Path,
        usage_path: Path,
        *,
        max_usd: float,
        escalate_rate: float,
        batch_escalate: bool,
    ) -> None:
        self.output_path = output_path
        self.usage_path = usage_path
        self.max_usd = max_usd
        self.escalate_rate = escalate_rate
        self.batch_escalate = batch_escalate
        self.lock = Lock()
        self.stop = Event()
        self.stats = Stats()
        self.aborted: str | None = None
        self.batch_escalated = False

    def account(self, amount: float) -> None:
        with self.lock:
            self.stats.cost_usd = round(self.stats.cost_usd + float(amount or 0.0), 8)

    def spend_reached(self) -> bool:
        with self.lock:
            return self.stats.cost_usd >= self.max_usd

    def abort(self, reason: str) -> None:
        with self.lock:
            self.aborted = self.aborted or reason

    def primary_done(self, ok: bool) -> None:
        with self.lock:
            self.stats.primary_tried += 1
            if ok:
                self.stats.ok_free += 1
                self.stats.processed += 1
            else:
                self.stats.primary_failed += 1

    def fallback_ok(self) -> None:
        with self.lock:
            self.stats.ok_fallback += 1
            self.stats.processed += 1

    def mark_failed(self) -> None:
        with self.lock:
            self.stats.failed += 1
            self.stats.processed += 1

    def escalate_now(self) -> bool:
        with self.lock:
            if self.batch_escalated:
                return True
            if not self.batch_escalate or self.stats.primary_tried < 10:
                return False
            failed_rate = self.stats.primary_failed / self.stats.primary_tried
            if failed_rate > self.escalate_rate:
                self.batch_escalated = True
                return True
            return False

    def append(self, row: Mapping[str, Any]) -> dict[str, Any]:
        with self.lock:
            checkpoint.append_row(self.output_path, row)
        return dict(row)

    def summary(self, total: int, started: float) -> dict[str, Any]:
        exit_code = {"pilot": 3, "max_usd": 4}.get(self.aborted or "", 0)
        with self.lock:
            stats = Stats(**vars(self.stats))
        return {
            "total": total,
            "processed": stats.processed,
            "ok_free": stats.ok_free,
            "ok_fallback": stats.ok_fallback,
            "failed": stats.failed,
            "cost_usd": round(stats.cost_usd, 8),
            "dur_s": round(time.time() - started, 3),
            "aborted": self.aborted,
            "batch_escalated": self.batch_escalated,
            "exit_code": exit_code,
        }

    def write_telemetry(self, summary: Mapping[str, Any]) -> None:
        checkpoint.write_telemetry(
            self.usage_path,
            {
                "ts": int(time.time()),
                "event": "bulk_run",
                "total": summary["total"],
                "ok_free": summary["ok_free"],
                "ok_fallback": summary["ok_fallback"],
                "failed": summary["failed"],
                "cost_usd": summary["cost_usd"],
                "dur_s": summary["dur_s"],
                "aborted": summary["aborted"],
            },
        )

    def report(self, summary: Mapping[str, Any]) -> None:
        print(
            f"bulk: total={summary['total']} ok_free={summary['ok_free']} "
            f"ok_fallback={summary['ok_fallback']} failed={summary['failed']} "
            f"cost=${summary['cost_usd']:.6f} dur={summary['dur_s']}s "
            f"aborted={summary['aborted']} exit={summary['exit_code']}"
        )
