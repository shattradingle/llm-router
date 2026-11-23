"""Validated, resumable, spend-capped bulk runs."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import checkpoint
from .config import usage_log_path
from .roles import CallResult, call_role
from .state import ItemContext, RunState
from .validators import ValidationResult, format_prompt, repair_message, validate_reply

CallFn = Callable[..., Any]


@dataclass
class BulkOptions:
    """Every knob of one bulk run."""

    input_path: Path
    output_path: Path
    prompt: str | None = None
    prompt_file: Path | None = None
    system: str | None = None
    json_mode: bool = False
    require_keys: Sequence[str] = field(default_factory=tuple)
    min_chars: int = 0
    max_chars: int | None = None
    validator_cmd: str | None = None
    pilot: int = 5
    pilot_max_fail: float = 0.50
    primary_role: str = "bulk-free"
    fallback_role: str = "bulk-fallback"
    free_retries: int = 2
    escalate_rate: float = 0.20
    batch_escalate: bool = True
    max_usd: float = 1.00
    workers: int = 4
    simulate_bad_free: bool = False
    usage_log: Path | None = None

    def template(self) -> str:
        if self.prompt is not None:
            return self.prompt
        if self.prompt_file is not None:
            return Path(self.prompt_file).expanduser().read_text(encoding="utf-8")
        raise ValueError("prompt or prompt_file is required")

    def telemetry_path(self) -> Path:
        return Path(self.usage_log).expanduser() if self.usage_log else usage_log_path()


class BulkRunner:
    """Runs a pilot, then a thread pool, checkpointing every finished row."""

    def __init__(self, options: BulkOptions, call_fn: CallFn | None = None) -> None:
        self.options = options
        self._call_fn: CallFn = call_fn or _default_call
        self.state = RunState(
            Path(options.output_path).expanduser(),
            options.telemetry_path(),
            max_usd=options.max_usd,
            escalate_rate=options.escalate_rate,
            batch_escalate=options.batch_escalate,
        )
        self._template = ""
        self._started = 0.0

    def run(self) -> dict[str, Any]:
        """Execute the job. The returned ``exit_code`` is authoritative."""
        opts = self.options
        if opts.free_retries < 0:
            raise ValueError("free_retries must be >= 0")
        self._template = opts.template()
        items = checkpoint.load_items(Path(opts.input_path).expanduser())
        done = checkpoint.load_done_ids(Path(opts.output_path).expanduser())
        pending = [
            (index, item)
            for index, item in enumerate(items)
            if str(item.get("id", index)) not in done
        ]
        Path(opts.output_path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        self._started = time.time()
        pilot = pending[: max(0, opts.pilot)]
        self._run_pilot(pilot)
        if self.state.aborted is None and not self.state.stop.is_set():
            self._run_rest(pending[len(pilot):])
        summary = self.state.summary(len(pending), self._started)
        self.state.write_telemetry(summary)
        self.state.report(summary)
        return summary

    def _run_pilot(self, work: Sequence[tuple[int, Mapping[str, Any]]]) -> None:
        rows: list[dict[str, Any]] = []
        for index, item in work:
            if self.state.stop.is_set():
                break
            row = self._process(index, item)
            if row is not None:
                rows.append(row)
        if rows and not self.state.stop.is_set():
            failed = sum(1 for row in rows if row["status"] == "failed")
            if failed / len(rows) > self.options.pilot_max_fail:
                self.state.abort("pilot")

    def _run_rest(self, work: Sequence[tuple[int, Mapping[str, Any]]]) -> None:
        if not work:
            return
        workers = max(1, int(self.options.workers))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(self._process_pair, work))

    def _process_pair(self, pair: tuple[int, Mapping[str, Any]]) -> dict[str, Any] | None:
        return self._process(*pair)

    def _process(self, index: int, item: Mapping[str, Any]) -> dict[str, Any] | None:
        if self.state.stop.is_set():
            return None
        context = self._context(index, item)
        if not self.state.escalate_now():
            row = self._primary(context)
            if row is not None:
                return row
        return self._fallback(context)

    def _context(self, index: int, item: Mapping[str, Any]) -> ItemContext:
        messages: list[dict[str, Any]] = []
        if self.options.system:
            messages.append({"role": "system", "content": self.options.system})
        messages.append({"role": "user", "content": format_prompt(self._template, item)})
        return ItemContext(item_id=str(item.get("id", index)), item=item, messages=messages)

    def _primary(self, context: ItemContext) -> dict[str, Any] | None:
        for number in range(1, self.options.free_retries + 2):
            if self.state.stop.is_set():
                return None
            if self.state.spend_reached():
                self.state.abort("max_usd")
                self.state.stop.set()
                return None
            send = list(context.messages)
            if number > 1 and context.last_error:
                send.append(repair_message(context.last_error, self.options.json_mode))
            record = self._call(self.options.primary_role, send, "primary", number)
            context.attempts.append(record)
            if not record.get("ok"):
                context.last_error = str(record.get("error") or "call failed")
                continue
            self._account(context, record)
            raw = str(record.pop("_text", ""))
            check = self._validate(raw, context.item)
            if check.ok:
                self.state.primary_done(ok=True)
                return self._row(context, record, raw, "free", check.parsed)
            context.last_error = check.reason
            context.raw = raw
            record["validation_error"] = check.reason
        self.state.primary_done(ok=False)
        return None

    def _fallback(self, context: ItemContext) -> dict[str, Any] | None:
        for number in (1, 2):
            if self.state.stop.is_set():
                return None
            if self.state.spend_reached():
                self.state.abort("max_usd")
                self.state.stop.set()
                return None
            send = list(context.messages)
            if number > 1 and context.last_error:
                send.append(repair_message(context.last_error, self.options.json_mode))
            record = self._call(self.options.fallback_role, send, "fallback", number)
            context.attempts.append(record)
            if not record.get("ok"):
                context.last_error = str(record.get("error") or "call failed")
                continue
            self._account(context, record)
            raw = str(record.pop("_text", ""))
            check = self._validate(raw, context.item)
            if check.ok:
                self.state.fallback_ok()
                return self._row(context, record, raw, "fallback", check.parsed)
            context.last_error = check.reason
            context.raw = raw
            record["validation_error"] = check.reason
        self.state.mark_failed()
        return self.state.append(self._failed_row(context))

    def _call(self, role: str, messages: list[dict[str, Any]], stage: str,
              number: int) -> dict[str, Any]:
        record: dict[str, Any] = {"stage": stage, "attempt": number, "role": role, "ok": False}
        if self.options.simulate_bad_free and role == self.options.primary_role:
            record.update({
                "ok": True,
                "provider": "simulated",
                "model": "bad-free",
                "cost_usd": 0.0,
                "latency_ms": 0,
                "_text": "SIMULATED GARBAGE - not valid JSON",
            })
            return record
        try:
            result = self._call_fn(
                role,
                messages,
                json_mode=self.options.json_mode,
                max_tokens=4096,
                temperature=0.2,
                caller="bulk",
            )
        except Exception as exc:  # provider faults must not kill the run
            record["error"] = f"{type(exc).__name__}: {exc}"
            record["route_attempts"] = list(getattr(exc, "attempts", []) or [])
            return record
        data = result.to_dict() if isinstance(result, CallResult) else dict(result)
        record.update({
            "provider": data.get("provider"),
            "model": data.get("model"),
            "cost_usd": round(float(data.get("cost_usd") or 0.0), 8),
            "latency_ms": data.get("latency_ms"),
            "ok": True,
            "_text": str(data.get("text") or ""),
        })
        return record

    def _validate(self, raw: str, item: Mapping[str, Any]) -> ValidationResult:
        return validate_reply(
            raw,
            json_mode=self.options.json_mode,
            require_keys=self.options.require_keys,
            min_chars=self.options.min_chars,
            max_chars=self.options.max_chars,
            validator_cmd=self.options.validator_cmd,
            item=item,
        )

    def _row(self, context: ItemContext, record: Mapping[str, Any], raw: str,
             tier: str, parsed: object) -> dict[str, Any]:
        return self.state.append({
            "id": context.item_id,
            "status": "ok",
            "tier": tier,
            "provider": record.get("provider"),
            "model": record.get("model"),
            "cost_usd": round(context.cost_usd, 8),
            "output": parsed,
            "raw": raw,
            "error": None,
            "attempts": context.attempts,
        })

    def _failed_row(self, context: ItemContext) -> dict[str, Any]:
        last = context.attempts[-1] if context.attempts else {}
        return {
            "id": context.item_id,
            "status": "failed",
            "tier": "fallback",
            "provider": last.get("provider"),
            "model": last.get("model"),
            "cost_usd": round(context.cost_usd, 8),
            "output": None,
            "raw": context.raw or None,
            "error": context.last_error or "all attempts failed",
            "attempts": context.attempts,
        }

    def _account(self, context: ItemContext, record: Mapping[str, Any]) -> None:
        amount = float(record.get("cost_usd") or 0.0)
        context.cost_usd += amount
        self.state.account(amount)


def _default_call(role: str, messages: list[dict[str, Any]], **kwargs: Any) -> CallResult:
    return call_role(role, messages, **kwargs)


def run_bulk(
    *,
    input_path: str | Path,
    output_path: str | Path,
    prompt: str | None = None,
    prompt_file: str | Path | None = None,
    system: str | None = None,
    json_mode: bool = False,
    require_keys: Sequence[str] | None = None,
    min_chars: int = 0,
    max_chars: int | None = None,
    validator_cmd: str | None = None,
    pilot: int = 5,
    pilot_max_fail: float = 0.50,
    primary_role: str = "bulk-free",
    fallback_role: str = "bulk-fallback",
    free_retries: int = 2,
    escalate_rate: float = 0.20,
    batch_escalate: bool = True,
    max_usd: float = 1.00,
    workers: int = 4,
    call_fn: CallFn | None = None,
    simulate_bad_free: bool = False,
    usage_log: str | Path | None = None,
) -> dict[str, Any]:
    """Build options and run one job; returns the summary dict."""
    options = BulkOptions(
        input_path=Path(input_path),
        output_path=Path(output_path),
        prompt=prompt,
        prompt_file=Path(prompt_file) if prompt_file is not None else None,
        system=system,
        json_mode=json_mode,
        require_keys=tuple(require_keys or ()),
        min_chars=min_chars,
        max_chars=max_chars,
        validator_cmd=validator_cmd,
        pilot=pilot,
        pilot_max_fail=pilot_max_fail,
        primary_role=primary_role,
        fallback_role=fallback_role,
        free_retries=free_retries,
        escalate_rate=escalate_rate,
        batch_escalate=batch_escalate,
        max_usd=max_usd,
        workers=workers,
        simulate_bad_free=simulate_bad_free,
        usage_log=Path(usage_log) if usage_log is not None else None,
    )
    return BulkRunner(options, call_fn=call_fn).run()
