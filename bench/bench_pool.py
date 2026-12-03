"""In-memory stub-transport overhead benchmark for llm-router.

Measures thread-pool dispatch, reply validation, fsynced JSONL checkpointing,
resume skipping, and pilot-gate abort overhead without network or LLM latency.
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from llm_router.bulk import run_bulk  # noqa: E402
from llm_router.roles import CallResult  # noqa: E402


def _make_stub(counter: list[int], lock: threading.Lock, *, fail: bool = False):
    def _call(role: str, messages: list[dict[str, Any]], **kwargs: Any) -> CallResult:
        with lock:
            counter[0] += 1
        if fail:
            raise RuntimeError("simulated upstream failure")
        return CallResult(
            text=json.dumps({"label": "ok", "score": 1}),
            provider="stub",
            model="stub/fast",
            prompt_tokens=120,
            completion_tokens=24,
            cost_usd=0.0001,
        )

    return _call


def main() -> None:
    n_items = 500
    print("# Runner overhead benchmark (in-memory stub transport, no network/LLM I/O)")
    with tempfile.TemporaryDirectory() as raw_dir:
        tmp = Path(raw_dir)
        in_path = tmp / "in.jsonl"
        out_path = tmp / "out.jsonl"
        in_path.write_text(
            "\n".join(json.dumps({"id": f"item-{i}", "text": f"row {i}"}) for i in range(n_items))
            + "\n",
            encoding="utf-8",
        )

        calls = [0]
        lock = threading.Lock()
        t0 = time.perf_counter()
        summary = run_bulk(
            call_fn=_make_stub(calls, lock),
            input_path=in_path,
            output_path=out_path,
            prompt="Classify: {text}",
            json_mode=True,
            require_keys=("label", "score"),
            workers=8,
            pilot=10,
            usage_log=tmp / "usage.jsonl",
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ok = summary["ok_free"] + summary["ok_fallback"]
        per_row_ms = elapsed_ms / ok if ok else 0.0
        print(
            f"stub_pool_fsync_500 | ok:{ok}/{n_items} | "
            f"{elapsed_ms:6.1f} ms ({per_row_ms:.3f} ms/row) | calls:{calls[0]}"
        )

        resume_calls = [0]
        t1 = time.perf_counter()
        resumed = run_bulk(
            call_fn=_make_stub(resume_calls, lock),
            input_path=in_path,
            output_path=out_path,
            prompt="Classify: {text}",
            json_mode=True,
            require_keys=("label", "score"),
            workers=8,
            pilot=10,
            usage_log=tmp / "usage.jsonl",
        )
        resume_ms = (time.perf_counter() - t1) * 1000.0
        print(
            f"resume_skip_500     | processed:{resumed['processed']}/{n_items} | "
            f"{resume_ms:6.1f} ms | redundant_calls:{resume_calls[0]}"
        )

        bad_calls = [0]
        bad_out = tmp / "bad.jsonl"
        bad_summary = run_bulk(
            call_fn=_make_stub(bad_calls, lock, fail=True),
            input_path=in_path,
            output_path=bad_out,
            prompt="Classify: {text}",
            json_mode=True,
            require_keys=("label", "score"),
            workers=8,
            pilot=5,
            pilot_max_fail=0.4,
            free_retries=0,
            usage_log=tmp / "usage_bad.jsonl",
        )
        print(
            f"pilot_gate_abort    | aborted:{bad_summary['aborted']} "
            f"(exit {bad_summary['exit_code']}) | "
            f"calls_before_halt:{bad_calls[0]}/{n_items}"
        )


if __name__ == "__main__":
    main()
