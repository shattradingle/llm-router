"""End-to-end: config file -> real HTTP transport -> role routing -> bulk rows."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from conftest import write_config

from llm_router import cli
from llm_router.bulk import run_bulk


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    bodies: list[dict[str, Any]] = []

    def do_POST(self) -> None:  # noqa: N802 - stdlib naming
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        type(self).bodies.append(body)
        answer = json.dumps(
            {
                "choices": [{"message": {"content": '{"title": "ok", "score": 9}'}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 4},
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(answer)))
        self.end_headers()
        self.wfile.write(answer)

    def log_message(self, *args: Any) -> None:
        return


@pytest.fixture()
def server():
    _Handler.bodies = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield httpd
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(2)


def _configure(port: int) -> None:
    base = f"http://127.0.0.1:{port}/v1"
    write_config(
        {
            "providers": {
                "ollama": {
                    "base_url": base,
                    "env_keys": [],
                    "key_files": [],
                    "requires_key": False,
                    "models": {"qwen2.5:7b": [0.0, 0.0]},
                }
            },
            "roles": {
                "bulk-free": ["ollama/qwen2.5:7b"],
                "bulk-fallback": ["ollama/qwen2.5:7b"],
                "fast": ["ollama/qwen2.5:7b"],
            },
        }
    )


def test_bulk_runs_against_a_real_endpoint(server, tmp_path: Path) -> None:
    _configure(server.server_port)
    items = tmp_path / "items.jsonl"
    items.write_text('{"id": 1, "n": 1}\n{"id": 2, "n": 2}\n')
    summary = run_bulk(
        input_path=items,
        output_path=tmp_path / "out.jsonl",
        prompt="Rate {n}",
        json_mode=True,
        require_keys=["title"],
        pilot=1,
        workers=1,
        usage_log=tmp_path / "usage.jsonl",
    )

    assert summary["exit_code"] == 0
    assert summary["ok_free"] == 2
    rows = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text().splitlines()]
    assert [row["output"]["score"] for row in rows] == [9, 9]
    assert all(row["provider"] == "ollama" for row in rows)
    assert [body["messages"][-1]["content"] for body in _Handler.bodies] == ["Rate 1", "Rate 2"]


def test_role_cli_calls_the_configured_endpoint(server, capsys) -> None:
    _configure(server.server_port)
    assert cli.main_role(["call", "--role", "fast", "--prompt", "hello"]) == 0
    out, err = capsys.readouterr()
    assert '{"title": "ok", "score": 9}' in out
    assert "ollama/qwen2.5:7b" in err
