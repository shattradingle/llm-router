"""Keep-alive transport against a local HTTP server (no external network)."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from llm_router.transport import PooledTransport, decode_body


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    hits = 0
    client_ports: list[int] = []
    fail = False

    def do_POST(self) -> None:  # noqa: N802 - stdlib naming
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        type(self).hits += 1
        type(self).client_ports.append(self.client_address[1])
        status = 500 if type(self).fail else 200
        payload = json.dumps({"hit": type(self).hits, "echo": body.get("n")}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args: Any) -> None:
        return


@pytest.fixture()
def server():
    _Handler.hits = 0
    _Handler.client_ports = []
    _Handler.fail = False
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield httpd
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(2)


def test_connection_is_reused_between_posts(server) -> None:
    transport = PooledTransport()
    url = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"

    first = transport.post_json(url, {"n": 1}, {"Content-Type": "application/json"}, 5)
    second = transport.post_json(url, {"n": 2}, {"Content-Type": "application/json"}, 5)
    transport.close()

    assert first == (200, {"hit": 1, "echo": 1})
    assert second == (200, {"hit": 2, "echo": 2})
    assert _Handler.client_ports[0] == _Handler.client_ports[1]


def test_error_status_is_returned_not_raised(server) -> None:
    _Handler.fail = True
    transport = PooledTransport()
    url = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
    status, payload = transport.post_json(url, {}, {}, 5)
    transport.close()
    assert status == 500
    assert payload["hit"] == 1


def test_bad_url_is_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported URL"):
        PooledTransport().post_json("ftp://example/x", {}, {}, 1)


def test_close_releases_pools_created_by_worker_threads(server) -> None:
    transport = PooledTransport()
    url = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
    barrier = threading.Barrier(2)

    def hit(_: int) -> tuple[int, dict[str, Any]]:
        barrier.wait()
        return transport.post_json(url, {"n": 1}, {"Content-Type": "application/json"}, 5)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(hit, range(2)))

    assert len(transport._pools) == 2
    transport.close()
    assert transport._pools == []


def test_decode_body_handles_non_object_and_non_json() -> None:
    assert decode_body(b'{"a": 1}') == {"a": 1}
    assert decode_body(b"[1, 2]")["_invalid_json"] is True
    assert decode_body(b"<html>")["_invalid_json"] is True
    assert "html" in decode_body(b"<html>")["_raw_error"]
