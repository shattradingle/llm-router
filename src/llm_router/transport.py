"""Keep-alive HTTP transport for OpenAI-compatible endpoints."""

from __future__ import annotations

import http.client
import json
import threading
from collections.abc import Mapping
from typing import Any, Protocol
from urllib.parse import urlsplit

Connection = http.client.HTTPConnection
Pool = dict[tuple[str, str], tuple[Connection, float]]


class Transport(Protocol):
    """Anything that can POST JSON and return ``(status, decoded_body)``."""

    def post_json(
        self, url: str, payload: Mapping[str, Any], headers: Mapping[str, str], timeout: float
    ) -> tuple[int, dict[str, Any]]: ...


def decode_body(raw: bytes) -> dict[str, Any]:
    """Decode a response body, normalising non-object JSON into an error mapping."""
    text = raw.decode("utf-8", "replace")
    try:
        payload = json.loads(text)
    except ValueError:
        return {"_raw_error": text[:500], "_invalid_json": True}
    if not isinstance(payload, dict):
        return {"_raw_error": str(payload)[:500], "_invalid_json": True}
    return payload


class PooledTransport:
    """Keep-alive HTTP(S) connections, one pool per thread.

    The transport keeps a registry of every per-thread pool so ``close()`` can
    release sockets created by worker threads, not just the caller's.
    """

    def __init__(self) -> None:
        self._local = threading.local()
        self._lock = threading.Lock()
        self._pools: list[Pool] = []

    def _pool(self) -> Pool:
        pool = getattr(self._local, "pool", None)
        if pool is None:
            pool = {}
            self._local.pool = pool
            with self._lock:
                self._pools.append(pool)
        return pool

    def close(self) -> None:
        """Close every connection in every thread's pool. Call after work joins."""
        with self._lock:
            pools, self._pools = self._pools, []
        for pool in pools:
            for conn, _timeout in list(pool.values()):
                conn.close()
            pool.clear()

    def _take(self, key: tuple[str, str], scheme: str, netloc: str, timeout: float) -> Connection:
        entry = self._pool().pop(key, None)
        if entry is not None:
            conn, pooled_timeout = entry
            if pooled_timeout == timeout:
                return conn
            conn.close()
        factory = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
        return factory(netloc, timeout=timeout)

    def post_json(
        self, url: str, payload: Mapping[str, Any], headers: Mapping[str, str], timeout: float
    ) -> tuple[int, dict[str, Any]]:
        """POST JSON, reusing the connection; retry once on a stale socket."""
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            raise ValueError(f"unsupported URL {url!r}")
        key = (parts.scheme, parts.netloc)
        target = parts.path + (f"?{parts.query}" if parts.query else "")
        body = json.dumps(payload).encode("utf-8")
        attempt = 0
        while True:
            attempt += 1
            conn = self._take(key, parts.scheme, parts.netloc, timeout)
            try:
                conn.request("POST", target, body=body, headers=dict(headers))
                response = conn.getresponse()
                status = int(response.status)
                raw = response.read()
            except (http.client.HTTPException, OSError):
                conn.close()
                if attempt >= 2:
                    raise
                continue
            if response.will_close:
                conn.close()
            else:
                self._pool()[key] = (conn, timeout)
            return status, decode_body(raw)
