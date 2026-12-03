# Architecture Tradeoffs & Hard Bugs Fixed

## 1. Why Stdlib-Only (No `openai` / `httpx` / `pydantic`)

- Bulk batch scripts break silently across SDK minor versions and drag 40+ transitive dependencies into cron/container jobs.
- `llm-router` uses Python's `http.client` with a per-thread keep-alive pool (`PooledTransport`) and a central registry so `close()` reaps sockets opened by worker threads—not just the calling thread.

## 2. Pilot Gate Before Fan-Out

- **Failure mode:** Sending 10,000 items to a thread pool when the prompt schema or upstream provider is broken burns the entire spend budget in seconds.
- **Design:** `BulkRunner` always executes a small serial pilot first (`pilot_size`), validates every reply against deterministic validators (`json_keys`, size, or external subprocess), and aborts before spawning the worker pool if the pilot failure rate exceeds the threshold.

## 3. Append-Only JSONL Checkpointing vs SQLite Locking

- Each completed row is flushed immediately as a single newline-terminated JSON object (`fileio.encode_row`).
- On crash or SIGINT, rerunning the exact same command scans committed `ok` IDs in milliseconds and skips them with zero redundant API calls.
