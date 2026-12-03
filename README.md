# llm-router

Role-based routing for OpenAI-compatible LLM providers, with deterministic reply
validation, a pilot gate, spend caps, and an append-only JSONL checkpoint that makes
bulk runs resumable. Standard library only; no SDK dependency.

## Architecture

```
                       config.json / environment
                                 |
                                 v
 +-----------+          +---------------+          +-------------+
 |  cli.py   |--------->|    bulk.py    |--------->|  roles.py   |
 | llm-bulk  |          |  BulkRunner   |          |  call_role  |
 | llm-role  |          |  pilot + pool |          |  fallback   |
 | llm-quota |          +-------+-------+          +------+------+
 +-----+-----+                  |                        |
       |                 +------v------+          +------v------+
       |                 | validators  |          | transport   |
       |                 | JSON, size, |          | keep-alive  |
       |                 | subprocess  |          | HTTP(S)     |
       |                 +------+------+          +------+------+
       |                        |                        |
       |                 +------v------+          +------v------+
       +---------------->| state.py    |          |  providers  |
                         | spend/abort |          |  key files  |
                         | JSONL rows  |          |  env vars   |
                         +-------------+          +-------------+
```

A bulk job loads pending items, runs a small pilot serially, gates the rest on the
pilot failure rate, then hands the remainder to a thread pool. Each finished row is
appended and flushed immediately, so a rerun skips every id already marked `ok`.

## Install

```sh
python -m venv .venv
. .venv/bin/activate
pip install -e '.[dev]'
```

This installs three console scripts: `llm-bulk`, `llm-role`, and `llm-quota`.
`python -m llm_router.postcheck` provides the repository gate described below.

## Configuration

Configuration is merged over built-in defaults, so a file only needs the fields it
changes. Paths follow the XDG base directory specification:

| Purpose | Default | Environment override |
| --- | --- | --- |
| Config file | `$XDG_CONFIG_HOME/llm-router/config.json` | `LLM_ROUTER_CONFIG` |
| Usage log | `$XDG_DATA_HOME/llm-router/usage.jsonl` | `LLM_ROUTER_USAGE_LOG` |
| Extra keys | `$XDG_CONFIG_HOME/llm-router/keys.env` | `LLM_ROUTER_KEYS_FILE` |
| Local pool URL | `http://127.0.0.1:3001/v1` | `FREELLM_BASE_URL` |

Credentials are resolved in this order: process environment (`OPENROUTER_API_KEY`,
`DEEPSEEK_API_KEY`, `FREELLM_API_KEY`), then provider `key_files`, then the keys
file. Source labels are reported; key values are never printed, logged, or returned.

`FREELLM_BASE_URL` may be an API root (`.../v1`) or a full chat-completions URL.
Relative `key_files` entries resolve against the directory holding `config.json`.

### Role config schema

```json
{
  "providers": {
    "openrouter": {
      "base_url": "https://openrouter.ai/api/v1",
      "env_keys": ["OPENROUTER_API_KEY"],
      "key_files": ["keys/openrouter.key"],
      "headers": {"HTTP-Referer": "http://localhost"},
      "requires_key": true,
      "models": {"z-ai/glm-5.3-flash": [0.04, 0.08]}
    }
  },
  "roles": {
    "fast": ["openrouter/z-ai/glm-5.3-flash", "deepseek/deepseek-flash"]
  }
}
```

- `providers.<name>.base_url` — API root or full chat-completions URL.
- `providers.<name>.env_keys` — environment variable names, in priority order.
- `providers.<name>.key_files` — files containing a bare key; `~` is expanded.
- `providers.<name>.headers` — extra request headers.
- `providers.<name>.requires_key` — set `false` for a local endpoint that accepts none.
- `providers.<name>.models` — `model -> [usd_per_1m_input, usd_per_1m_output]`.
- `roles.<name>` — ordered `provider/model` routes; routing stops at the first success.

Run `llm-role init` to write the defaults, then `llm-role status` to see readiness and
chains. `llm-role call` reports provider, model, token counts, cost, and latency on
stderr, keeping stdout clean for piping.

## CLI

```sh
llm-role status
llm-role call --role fast --prompt "Summarise this contract" --json
llm-role call --role vision --prompt "What is in this screenshot?" --image shot.png

llm-bulk --in items.jsonl --out out.jsonl \
  --prompt 'Summarise: {item_json}' \
  --json --require-keys title,tags --pilot 5 --max-usd 1.00 --workers 4

llm-quota                # 5h / 24h / 7d windows plus provider readiness
llm-quota --json         # machine-readable report
```

Prompt substitution recognises `{item_json}` and any top-level item key. Unknown
`{tokens}` stay literal, and JSON braces need no escaping, so
`{"title": {title}}` works as written. `--prompt-file` reads the template once.

Exit codes for `llm-bulk`: `0` completed, `2` invalid input or arguments, `3` pilot
circuit breaker, `4` spend cap reached. Partial output is always valid JSONL.

## Pilot gate

Before spending on a whole file, the runner processes the first `--pilot` pending
items serially. If the failed-row ratio exceeds `--pilot-max-fail` (default `0.50`),
the job aborts with exit code `3` and leaves the checkpoint intact. A pilot that
passes releases the remaining items to `--workers` threads.

A second, run-wide gate raises the fallback tier early: once at least ten primary
attempts exist and the primary failure rate exceeds `--escalate-rate`, every later
item skips the primary chain. This keeps a degraded free pool from burning retries
on all remaining rows.

## Validation

Validation is deterministic and runs after every reply, with the validation error
fed back as a repair message before the next attempt:

1. Surrounding markdown fences are stripped.
2. JSON mode parses the body and rejects non-objects.
3. `--require-keys` rejects missing or empty values (empty string, list, or object).
4. `--min-chars` / `--max-chars` bound the cleaned text length.
5. `--validator-cmd` runs a shell command with a JSON object on stdin:
   `{"item": {...}, "output": ..., "raw": "..."}`. A failing exit code is a failure; the
   command's stderr (or stdout) becomes the reason.

The primary role gets `--free-retries` extra attempts; the fallback role gets two.
A row is written only after a reply passes, except failures, which are written with
`status: "failed"` so the run remains observable.

## Checkpointing

Output is append-only JSONL. Each row carries `id`, `status`, `tier`, `provider`,
`model`, `cost_usd`, `output`, `raw`, `error`, and the full attempt trace. Appends
take a lock, open the file once, and flush plus `fsync` before releasing it, so a
crash cannot leave a half-written row.

On start the runner rereads the output and skips every id whose row is `ok`. Failed
rows are retried on the next run, which makes retries free of duplicated spend. A
`bulk_run` telemetry event is appended to the usage log with totals, cost, duration,
and abort reason; `llm-quota` aggregates those events.

## Repository gate

`python -m llm_router.postcheck check --cwd .` inspects touched files, runs `ruff`
and `shellcheck`, enforces the file and function size caps, and runs the local test
suite. `snapshot` before work and `check --before <snapshot>` after it compares file
stats so unchanged dirty files are ignored.

## Development

```sh
pytest
ruff check src tests
```

Tests are hermetic: every test gets its own `HOME` and XDG roots, credentials are
cleared, HTTP is served by a loopback socket or an injected transport, and nothing
reads a real provider key or reaches the public network.


## Benchmarks

Measured offline (`PYTHONPATH=src python bench/bench_pool.py`, 8 workers, deterministic transport):

| Scenario | Result | Time | Notes |
| --- | --- | ---: | --- |
| 500-item validated JSONL pool | `500/500 ok` | **35.1 ms** | **14,261 items/s**, fsynced JSONL |
| Crash-resume against 500 `ok` rows | `0 redundant calls` | **3.4 ms** | Skips committed IDs on startup |
| Broken upstream pilot gate (`pilot=5`) | `aborted=pilot` (`exit 3`) | **< 2 ms** | Halts before fanning out remaining 495 items |

See [docs/hard-bugs.md](docs/hard-bugs.md) for the transport pooling and checkpoint tradeoffs.
