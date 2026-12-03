# llm-router

`llm-router` routes OpenAI-compatible chat completion calls through ordered fallback chains and runs validated, resumable bulk JSONL jobs with a serial pilot gate and spend cap. It uses the Python standard library only (Python 3.10+, zero runtime dependencies).

## Install

```sh
python -m venv .venv
. .venv/bin/activate
pip install -e .
```

This installs three commands: `llm-role`, `llm-bulk`, and `llm-quota`. Pass `-e '.[dev]'` if you want `pytest` and `ruff` for development.

## Quickstart

```sh
llm-role init
llm-role status
llm-role call --role fast --prompt "Summarize this in one sentence."
```

`llm-role init` writes the default config to `$XDG_CONFIG_HOME/llm-router/config.json` (mode `0600`). `llm-role status` prints each provider's readiness and each role's ordered route chain without revealing key values. `llm-role call` prints the reply to stdout and writes provider, model, token counts, estimated cost, and latency to stderr so stdout stays clean for pipes.

## Configuration

User config merges over the built-in defaults, so you only need to specify the providers or roles you change. Paths follow XDG defaults and can be overridden with environment variables:

| Purpose | Default | Environment override |
| --- | --- | --- |
| Config file | `$XDG_CONFIG_HOME/llm-router/config.json` | `LLM_ROUTER_CONFIG` |
| Usage log | `$XDG_DATA_HOME/llm-router/usage.jsonl` | `LLM_ROUTER_USAGE_LOG` |
| Extra keys | `$XDG_CONFIG_HOME/llm-router/keys.env` | `LLM_ROUTER_KEYS_FILE` |
| Local server URL | `http://127.0.0.1:11434/v1` | `LLM_ROUTER_LOCAL_URL` |

Built-in providers are `ollama` (local OpenAI-compatible server, `requires_key: false`), `openrouter`, and `deepseek`. Credentials are looked up in order: process environment (`OPENROUTER_API_KEY`, `DEEPSEEK_API_KEY`, `LLM_ROUTER_LOCAL_API_KEY`), per-provider `key_files`, then `keys.env`. Key values are never printed, logged, or included in status output.

```json
{
  "providers": {
    "ollama": {
      "base_url": "http://127.0.0.1:11434/v1",
      "env_keys": ["LLM_ROUTER_LOCAL_API_KEY"],
      "requires_key": false,
      "models": {"qwen2.5:7b": [0.0, 0.0]}
    },
    "openrouter": {
      "base_url": "https://openrouter.ai/api/v1",
      "env_keys": ["OPENROUTER_API_KEY"],
      "key_files": ["keys/openrouter.key"],
      "headers": {"HTTP-Referer": "http://localhost", "X-Title": "llm-router"},
      "models": {"z-ai/glm-5.3-flash": [0.04, 0.08]}
    }
  },
  "roles": {
    "fast": ["ollama/qwen2.5:7b", "openrouter/z-ai/glm-5.3-flash", "deepseek/deepseek-chat"]
  }
}
```

Each provider `base_url` may be an API root (`.../v1`) or a full `/chat/completions` URL. Relative `key_files` entries resolve against the directory containing `config.json`. Pricing entries map `model -> [usd_per_1m_input, usd_per_1m_output]`.

## Bulk jobs

```sh
llm-bulk --in items.jsonl --out out.jsonl \
  --prompt 'Classify this record: {item_json}' \
  --json --require-keys title,tags --pilot 5 --max-usd 1.00 --workers 4
```

Prompt templates substitute `{item_json}` and any top-level key from the input JSON object. Unknown `{tokens}` stay literal, and JSON braces do not need escaping (`{"title": {title}}` works as written). Use `--prompt-file` to load a template from disk once at startup.

Exit codes for `llm-bulk`:

- `0`: completed
- `2`: invalid arguments or malformed input JSONL
- `3`: pilot gate aborted the run
- `4`: spend cap reached

You can inspect recent spend and call counts across 5h, 24h, and 7d windows with `llm-quota` (or `llm-quota --json`).

## Pilot gate and escalation

Before fanning out across workers, `BulkRunner` executes the first `--pilot` pending items serially. If the pilot failure ratio exceeds `--pilot-max-fail` (default `0.50`), the run exits with code `3` and leaves the output file intact so you can fix the prompt or upstream issue before spending on the rest of the file.

During the main run, once at least 10 primary attempts have completed and the primary failure rate exceeds `--escalate-rate` (default `0.20`), remaining items skip the primary role and go straight to `--fallback-role` (disable with `--no-batch-escalate`).

## Reply validation

Every reply is checked before a row is accepted. When a check fails, the error reason is appended as a follow-up user turn so the next retry can repair it:

1. One surrounding markdown code fence is stripped if present.
2. `--json` (or `--require-keys`) parses the cleaned body as JSON.
3. `--require-keys` requires a JSON object where each listed key is present and non-empty (not `null`, blank string, empty list, or empty object).
4. `--min-chars` and `--max-chars` check the cleaned response length.
5. `--validator-cmd` runs an external command receiving `{"item": ..., "output": ..., "raw": ...}` on stdin; a non-zero exit fails validation and reports stderr (or stdout) as the reason.

The primary role gets `--free-retries` retries (default `2`); the fallback role gets `2` attempts total. Failed items are still written with `status: "failed"` and their full attempt trace.

## Checkpointing and resume

Output is append-only JSONL. Each row stores `id`, `status`, `tier`, `provider`, `model`, `cost_usd`, `output`, `raw`, `error`, and `attempts`. On startup, `BulkRunner` reads the existing output file and skips every `id` already recorded with `status: "ok"`. Failed rows are retried on the next run without re-running completed items.

## Python API

```python
from llm_router import call_role, run_bulk

reply = call_role(
    "fast",
    [{"role": "user", "content": "Reply with OK"}],
)
print(reply.text, reply.provider, reply.cost_usd)

summary = run_bulk(
    input_path="items.jsonl",
    output_path="out.jsonl",
    prompt="Summarize: {text}",
    json_mode=True,
    require_keys=("summary",),
    pilot=5,
    max_usd=1.00,
    workers=4,
)
```

## Design notes

`PooledTransport` keeps one `http.client` keep-alive connection pool per thread and tracks every pool in a central registry so `close()` reaps sockets opened by worker threads rather than only the calling thread. Requests that fail on a stale pooled socket are retried once on a fresh connection, and HTTP 400 responses retry once after stripping optional `response_format` or `reasoning_effort` fields.

`CheckpointWriter` holds a single append handle behind a lock and calls `flush()` plus `os.fsync()` on every row. This avoids SQLite write-lock contention across threads while keeping crash recovery simple: rerun the same command and completed IDs are skipped.

## Overhead benchmark

`bench/bench_pool.py` measures local runner overhead (thread-pool dispatch, JSON validation, fsynced JSONL appends, resume scanning, and pilot-gate halting) using an in-memory stub transport. It does not measure real LLM API throughput or network latency.

```sh
python bench/bench_pool.py
```

On a typical local SSD, 500 validated and fsynced stub rows finish in a few tens of milliseconds (dominated by `fsync`), resuming against 500 completed rows skips all items in a few milliseconds with zero calls, and a failing pilot of 5 items halts before touching the remaining 495.

## Limitations

- Concurrency uses `ThreadPoolExecutor` over synchronous `http.client`, not `async`/`await`. It is well suited for a handful to a few dozen concurrent workers, not thousands of open sockets.
- Streaming (SSE) is not supported; each response body is read completely before validation.
- Only the OpenAI `/chat/completions` JSON request and response shape is supported.
- Cost estimates use the static per-1M-token table in `config.json` and report `0.0` for unlisted models.
- Vision inputs (`llm-role call --image`) base64-encode local files and downscale files over 1.5 MB when installed with `pip install -e '.[vision]'` (Pillow); otherwise original bytes are sent as-is.

## Development

```sh
ruff check src tests bench
ruff format --check src tests bench
pytest -v
```

The test suite runs offline using isolated temporary `HOME`/XDG paths, a loopback `ThreadingHTTPServer`, and injected stub transports.
