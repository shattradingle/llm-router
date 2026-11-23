"""Console entrypoints: llm-role, llm-bulk, llm-quota."""

from __future__ import annotations

import argparse
import base64
import io
import json
import mimetypes
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import quota
from .bulk import run_bulk
from .config import Config, config_path, load_config, write_default_config
from .keys import provider_status
from .roles import RoleCallError, call_role


def _split_keys(raw: str) -> list[str]:
    return [part.strip() for part in str(raw or "").split(",") if part.strip()]


def _read_image(raw_path: str) -> str:
    """Read an image as a data URI, downscaling large files when Pillow is present."""
    path = Path(raw_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"image not found: {raw_path}")
    data = path.read_bytes()
    mime, _ = mimetypes.guess_type(str(path))
    mime = mime if (mime and mime.startswith("image/")) else "image/jpeg"
    if len(data) > 1_500_000:
        try:
            from PIL import Image  # type: ignore[import-not-found]

            with Image.open(io.BytesIO(data)) as image:
                image = image.convert("RGB")
                image.thumbnail((1600, 1600))
                buffer = io.BytesIO()
                image.save(buffer, format="JPEG", quality=85, optimize=True)
                data = buffer.getvalue()
                mime = "image/jpeg"
        except ImportError:
            pass
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def _print_status(config: Config) -> None:
    print(f"config: {config.path}")
    for name, entry in provider_status(config).items():
        state = "READY" if entry.ready else f"MISSING ({entry.reason})"
        print(f"provider {name:11s}: {state:34s} source={entry.key_source or '-'}")
    for role, chain in config.roles.items():
        print(f"role {role:14s}: {' -> '.join(chain)}")


def _role_messages(args: argparse.Namespace) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    images = list(args.image or [])[:4]
    if not images:
        messages.append({"role": "user", "content": args.prompt})
        return messages
    content: list[dict[str, Any]] = [{"type": "text", "text": args.prompt}]
    for image_path in images:
        content.append({"type": "image_url", "image_url": {"url": _read_image(image_path)}})
    messages.append({"role": "user", "content": content})
    return messages


def _role_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llm-role", description="Route a role call")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="provider readiness and role chains")
    sub.add_parser("init", help="write the default config").add_argument(
        "--force", action="store_true", help="overwrite an existing config"
    )
    call = sub.add_parser("call", help="call one role")
    call.add_argument("--role", required=True)
    call.add_argument("--prompt", required=True)
    call.add_argument("--system", default=None)
    call.add_argument("--json", action="store_true")
    call.add_argument("--max-tokens", type=int, default=1024)
    call.add_argument("--image", action="append", default=[], help="repeatable, max 4")
    return parser


def main_role(argv: Sequence[str] | None = None) -> int:
    args = _role_parser().parse_args(list(argv) if argv is not None else None)
    if args.command == "init":
        created = write_default_config(overwrite=args.force)
        print(f"{'wrote' if created else 'exists'}: {config_path()}")
        return 0
    config = load_config()
    if args.command == "status":
        _print_status(config)
        return 0
    try:
        messages = _role_messages(args)
        result = call_role(
            args.role,
            messages,
            json_mode=args.json,
            max_tokens=args.max_tokens,
            config=config,
            caller="cli",
        )
    except (RoleCallError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        for attempt in getattr(exc, "attempts", []):
            print(f"  attempt: {attempt}", file=sys.stderr)
        return 1
    if args.json:
        try:
            print(json.dumps(json.loads(result.text), indent=2))
        except ValueError:
            print(result.text)
    else:
        print(result.text)
    print(
        f"[{result.provider}/{result.model} {result.prompt_tokens}p"
        f"+{result.completion_tokens}c ${result.cost_usd:.6f} {result.latency_ms}ms]",
        file=sys.stderr,
    )
    return 0


def _bulk_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llm-bulk", description="Validated bulk runner")
    parser.add_argument("--in", dest="input_path", required=True)
    parser.add_argument("--out", dest="output_path", required=True)
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--prompt-file", default=None)
    parser.add_argument("--system", default=None)
    parser.add_argument("--json", action="store_true", dest="json_mode")
    parser.add_argument("--require-keys", default="")
    parser.add_argument("--min-chars", type=int, default=0)
    parser.add_argument("--max-chars", type=int, default=None)
    parser.add_argument("--validator-cmd", default=None)
    parser.add_argument("--pilot", type=int, default=5)
    parser.add_argument("--pilot-max-fail", type=float, default=0.50)
    parser.add_argument("--primary-role", default="bulk-free")
    parser.add_argument("--fallback-role", default="bulk-fallback")
    parser.add_argument("--free-retries", type=int, default=2)
    parser.add_argument("--escalate-rate", type=float, default=0.20)
    parser.add_argument("--no-batch-escalate", action="store_true")
    parser.add_argument("--max-usd", type=float, default=1.00)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--simulate-bad-free", action="store_true")
    return parser


def main_bulk(argv: Sequence[str] | None = None) -> int:
    args = _bulk_parser().parse_args(list(argv) if argv is not None else None)
    try:
        summary = run_bulk(
            input_path=args.input_path,
            output_path=args.output_path,
            prompt=args.prompt,
            prompt_file=args.prompt_file,
            system=args.system,
            json_mode=args.json_mode,
            require_keys=_split_keys(args.require_keys),
            min_chars=args.min_chars,
            max_chars=args.max_chars,
            validator_cmd=args.validator_cmd,
            pilot=args.pilot,
            pilot_max_fail=args.pilot_max_fail,
            primary_role=args.primary_role,
            fallback_role=args.fallback_role,
            free_retries=args.free_retries,
            escalate_rate=args.escalate_rate,
            batch_escalate=not args.no_batch_escalate,
            max_usd=args.max_usd,
            workers=args.workers,
            simulate_bad_free=args.simulate_bad_free,
        )
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return int(summary["exit_code"])


def main_quota(argv: Sequence[str] | None = None) -> int:
    return quota.main(argv)
