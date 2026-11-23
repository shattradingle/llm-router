"""Role-based LLM routing with deterministic validation and resumable bulk runs."""

from __future__ import annotations

from .bulk import BulkOptions, BulkRunner, run_bulk
from .config import Config, Provider, config_path, data_dir, load_config, usage_log_path
from .keys import ProviderStatus, provider_status
from .roles import CallResult, RoleCallError, call_role, estimate_cost_usd, parse_route
from .validators import ValidationResult, format_prompt, strip_fences, validate_reply

__version__ = "0.1.0"

__all__ = [
    "BulkOptions",
    "BulkRunner",
    "CallResult",
    "Config",
    "Provider",
    "ProviderStatus",
    "RoleCallError",
    "ValidationResult",
    "__version__",
    "call_role",
    "config_path",
    "data_dir",
    "estimate_cost_usd",
    "format_prompt",
    "load_config",
    "parse_route",
    "provider_status",
    "run_bulk",
    "strip_fences",
    "usage_log_path",
    "validate_reply",
]
