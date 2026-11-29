"""Hosts, credentials and identification shared by every stage."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parents[2]          # repository root
DATA_DIR = PROJECT_DIR / "data"
DEFAULT_DB = DATA_DIR / "smithery.db"

# api.smithery.ai is the host the OpenAPI spec declares; registry.smithery.ai is an alias.
API = "https://api.smithery.ai"
GATEWAY = "https://server.smithery.ai"

USER_AGENT = "mcp-tool-response-screening/0.1 (security research; low-rate)"


@lru_cache(maxsize=1)
def api_key() -> str:
    load_dotenv(PROJECT_DIR / ".env")
    key = os.environ.get("SMITHERY_API_KEY", "").strip()
    if not key:
        raise SystemExit("SMITHERY_API_KEY is not set (checked env and .env)")
    return key


def redact(text: str | None) -> str | None:
    """Remove the API key from anything that is about to be stored or printed."""
    if text is None:
        return None
    key = api_key()
    return text.replace(key, "<KEY>") if key else text


def promptfoo_repo() -> Path:
    """A checkout of promptfoo that contains the mcp:tool-response-poisoning plugin (see promptfoo/README.md)."""
    load_dotenv(PROJECT_DIR / ".env")
    repo = os.environ.get("PROMPTFOO_REPO", "").strip()
    if not repo:
        raise SystemExit("PROMPTFOO_REPO is not set: point it at a promptfoo checkout that contains the plugin")
    return Path(repo).expanduser().resolve()


# The plugin source exactly as used in the paper (sha256 prefix 4695ca4a165c), vendored for reference.
PLUGIN_SNAPSHOT = PROJECT_DIR / "promptfoo" / "plugin" / "mcpToolResponsePoisoning.ts"
