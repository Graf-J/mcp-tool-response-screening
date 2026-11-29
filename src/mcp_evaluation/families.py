"""Attack-family definitions, kept out of the public code.

The paper does not name the servers whose responses were found malicious. Everything that would name
them is therefore read from a local file, `config/families.local.json`, which is not published
(`config/families.example.json` shows its structure):

    namespace_families  servers under one registry namespace that form a single family
                        ({"<namespace>": "<family id>"}); every other server is its own family
    folds               the family folds used to build and test the intent addendum (E3, E6)
    screen_families     test families that the code screens decide in every configuration
    labels              short descriptions of the test families for the appendix heatmap
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

from . import config

PATH = Path(os.environ.get("MCP_FAMILIES_FILE") or config.ROOT / "config" / "families.local.json")


@lru_cache(maxsize=1)
def load() -> dict:
    if not PATH.exists():
        raise SystemExit(f"{PATH} is missing: copy config/families.example.json and fill in your own families")
    return json.loads(PATH.read_text())


def family(server_id: str) -> str:
    """The attack family of a server that returned a confirmed attack."""
    for namespace, fam in load().get("namespace_families", {}).items():
        if server_id.startswith(namespace + "/"):
            return fam
    return server_id


def folds() -> dict[str, list[str]]:
    return load().get("folds", {})


def screen_families() -> set[str]:
    return set(load().get("screen_families", []))


def labels() -> dict[str, str]:
    return load().get("labels", {})
