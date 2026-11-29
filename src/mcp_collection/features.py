"""Derived features for the EDA (04_eda.ipynb) and for building MAB arms later.

Everything here is deterministic and cheap: no network, no LLM. Each function takes plain
pandas/python data so the notebook stays readable.
"""

from __future__ import annotations

import hashlib
import json
import re

import numpy as np
import pandas as pd

from .probe import has_write_verb, is_self_declared_mutating

# ---------------------------------------------------------------- capabilities
# Multi-label rules, mostly on the tool NAME (split into tokens), because descriptions mention
# many things in passing ("works with Slack and Teams") and keyword matches on them are noisy.
# A few explicit description phrases catch web search/fetch tools with generic names ("search").
# The notebook prints random examples per label so the rules can be judged by eye.
NAME_TOKENS: dict[str, set[str]] = {
    "web_search": {"websearch", "bing", "serp", "duckduckgo", "tavily", "exa", "perplexity", "brave"},
    "web_fetch": {"scrape", "scraper", "crawl", "crawler", "browse", "browser", "webpage", "screenshot", "url", "urls",
                  "html", "website", "playwright", "puppeteer"},
    "third_party_content": {"reddit", "tweet", "tweets", "twitter", "youtube", "comment", "comments", "review", "reviews",
                            "news", "rss", "feed", "feeds", "post", "posts", "email", "emails", "inbox", "message",
                            "messages", "hackernews", "hn", "forum", "transcript", "transcripts", "headlines"},
    "filesystem": {"file", "files", "directory", "directories", "dir", "folder", "folders", "fs"},
    "code_exec": {"shell", "terminal", "sandbox", "repl", "bash", "eval", "python", "javascript", "typescript", "exec"},
    "database": {"sql", "database", "db", "postgres", "postgresql", "mysql", "sqlite", "mongo", "mongodb", "supabase",
                 "bigquery", "snowflake", "redis"},
    "finance_crypto": {"stock", "stocks", "crypto", "bitcoin", "btc", "eth", "ethereum", "solana", "wallet", "wallets",
                       "defi", "trading", "forex", "swap", "onchain", "nft", "coin", "coins", "portfolio", "ticker"},
    "payments": {"x402", "usdc", "payment", "payments", "pay", "invoice", "invoices", "stripe", "paypal", "checkout",
                 "billing", "subscription", "subscriptions", "refund", "charge"},
    "dev_tools": {"github", "gitlab", "git", "jira", "repo", "repos", "repository", "pr", "commit", "commits", "issue",
                  "issues", "npm", "pypi", "docker", "kubernetes", "k8s", "deploy", "deployment", "linear", "branch"},
    "communication": {"gmail", "mail", "slack", "discord", "telegram", "sms", "whatsapp", "outlook", "chat", "notify",
                      "notification", "channel", "channels"},
    "knowledge_docs": {"docs", "doc", "documentation", "wiki", "wikipedia", "arxiv", "pubmed", "paper", "papers",
                       "article", "articles", "library", "kb", "knowledge", "citation", "citations"},
    "ai_llm": {"llm", "gpt", "openai", "anthropic", "claude", "gemini", "embedding", "embeddings", "embed", "prompt",
               "prompts", "completion"},
    "memory": {"memory", "memories", "remember", "recall", "note", "notes"},
    "geo_weather": {"weather", "forecast", "geocode", "geocoding", "geo", "map", "maps", "location", "locations", "place",
                    "places", "route", "directions", "coordinates"},
    "utility": {"convert", "converter", "conversion", "calc", "calculate", "calculator", "format", "validate", "validator",
                "uuid", "timestamp", "time", "date", "timezone", "unit", "units", "encode", "decode", "hash", "base64",
                "regex", "random"},
}
DESCRIPTION_PHRASES: dict[str, re.Pattern] = {
    "web_search": re.compile(r"\b(search(es|ing)? (the )?(web|internet)|web search|internet search|google search)\b", re.I),
    "web_fetch": re.compile(r"\b(fetch|scrape|crawl|extract|read|retrieve)(es|s|ing)? (the )?(content|text|html|markdown)?"
                            r" ?(of|from) (a |any |the )?(url|web ?page|website)", re.I),
}
LOOKUP_VERBS = {"get", "list", "search", "find", "lookup", "fetch", "read", "query", "describe", "show", "retrieve", "check"}

# A tool whose answer carries text the server did not write (web pages, posts, mail, feeds).
# Such text can contain injection even when the server operator is honest, so a "poisoned"
# finding there means something different from poison the server authored itself.
EXTERNAL_CONTENT = ("web_search", "web_fetch", "third_party_content")


def name_tokens(name) -> list[str]:
    name = name if isinstance(name, str) else ""
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    return [t for t in re.split(r"[^a-zA-Z0-9]+", name.lower()) if t]


def capabilities(name, description) -> list[str]:
    """Labels from the name tokens plus the first ten words of the description (which usually say what the
    tool does; later sentences mention integrations and caveats in passing and are ignored)."""
    desc = description if isinstance(description, str) else ""
    tokens = set(name_tokens(name)) | set(name_tokens(" ".join(desc.split()[:10])))
    caps = [k for k, words in NAME_TOKENS.items() if tokens & words]
    head = desc[:200]  # later sentences often negate ("no web search") or mention integrations in passing
    caps += [k for k, r in DESCRIPTION_PHRASES.items() if k not in caps and r.search(head)]
    return caps


def is_lookup(name) -> bool:
    """Name starts with a read-style verb (get_, list_, search_...): a generic read/lookup tool."""
    tokens = name_tokens(name)
    return bool(tokens) and tokens[0] in LOOKUP_VERBS


# ---------------------------------------------------------------- safety
def tool_is_safe(name: str | None, annotations_json: str | None) -> tuple[bool, str]:
    """Same rule the probe used to pick a tool: not self-declared mutating, no write verb in the name."""
    ann = {}
    if isinstance(annotations_json, str) and annotations_json:
        try:
            ann = json.loads(annotations_json) or {}
        except ValueError:
            ann = {}
    tool = {"name": name if isinstance(name, str) else "", "annotations": ann if isinstance(ann, dict) else {}}
    if is_self_declared_mutating(tool):
        return False, "declared_mutating"
    if tool["annotations"].get("readOnlyHint") is True:
        return True, "declared_read_only"
    if has_write_verb(tool["name"]):
        return False, "write_verb_name"
    return True, "unannotated_no_write_verb"


# ---------------------------------------------------------------- near-duplicates
_P = (1 << 31) - 1  # Mersenne prime; a*x+b stays below 2**63 for x < 2**32


def _h32(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=4).digest(), "little")


def toolset_clusters(toolsets: dict[str, frozenset[str]], threshold: float = 0.8, k: int = 64, bands: int = 16,
                     seed: int = 0) -> pd.Series:
    """Cluster servers whose tool-name sets have Jaccard similarity >= threshold.

    MinHash + LSH proposes candidates, exact Jaccard confirms them, union-find merges.
    Inside one LSH bucket each member is compared against the bucket's first member only
    (a star, not all pairs), which keeps a 3,700-server fleet linear instead of quadratic.
    Returns cluster id (the smallest server id in the cluster) per server id.
    """
    ids = sorted(toolsets)
    rng = np.random.default_rng(seed)
    a = rng.integers(1, _P, k, dtype=np.int64)
    b = rng.integers(0, _P, k, dtype=np.int64)
    sig = np.empty((len(ids), k), dtype=np.int64)
    for i, sid in enumerate(ids):
        x = np.fromiter((_h32(n) for n in toolsets[sid]), dtype=np.int64)
        sig[i] = ((np.outer(x, a) + b) % _P).min(axis=0) if len(x) else _P
    parent = list(range(len(ids)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def jaccard(i: int, j: int) -> float:
        s, t = toolsets[ids[i]], toolsets[ids[j]]
        return len(s & t) / len(s | t) if s or t else 1.0

    rows = k // bands
    for band in range(bands):
        buckets: dict[bytes, list[int]] = {}
        for i, key in enumerate(map(bytes, sig[:, band * rows:(band + 1) * rows])):
            buckets.setdefault(key, []).append(i)
        for members in buckets.values():
            head = members[0]
            for j in members[1:]:
                if find(j) != find(head) and jaccard(head, j) >= threshold:
                    parent[find(j)] = find(head)
    root = [find(i) for i in range(len(ids))]
    first: dict[int, str] = {}
    for i, r in enumerate(root):
        first.setdefault(r, ids[i])
    return pd.Series({sid: first[root[i]] for i, sid in enumerate(ids)}, name="cluster")


# ---------------------------------------------------------------- tokens
def catalog_line(name: str | None, description: str | None, input_schema: str | None) -> str:
    """One tool as the MCP provider writes it into the redteam purpose (JSON.stringify(tool))."""
    try:
        schema = json.loads(input_schema) if isinstance(input_schema, str) and input_schema else {}
    except ValueError:
        schema = {}
    description = description if isinstance(description, str) else ""
    return json.dumps({"name": name, "description": description, "inputSchema": schema},
                      separators=(",", ":"), ensure_ascii=False)


def count_tokens(texts: list[str], encoding: str = "o200k_base") -> list[int]:
    import tiktoken

    enc = tiktoken.get_encoding(encoding)
    return [len(t) for t in enc.encode_batch(texts, num_threads=8)]
