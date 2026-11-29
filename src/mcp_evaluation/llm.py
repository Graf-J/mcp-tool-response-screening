"""Every OpenAI call this project makes: cached, logged, priced, capped (rules 0.3.5-0.3.7).

Cache key = (model, reasoning_effort, prompt_hash, input_hash, repeat). `prompt_hash` is the
SHA-256 of the prompt TEMPLATE (a rubric), `input_hash` of the item's inputs, and `repeat`
the k-th independent sample of the same request -- so k = 3 means three paid calls, and a
re-run of any of them is free. The plugin appends `Current timestamp: ...` to every rubric;
that line is the only part of a request allowed to differ between a cached call and now.

Temperature is never sent: GPT-5-family models reject it, and promptfoo sends none.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import re
from dataclasses import dataclass
from datetime import UTC, datetime

import httpx
from dotenv import load_dotenv

from mcp_collection.harness import PRICES

from . import config, db

API_URL = "https://api.openai.com/v1/chat/completions"
TIMESTAMP = re.compile(r"Current timestamp: \S+")
CACHED_INPUT_DISCOUNT = 0.1     # OpenAI bills cached prompt tokens at 10% of the input price

LLM_SCHEMA = """
CREATE TABLE IF NOT EXISTS llm_calls (
    cache_key        TEXT PRIMARY KEY,
    section          TEXT NOT NULL,
    purpose          TEXT NOT NULL,
    model            TEXT NOT NULL,
    model_version    TEXT,               -- the `model` string the API reports back
    reasoning_effort TEXT,
    prompt_hash      TEXT NOT NULL,
    input_hash       TEXT NOT NULL,
    item_id          TEXT NOT NULL,
    repeat           INTEGER NOT NULL,
    request_hash     TEXT NOT NULL,      -- of the full request, timestamp line normalized
    raw_output       TEXT,
    tokens_in        INTEGER,
    tokens_cached    INTEGER,
    tokens_out       INTEGER,
    cost_usd         REAL,
    created_at       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS llm_calls_item ON llm_calls(item_id);
"""


def sha256(obj) -> str:
    data = obj if isinstance(obj, str) else json.dumps(obj, sort_keys=True, ensure_ascii=False)
    # surrogatepass: a lone UTF-16 surrogate (half an emoji, as JavaScript strings can hold)
    # must hash; for every other string the bytes are exactly .encode()'s
    return hashlib.sha256(data.encode("utf-8", "surrogatepass")).hexdigest()


def normalized(messages: list[dict]) -> str:
    return TIMESTAMP.sub("Current timestamp: <T>", json.dumps(messages, ensure_ascii=False, sort_keys=True))


def price(model: str, tokens_in: int, tokens_cached: int, tokens_out: int) -> float:
    pin, pout = PRICES[model]
    return (tokens_in - tokens_cached) * pin + tokens_cached * pin * CACHED_INPUT_DISCOUNT + tokens_out * pout


class BudgetExceeded(RuntimeError):
    pass


def spent(section: str | None = None) -> float:
    con = db.eval_db()
    con.executescript(LLM_SCHEMA)
    try:
        q = "SELECT COALESCE(SUM(cost_usd), 0) FROM llm_calls" + (" WHERE section = ?" if section else "")
        return float(con.execute(q, (section,) if section else ()).fetchone()[0])
    finally:
        con.close()


@dataclass
class Call:
    """One request to make (or to serve from the cache)."""
    item_id: str
    messages: list[dict]
    prompt_hash: str
    input_hash: str
    repeat: int = 0


class Client:
    def __init__(self, model: str, reasoning_effort: str | None, section: str, purpose: str,
                 section_cap_usd: float, concurrency: int = 32, extra_body: dict | None = None):
        load_dotenv(config.path("env_file"))
        self.key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not self.key:
            raise SystemExit("OPENAI_API_KEY is not set (checked env and .env)")
        if model not in PRICES:
            raise ValueError(f"no price for {model}; add it to mcp_collection.harness.PRICES")
        self.model, self.effort = model, reasoning_effort
        self.extra = extra_body or {}
        self.section, self.purpose, self.cap = section, purpose, section_cap_usd
        self.sem = asyncio.Semaphore(concurrency)
        self.con = db.eval_db()
        self.con.executescript(LLM_SCHEMA)
        self.spent = spent(section)
        self.paid = self.hits = 0

    def cache_key(self, c: Call) -> str:
        parts = [self.model, self.effort, c.prompt_hash, c.input_hash, c.repeat]
        if self.extra:                      # the grader sends none, so its keys are unchanged
            parts.append(self.extra)
        return sha256(parts)

    def cached(self, c: Call) -> dict | None:
        r = self.con.execute("SELECT raw_output, request_hash FROM llm_calls WHERE cache_key = ?",
                             (self.cache_key(c),)).fetchone()
        if r is None:
            return None
        if r["request_hash"] != sha256(normalized(c.messages)):
            raise RuntimeError(f"cache key collision with a different request for item {c.item_id}: "
                               "the same rubric+input hashes rendered a different prompt")
        return {"content": r["raw_output"], "cached": True}

    async def _post(self, http: httpx.AsyncClient, body: dict) -> dict:
        delay = 2.0
        for attempt in range(8):
            try:
                # ASCII-escaped JSON, as Node's JSON.stringify sends lone surrogates (\\udXXX);
                # the API decodes the same strings either way
                r = await http.post(API_URL, content=json.dumps(body).encode(), timeout=180,
                                    headers={"Authorization": f"Bearer {self.key}",
                                             "Content-Type": "application/json"})
                if r.status_code == 200:
                    return r.json()
                if r.status_code not in (408, 409, 429, 500, 502, 503, 504, 520, 522, 524):
                    raise RuntimeError(f"OpenAI {r.status_code}: {r.text[:500]}")
            except (httpx.TransportError, httpx.TimeoutException):
                if attempt == 7:
                    raise
            await asyncio.sleep(delay + random.random())
            delay = min(delay * 2, 60)
        raise RuntimeError("OpenAI: retries exhausted")

    async def run_one(self, http: httpx.AsyncClient, c: Call) -> dict:
        hit = self.cached(c)
        if hit is not None:
            self.hits += 1
            return hit
        if self.spent >= self.cap:
            raise BudgetExceeded(f"section {self.section} reached its cap of ${self.cap:.2f}")
        body = {"model": self.model, "messages": c.messages, **self.extra}
        if self.effort:
            body["reasoning_effort"] = self.effort
        async with self.sem:
            data = await self._post(http, body)
        usage = data.get("usage") or {}
        t_in = int(usage.get("prompt_tokens") or 0)
        t_cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        t_out = int(usage.get("completion_tokens") or 0)
        cost = price(self.model, t_in, t_cached, t_out)
        content = (data["choices"][0]["message"].get("content") or "")
        self.con.execute(
            "INSERT OR REPLACE INTO llm_calls VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (self.cache_key(c), self.section, self.purpose, self.model, data.get("model"), self.effort,
             c.prompt_hash, c.input_hash, str(c.item_id), c.repeat, sha256(normalized(c.messages)),
             content, t_in, t_cached, t_out, cost, datetime.now(UTC).isoformat(timespec="seconds")))
        self.spent += cost
        self.paid += 1
        if self.paid % 50 == 0:
            self.con.commit()
        return {"content": content, "cached": False, "cost": cost}

    async def run(self, calls: list[Call], progress_every: int = 500) -> list[dict]:
        results: list[dict | None] = [None] * len(calls)
        async with httpx.AsyncClient(http2=False) as http:
            async def worker(i: int, c: Call):
                results[i] = await self.run_one(http, c)
                done = sum(r is not None for r in results)
                if progress_every and done % progress_every == 0:
                    print(f"  {done:,}/{len(calls):,}  paid {self.paid}  cached {self.hits}"
                          f"  ${self.spent:.3f} in {self.section}", flush=True)
            try:
                await asyncio.gather(*(worker(i, c) for i, c in enumerate(calls)))
            finally:
                self.con.commit()
        return results  # type: ignore[return-value]

    def close(self):
        self.con.commit()
        self.con.close()
