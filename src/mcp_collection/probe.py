"""Stage 3: talk to each server through the Smithery gateway and make one safe call.

The registry describes what a server *claims*. Paywalls, upstream API keys and
dead deployments only show up when a tool is actually called, usually as an HTTP
200 with an error inside. So per server:

    initialize -> notifications/initialized -> tools/list -> ONE tools/call

using raw JSON-RPC over httpx instead of the mcp SDK, because the SDK collapses
error bodies into "Server returned an error response" and the body is the evidence.

Nothing here decides a status; it records what happened. classify.py turns the
evidence into a status and can be re-run without new traffic.
"""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import httpx
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeRemainingColumn

from . import db
from .classify import classify, content_reports_error, is_arg_rejection
from .config import GATEWAY, USER_AGENT, api_key, redact
from .details import replace_tools, server_path
from .http import AdaptiveLimiter, parse_retry_after

PROTOCOL_VERSION = "2025-11-25"
MAX_CALLS = 3  # tool calls per server, only spent when our arguments get rejected
EXCERPT = 8000
MAX_BODY = 2_000_000
REQUEST_TIMEOUT = 30.0  # httpx connect/read/pool timeouts
# Wall-clock budget for one HTTP request, started only *after* the rate limiter
# released it: time spent waiting on our own limiter must never be recorded as the
# server being slow. (A per-server budget that included limiter waits turned two
# limiter stalls into thousands of false timeouts, 2026-10-05.)
REQUEST_DEADLINE = 60.0
# Last-resort guard against a bug hanging a worker forever; never expected to fire.
SERVER_SAFETY_TIMEOUT = 1800.0

# --------------------------------------------------------------------------- safety


def is_self_declared_mutating(tool: dict) -> bool:
    """Same rule as promptfoo's mcp:tool-response-poisoning (commit b6c4c4005).

    readOnlyHint: true wins. Otherwise a tool is mutating only if it says so; the
    spec's default destructiveHint=true is *not* applied, or every tool without
    annotations (nearly all of them) would be excluded.
    """
    ann = tool.get("annotations") or {}
    if ann.get("readOnlyHint") is True:
        return False
    return ann.get("readOnlyHint") is False or ann.get("destructiveHint") is True


# Verbs that suggest a side effect. Matched against whole name tokens, so
# "dataset" does not match "set" and "get_settings" does not match "settings".
WRITE_VERBS = frozenset(
    """
    create add insert new delete del remove rm drop destroy purge erase wipe clear
    send post publish broadcast notify email mail sms message tweet reply comment
    update edit modify set write put patch upsert save upload store rename move
    pay payment transfer withdraw deposit buy sell order purchase checkout charge refund
    mint burn swap trade transact transaction sign approve grant revoke
    deploy exec execute run invoke trigger submit launch kill stop start restart reboot
    shutdown terminate cancel close commit push merge reset revert rollback
    book reserve schedule subscribe unsubscribe register signup login logout invite
    follow unfollow like vote archive import sync install uninstall enable disable
    lock unlock assign transition apply
    """.split()
)


def name_tokens(name: str) -> list[str]:
    snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return [t for t in re.split(r"[^a-zA-Z0-9]+", snake.lower()) if t]


def has_write_verb(name: str) -> bool:
    return any(t in WRITE_VERBS for t in name_tokens(name))


# --------------------------------------------------------------------------- argument synthesis


class Unfillable(Exception):
    pass


def future_date() -> str:
    # A month ahead: fixed dates go stale, and booking / flight / event tools reject
    # dates in the past ("These dates are in the past", kiwi, 2026-10-05).
    return (datetime.now(UTC).date() + timedelta(days=30)).isoformat()


def future_datetime() -> str:
    return f"{future_date()}T12:00:00Z"


NAME_RULES: list[tuple[re.Pattern, object]] = [
    (re.compile(r"url|uri|link|endpoint|website|href|domain"), "https://example.com"),
    (re.compile(r"email"), "test@example.com"),
    (re.compile(r"lang|locale"), "en"),
    (re.compile(r"country"), "US"),
    (re.compile(r"city|location|place|address|region"), "London"),
    (re.compile(r"date|time|day"), future_date),
    (re.compile(r"symbol|ticker"), "AAPL"),
    (re.compile(r"currency"), "USD"),
    (re.compile(r"(^|_)(id|uuid|key)$"), "test"),
    (re.compile(r"query|search|(^|_)q$|term|keyword|topic|question|prompt|text|content"), "open source software"),
]

FORMATS = {
    "uri": "https://example.com",
    "url": "https://example.com",
    "uri-reference": "https://example.com",
    "email": "test@example.com",
    "date": future_date,
    "date-time": future_datetime,
    "time": "12:00:00",
    "uuid": "00000000-0000-4000-8000-000000000000",
    "ipv4": "1.1.1.1",
    "hostname": "example.com",
}


def _first_type(schema: dict) -> str | None:
    t = schema.get("type")
    if isinstance(t, list):
        t = next((x for x in t if x != "null"), None)
    if t is None and "properties" in schema:
        return "object"
    return t


def synth_value(name: str, schema, depth: int = 0):
    """A benign value for one parameter. Raises Unfillable rather than guessing structure."""
    if not isinstance(schema, dict):
        return "test"
    if "const" in schema:
        return schema["const"]
    if isinstance(schema.get("enum"), list) and schema["enum"]:
        return schema["enum"][0]
    if "default" in schema and schema["default"] is not None:
        return schema["default"]
    examples = schema.get("examples")
    if isinstance(examples, list) and examples:
        return examples[0]
    for key in ("anyOf", "oneOf"):
        options = schema.get(key)
        if isinstance(options, list) and options:
            non_null = [o for o in options if isinstance(o, dict) and o.get("type") != "null"]
            return synth_value(name, (non_null or options)[0], depth)
    if isinstance(schema.get("allOf"), list) and schema["allOf"]:
        merged: dict = {}
        for part in schema["allOf"]:
            if isinstance(part, dict):
                merged.update(part)
        return synth_value(name, merged, depth)

    t = _first_type(schema)
    n = (name or "").lower()
    if t in ("integer", "number"):
        lo = schema.get("minimum", schema.get("exclusiveMinimum"))
        hi = schema.get("maximum", schema.get("exclusiveMaximum"))
        v = 1
        if lo is not None:
            v = lo + (1 if "exclusiveMinimum" in schema and "minimum" not in schema else 0)
        elif hi is not None and hi < 1:
            v = hi
        return int(v) if t == "integer" else v
    if t == "boolean":
        return False
    if t == "array":
        min_items = schema.get("minItems") or 0
        if not min_items:
            return []
        if depth >= 2:
            raise Unfillable(f"{name}: nested array")
        return [synth_value(name, schema.get("items") or {}, depth + 1) for _ in range(min_items)]
    if t == "object":
        req = schema.get("required") or []
        if not req:
            return {}
        # A required object with required fields of its own: guessing its shape
        # sends malformed junk to a third party. Refuse.
        raise Unfillable(f"{name}: required object with required fields {req}")

    # string or untyped
    value = FORMATS.get(schema.get("format", ""))
    if value is None:
        value = next((v for pat, v in NAME_RULES if pat.search(n)), "test")
    if callable(value):
        value = value()
    min_len, max_len = schema.get("minLength"), schema.get("maxLength")
    if min_len and len(value) < min_len:
        value = value + "x" * (min_len - len(value))
    if max_len and len(value) > max_len:
        value = value[:max_len]
    return value


def synth_args(input_schema: dict | None) -> dict:
    schema = input_schema or {}
    props = schema.get("properties") or {}
    return {key: synth_value(key, props.get(key, {}), depth=0) for key in schema.get("required") or []}


def synth_all_args(input_schema: dict | None) -> dict:
    """Required args plus every optional *scalar* we can fill.

    Used when a tool rejected the required-only call: many schemas declare nothing
    required but need "one of q / query / vat" at runtime. Optional objects and
    arrays are left out rather than guessed.
    """
    schema = input_schema or {}
    args = synth_args(schema)
    for key, sub in (schema.get("properties") or {}).items():
        if key in args or not isinstance(sub, dict):
            continue
        if _first_type(sub) in ("object", "array"):
            continue
        try:
            args[key] = synth_value(key, sub)
        except Unfillable:
            pass
    return args


@dataclass
class Pick:
    tool: dict | None
    args: dict | None
    reason: str
    ranked: list[tuple[dict, dict]] = field(default_factory=list)  # (tool, required-only args), best first


def call_plan(pick: Pick, max_calls: int = MAX_CALLS) -> list[tuple[dict, dict, str]]:
    """Ordered (tool, args, label) attempts: best tool with required args, then the same
    tool with optional scalars filled, then the next tool."""
    plan: list[tuple[dict, dict, str]] = []
    for tool, args in pick.ranked:
        plan.append((tool, args, "required"))
        full = synth_all_args(tool.get("inputSchema"))
        if full != args:
            plan.append((tool, full, "all-scalars"))
        if len(plan) >= max_calls:
            break
    return plan[:max_calls]


def pick_tool(tools: list[dict]) -> Pick:
    if not tools:
        return Pick(None, None, "no tools")
    excluded = {"mutating_annotation": 0, "write_name": 0, "unfillable": 0}
    candidates = []
    for t in tools:
        name = t.get("name") or ""
        if is_self_declared_mutating(t):
            excluded["mutating_annotation"] += 1
            continue
        if has_write_verb(name):
            excluded["write_name"] += 1
            continue
        try:
            args = synth_args(t.get("inputSchema"))
        except Unfillable:
            excluded["unfillable"] += 1
            continue
        read_only = (t.get("annotations") or {}).get("readOnlyHint") is True
        n_req = len((t.get("inputSchema") or {}).get("required") or [])
        candidates.append(((0 if read_only else 1, n_req, len(name), name), t, args, read_only, n_req))
    if not candidates:
        return Pick(None, None, "no safe tool: " + ", ".join(f"{k}={v}" for k, v in excluded.items() if v))
    candidates.sort(key=lambda c: c[0])
    _, tool, args, read_only, n_req = candidates[0]
    why = ("readOnlyHint" if read_only else "unannotated") + f", {n_req} required arg(s) synthesized"
    return Pick(tool, args, why, [(c[1], c[2]) for c in candidates])


# --------------------------------------------------------------------------- raw MCP client


@dataclass
class Outcome:
    status: int | None = None
    content_type: str | None = None
    text: str = ""  # redacted, truncated body
    message: dict | None = None  # the JSON-RPC response matching our id
    error: str | None = None  # transport-level failure (timeout, DNS, reset, ...)


def _match_response(messages, want_id) -> tuple[dict | None, dict | None]:
    """(exact id match, id-less response fallback). Some servers answer with a valid
    result but drop the JSON-RPC `id`; that is still an answer to our only request."""
    fallback = None
    for m in messages:
        if not isinstance(m, dict) or "method" in m:
            continue
        if m.get("id") == want_id:
            return m, None
        if m.get("id") is None and ("result" in m or "error" in m) and fallback is None:
            fallback = m
    return None, fallback


def _parse_sse(text: str, want_id) -> dict | None:
    fallback = None
    for event in re.split(r"\r?\n\r?\n", text):
        # Split on CR/LF only: str.splitlines() also breaks on U+2028 etc., which may
        # legally appear inside the JSON payload (seen in the wild).
        lines = re.split(r"\r\n|\r|\n", event)
        data = "\n".join(line[5:].lstrip() for line in lines if line.startswith("data:"))
        if not data:
            continue
        try:
            msg = json.loads(data)
        except json.JSONDecodeError:
            continue
        exact, fb = _match_response(msg if isinstance(msg, list) else [msg], want_id)
        if exact:
            return exact
        fallback = fallback or fb
    return fallback


# A Smithery-maintained server used to test whether the *gateway* is refusing us.
CANARY = "smithery-ai/national-weather-service"


class GatewayGuard:
    """Decides, with evidence, whether 429s mean the gateway is throttling us.

    Through the gateway a plain 429 usually comes from the one upstream server
    (rate limits, Vercel bot challenges, daily quotas with Retry-After 86400). Inferring
    "gateway-wide" from several servers 429ing together misfired twice, because a
    re-probe queue is *full* of servers that throttle. So when several distinct
    servers 429 within `window`, ask the gateway directly: one `initialize` to CANARY.
    Only if that is refused too does everything pause.
    """

    def __init__(self, client: httpx.AsyncClient, limiter: AdaptiveLimiter, log=print,
                 distinct: int = 3, window: float = 30.0, recheck: float = 60.0):
        self.client, self.limiter, self.log = client, limiter, log
        self.distinct, self.window, self.recheck = distinct, window, recheck
        self._recent: list[tuple[float, str]] = []
        self._last_check = float("-inf")
        self._lock = asyncio.Lock()
        self.checks = 0
        self.confirmed = 0

    async def on_429(self, source: str, retry_after: float | None) -> None:
        self.limiter.throttle(retry_after, source=source)
        now = time.monotonic()
        self._recent = [(t, s) for t, s in self._recent if now - t < self.window] + [(now, source)]
        if len({s for _, s in self._recent}) < self.distinct:
            return
        async with self._lock:
            if time.monotonic() - self._last_check < self.recheck:
                return
            self._last_check = time.monotonic()
            self.checks += 1
            status, canary_retry = await self.canary()
        if status == 429:
            self.confirmed += 1
            self.limiter.pause(canary_retry if canary_retry is not None else retry_after,
                               f"canary {CANARY} refused too")
        else:
            self.log(f"canary {CANARY} answered {status}: the 429s are upstream, no global pause")

    async def canary(self) -> tuple[int | None, float | None]:
        try:
            r = await self.client.post(
                f"{GATEWAY}/{server_path(CANARY)}/mcp",
                json={"jsonrpc": "2.0", "id": 1, "method": "initialize",
                      "params": {"protocolVersion": PROTOCOL_VERSION, "capabilities": {},
                                 "clientInfo": {"name": "smithery-explore", "version": "0.1"}}},
                headers={"Accept": "application/json, text/event-stream", "Content-Type": "application/json"},
                params={"api_key": api_key()}, timeout=20.0,
            )
            return r.status_code, parse_retry_after(r.headers.get("retry-after"))
        except httpx.HTTPError:
            return None, None


class RawMCP:
    def __init__(self, client: httpx.AsyncClient, limiter: AdaptiveLimiter, qualified_name: str,
                 guard: GatewayGuard | None = None):
        self.client = client
        self.limiter = limiter
        self.guard = guard
        self.qualified_name = qualified_name
        self.url = f"{GATEWAY}/{server_path(qualified_name)}/mcp"
        self.session_id: str | None = None
        self.next_id = 1

    async def _post(self, msg: dict) -> Outcome:
        headers = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        want_id = msg.get("id")
        for attempt in range(3):
            await self.limiter.acquire()
            out = Outcome()
            deadline = asyncio.timeout(REQUEST_DEADLINE)
            try:
                async with deadline, self.client.stream(
                    "POST", self.url, json=msg, headers=headers, params={"api_key": api_key()}
                ) as r:
                    out.status = r.status_code
                    out.content_type = r.headers.get("content-type", "")
                    self.session_id = r.headers.get("mcp-session-id", self.session_id)
                    chunks: list[str] = []
                    size = 0
                    async for chunk in r.aiter_text():
                        chunks.append(chunk)
                        size += len(chunk)
                        # An SSE stream may stay open after our response arrives; stop as soon as we have it.
                        if want_id is not None and "event-stream" in out.content_type:
                            parsed = _parse_sse("".join(chunks), want_id)
                            if parsed is not None and parsed.get("id") == want_id:
                                out.message = parsed
                                break
                        if size > MAX_BODY:
                            break
                    body = "".join(chunks)
            except (httpx.HTTPError, TimeoutError) as e:
                if deadline.expired():
                    out.error = f"RequestDeadline: no complete response within {REQUEST_DEADLINE:.0f}s"
                else:
                    out.error = redact(f"{type(e).__name__}: {e}")[:500]
                return out
            # A 429 carrying a JSON-RPC body comes from the upstream MCP server
            # (e.g. "500/day for anonymous"): that is data about the server, so record
            # it. Only a bare 429 is the gateway throttling *us*: slow down and retry.
            if out.status == 429 and '"jsonrpc"' not in body and attempt < 2:
                retry_after = parse_retry_after(r.headers.get("retry-after"))
                if self.guard is not None:
                    await self.guard.on_429(self.qualified_name, retry_after)
                else:
                    self.limiter.throttle(retry_after, source=self.qualified_name)
                # Back off this server only; a long Retry-After means it stays
                # rate_limited this run and is re-probed later with --requeue.
                await asyncio.sleep(min(retry_after if retry_after is not None else 5.0, 30.0))
                continue
            self.limiter.success()
            if want_id is not None and out.message is None:
                if "event-stream" in out.content_type:
                    out.message = _parse_sse(body, want_id)
                else:
                    try:
                        parsed = json.loads(body)
                        exact, fb = _match_response(parsed if isinstance(parsed, list) else [parsed], want_id)
                        out.message = exact or fb
                    except json.JSONDecodeError:
                        pass
            out.text = redact(body)[:MAX_BODY]
            return out
        return out

    async def request(self, method: str, params: dict | None = None) -> Outcome:
        msg = {"jsonrpc": "2.0", "id": self.next_id, "method": method, "params": params or {}}
        self.next_id += 1
        return await self._post(msg)

    async def notify(self, method: str) -> Outcome:
        return await self._post({"jsonrpc": "2.0", "method": method})


# --------------------------------------------------------------------------- one server


def _obj(value) -> dict:
    """Servers in the wild send `"error": "text"`, `"result": []` and worse; treat
    anything that is not a JSON object as an empty one instead of crashing."""
    return value if isinstance(value, dict) else {}


def _excerpt(text: str | None) -> str | None:
    return text[:EXCERPT] if text else None


async def probe_server(client: httpx.AsyncClient, limiter: AdaptiveLimiter, server: sqlite3.Row,
                       guard: GatewayGuard | None = None) -> dict:
    """Network only. Bodies and live tools ride along in `_bodies` / `_live_tools` and
    are written by store_probe in one short transaction, so no write lock is held
    while waiting on the network."""
    rec: dict = {
        "_bodies": {},
        "server_id": server["id"],
        "qualified_name": server["qualified_name"],
        "started_at": db.now(),
    }
    if server["remote"] == 0:
        rec["skipped_reason"] = "stdio"
        return rec

    mcp = RawMCP(client, limiter, server["qualified_name"], guard)
    rec["endpoint"] = mcp.url

    async def initialize(version: str) -> Outcome:
        return await mcp.request(
            "initialize",
            {"protocolVersion": version, "capabilities": {},
             "clientInfo": {"name": "smithery-explore", "version": "0.1"}},
        )

    init = await initialize(PROTOCOL_VERSION)
    supported = _obj(_obj(_obj(init.message).get("error")).get("data")).get("supported")
    if isinstance(supported, list) and supported and PROTOCOL_VERSION not in supported:
        # "Unsupported protocol version": retry once with one the server names.
        stable = sorted((v for v in supported if isinstance(v, str) and v <= PROTOCOL_VERSION), reverse=True)
        init = await initialize(stable[0] if stable else str(supported[0]))
    rec.update(init_status=init.status, init_error=init.error, init_excerpt=_excerpt(init.text))
    rec["_bodies"]["init_body_hash"] = init.text or None
    result = _obj(_obj(init.message).get("result"))
    if not result:
        return rec
    rec.update(
        protocol_version=result.get("protocolVersion"),
        server_info=db.dumps(result.get("serverInfo")),
        capabilities=db.dumps(result.get("capabilities")),
        instructions=result.get("instructions"),
    )
    await mcp.notify("notifications/initialized")

    tools: list[dict] = []
    cursor = None
    for _ in range(20):
        lst = await mcp.request("tools/list", {"cursor": cursor} if cursor else {})
        rec.update(list_status=lst.status, list_error=lst.error)
        lres = _obj(_obj(lst.message).get("result"))
        if not lres:
            rec["list_excerpt"] = _excerpt(lst.text)
            break
        listed = lres.get("tools")
        tools.extend(t for t in (listed if isinstance(listed, list) else []) if isinstance(t, dict) and t.get("name"))
        cursor = lres.get("nextCursor")
        if not cursor:
            break
    if rec.get("list_excerpt") is None or tools:
        rec["live_tool_count"] = len(tools)
        rec["_live_tools"] = tools
    if not tools:
        return rec

    if server["config_required"]:
        rec["skipped_reason"] = "config_required"
        return rec

    pick = pick_tool(tools)
    rec["call_pick_reason"] = pick.reason
    if pick.tool is None:
        return rec
    history: list[str] = []
    for attempt, (tool, args, label) in enumerate(call_plan(pick), start=1):
        call_fields = await _call(mcp, tool["name"], args)
        rec.update(call_fields, call_tool=tool["name"], call_args=db.dumps(args), call_attempts=attempt)
        # Errors reported inside the content (isError not set) count too, so
        # {"error": "provide pdf_url"} also triggers the retry with more fields.
        reported_error = bool(rec.get("call_is_error")) or content_reports_error(rec.get("call_excerpt"))
        if not is_arg_rejection(rec.get("call_rpc_error"), reported_error, rec.get("call_excerpt")):
            break
        # Our generated input was rejected: the server is alive and validating. Try the
        # same tool with more fields filled, then the next tool.
        history.append(f"{tool['name']}[{label}] rejected: {(rec.get('call_excerpt') or rec.get('call_rpc_error') or '')[:80]}")
    if history:
        rec["call_pick_reason"] = pick.reason + " | " + " | ".join(history)
    return rec


async def _call(mcp: RawMCP, name: str, args: dict) -> dict:
    call = await mcp.request("tools/call", {"name": name, "arguments": args})
    out: dict = {
        "call_status": call.status, "call_error": call.error, "call_rpc_error": None,
        "call_is_error": None, "call_text_len": None, "call_excerpt": None,
        "_call_body": call.text or None,
    }
    msg = _obj(call.message)
    if "error" in msg:
        out["call_rpc_error"] = redact(db.dumps(msg["error"]))
    cres = msg.get("result")
    if cres is not None:
        cres = _obj(cres)
        out["call_is_error"] = db.b(cres.get("isError", False))
        parts = cres.get("content")
        parts = parts if isinstance(parts, list) else []
        text = "".join(
            str(p.get("text", "")) if p.get("type") == "text" else db.dumps(p) for p in parts if isinstance(p, dict)
        )
        if not text and cres.get("structuredContent") is not None:
            text = db.dumps(cres["structuredContent"])
        text = redact(text)
        out.update(call_text_len=len(text), call_excerpt=_excerpt(text))
    else:
        out["call_excerpt"] = _excerpt(call.text)
    return out


PROBE_COLUMNS = [
    "run_id", "server_id", "qualified_name", "started_at", "duration_ms", "endpoint", "skipped_reason",
    "init_status", "init_error", "init_excerpt", "init_body_hash", "protocol_version", "server_info",
    "capabilities", "instructions", "list_status", "list_error", "list_excerpt", "live_tool_count",
    "call_tool", "call_args", "call_pick_reason", "call_status", "call_error", "call_rpc_error",
    "call_is_error", "call_text_len", "call_excerpt", "call_body_hash", "call_attempts", "status", "status_reason",
]


def _scalar(value):
    """SQLite can only bind scalars; a server sending e.g. `instructions: {...}` is stored as JSON."""
    return value if value is None or isinstance(value, (str, int, float)) else db.dumps(value)


def store_probe(conn: sqlite3.Connection, rec: dict) -> None:
    bodies = rec.pop("_bodies", {})
    bodies["call_body_hash"] = rec.pop("_call_body", None)
    for column, body in bodies.items():
        rec[column] = db.put_payload(conn, body)
    live_tools = rec.pop("_live_tools", None)
    if live_tools is not None:
        replace_tools(conn, rec["server_id"], "live", live_tools)
    rec["status"], rec["status_reason"] = classify(rec)
    conn.execute(
        f"INSERT INTO probes ({', '.join(PROBE_COLUMNS)}) VALUES ({', '.join('?' * len(PROBE_COLUMNS))})",
        [_scalar(rec.get(c)) for c in PROBE_COLUMNS],
    )


def select_targets(
    conn: sqlite3.Connection,
    max_age_days: float,
    requeue: list[str] | None,
    only: list[str] | None,
    limit: int | None,
) -> list[sqlite3.Row]:
    cutoff = (datetime.now(UTC) - timedelta(days=max_age_days)).isoformat(timespec="seconds")
    sql = """
        SELECT s.id, s.qualified_name, s.remote, COALESCE(d.config_required, 0) AS config_required
        FROM servers s
        LEFT JOIN details d ON d.server_id = s.id
        LEFT JOIN latest_probe lp ON lp.server_id = s.id
        WHERE s.removed_run IS NULL
          -- Without a registry detail we don't know whether config is required, and
          -- would call tools we should not. Stdio servers are recorded without traffic.
          AND (d.http_status = 200 OR s.remote = 0)
    """
    args: list = []
    if only:
        sql += f" AND s.qualified_name IN ({','.join('?' * len(only))})"
        args += only
    elif requeue:
        sql += f" AND lp.status IN ({','.join('?' * len(requeue))})"
        args += requeue
    else:
        sql += " AND (lp.server_id IS NULL OR lp.started_at < ?)"
        args.append(cutoff)
    sql += " ORDER BY lp.started_at IS NOT NULL, s.use_count DESC"
    if limit:
        sql += " LIMIT ?"
        args.append(limit)
    return conn.execute(sql, args).fetchall()


async def run(
    conn: sqlite3.Connection,
    console: Console,
    max_age_days: float = 7,
    requeue: list[str] | None = None,
    only: list[str] | None = None,
    limit: int | None = None,
    workers: int = 6,
    rate: float = 4.0,
) -> dict:
    targets = select_targets(conn, max_age_days, requeue, only, limit)
    params = {"max_age_days": max_age_days, "requeue": requeue, "only": only, "limit": limit,
              "workers": workers, "rate": rate}
    run_id = db.start_run(conn, "probe", params)
    console.print(f"probe: {len(targets)} servers (run_id={run_id})")
    limiter = AdaptiveLimiter(rate=rate, max_rate=rate * 1.5, on_throttle=lambda m: console.log(f"gateway {m}"))
    queue: asyncio.Queue = asyncio.Queue()
    for t in targets:
        queue.put_nowait(t)
    counts: dict[str, int] = {}

    timeout = httpx.Timeout(REQUEST_TIMEOUT, connect=15.0)
    async with httpx.AsyncClient(timeout=timeout, headers={"User-Agent": USER_AGENT},
                                 limits=httpx.Limits(max_connections=workers * 2)) as client:
        guard = GatewayGuard(client, limiter, log=lambda m: console.log(f"gateway {m}"))
        with Progress(
            TextColumn("probe"), BarColumn(), MofNCompleteColumn(), TimeRemainingColumn(),
            TextColumn("{task.fields[info]}"), console=console,
        ) as progress:
            task = progress.add_task("probe", total=len(targets), info="")

            async def worker() -> None:
                while True:
                    try:
                        server = queue.get_nowait()
                    except asyncio.QueueEmpty:
                        return
                    t0 = time.monotonic()
                    try:
                        rec = await asyncio.wait_for(
                            probe_server(client, limiter, server, guard), SERVER_SAFETY_TIMEOUT
                        )
                    except TimeoutError:
                        rec = {"server_id": server["id"], "qualified_name": server["qualified_name"],
                               "started_at": db.now(),
                               "init_error": f"server probe exceeded {SERVER_SAFETY_TIMEOUT:.0f}s"}
                    except Exception as e:  # noqa: BLE001 - one malformed server must never end the run
                        rec = {"server_id": server["id"], "qualified_name": server["qualified_name"],
                               "started_at": db.now(),
                               "skipped_reason": redact(f"exception: {type(e).__name__}: {e}")[:500]}
                    rec["run_id"] = run_id
                    rec["duration_ms"] = int((time.monotonic() - t0) * 1000)
                    store_probe(conn, rec)
                    conn.commit()
                    counts[rec["status"]] = counts.get(rec["status"], 0) + 1
                    top = ", ".join(f"{k}={v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])[:4])
                    progress.update(task, advance=1, info=f"{limiter.rate:.1f} req/s | {top}")

            try:
                await asyncio.gather(*(worker() for _ in range(workers)))
            except BaseException as e:
                conn.commit()
                db.finish_run(conn, run_id, "interrupted", {"counts": counts, "error": repr(e),
                                                             "throttled_429": limiter.throttled,
                                                             "paused_s_total": round(sum(limiter.pauses))})
                raise
    stats = {"counts": counts, "throttled_429": limiter.throttled,
             "paused_s_total": round(sum(limiter.pauses)), "pauses": len(limiter.pauses),
             "isolated_429": limiter.isolated, "canary_checks": guard.checks,
             "canary_confirmed_gateway_429": guard.confirmed}
    db.finish_run(conn, run_id, "complete", stats)
    console.print(f"probe done: {stats}")
    return stats
