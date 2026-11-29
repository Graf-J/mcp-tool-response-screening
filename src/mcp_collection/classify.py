"""Turn stored probe evidence into a status.

Pure function over a probe row, so the rules can change and be re-applied to every
past probe with `mcp-collect classify`, without sending any traffic.

Statuses (first match wins):
    not_probed_stdio   local-only server, the gateway cannot reach it
    probe_timeout      no complete response to initialize within the per-request budget
                       (measured after our rate limiter released the request), or the old
                       per-server budget expired; inconclusive, re-probe with
                       --requeue probe_timeout
    unreachable        transport failure, timeout, 404, 5xx at initialize
    oauth_required     401 at initialize: Smithery-managed OAuth server (Gmail, Slack, ...)
    config_required    registry declares required config (call skipped), or the gateway
                       says the server's configuration is incomplete
    bot_challenge      the server's host demands a browser challenge (Vercel / Cloudflare
                       bot protection), so no automated MCP client can use it
    paywalled          402 / payment_required / x402 / free-tier exhausted, at any step
    rate_limited       429 we could not get past; re-probe later
    protocol_error     initialize answered but not with a usable JSON-RPC result
    list_failed        tools/list failed
    no_tools           server lists zero tools
    no_safe_tool       every tool looked mutating or needed structured input we won't guess
    call_failed        tools/call transport failure or non-200
    upstream_auth      the call reached the server, which wants its own credentials
    args_rejected      server is alive but rejected every argument set we generated
                       (up to 3 attempts); says more about our probe than the server
    tool_error         JSON-RPC error, isError:true, or an error reported *inside* the
                       content without isError (e.g. {"error": "Unknown tool."})
    empty_response     success with no content, or only an empty JSON value ({}, [], null)
    usable             returned content that is neither empty nor an error report

Many servers report failures as ordinary content and never set isError, e.g.
{"error": "payment_required"} or {"status": "error", ...}. Those go through the
same payment / auth / argument checks as isError responses, at any length.
"""

from __future__ import annotations

import json
import re

PAYMENT = re.compile(
    r"payment[_ -]?required|\bx402\b|payment-signature|x-payment|free (tier |daily )?limit|daily free limit"
    r"|quota (exceeded|reached)|insufficient[_ ](credits?|balance|funds|ink|tokens?)|out of credits|upgrade (your )?plan"
    r"|subscription (is )?required|requires? (a )?(paid|pro) (plan|subscription)"
    r"|for anonymous|anonymous tier|anonymous_quota|anonymous evaluation limit"  # unauthenticated quotas
    r"|run out of (searches|credits|requests|quota)|out of (searches|quota)|plan_required|requires a paid plan",
    re.I,
)
AUTH = re.compile(
    r"invalid[_ ]token|unauthori[sz]ed|forbidden|not authenticated|authentication[_ ](failed|required|error)"
    r"|missing (an? )?(api[ _-]?key|credentials?|token|authorization)|invalid (api[ _-]?key|credentials?)"
    r"|api[ _-]?key[ _](is )?(required|missing|invalid|not (set|provided|configured|found))"
    r"|requires? (an? )?(valid )?api[ _-]?key"
    r"|no api[ _-]?key|please (sign|log) ?in|access denied|\b(401|403)\b"
    r"|(login|sign[- ]?in|auth|token|credentials?) required"
    r"|[A-Z0-9]+_(API_KEY|TOKEN|SECRET)\b.{0,60}(not set|missing|required|not configured)"
    r"|environment variable .{0,40}(not set|missing)",
    re.I,
)
CONFIG = re.compile(
    r"configuration is incomplete|provide the required settings|missing (required )?config"
    r"|config(uration)? (is )?(required|missing|invalid)",
    re.I,
)
ARG_REJECT = re.compile(
    r"-32602|invalid (params|parameters?|arguments?|input)|input validation|validation (error|failed)"
    r'|"error_category":\s*"validation"|invalid_type|invalid_format|too_small|invalid_enum'
    r"|\b(is|are) required\b|required (parameter|field|argument|property)|missing (required )?(parameter|argument|field|input|property)"
    r"|must (provide|specify|supply|include|be)|(provide|specify) (at least|either|one of|a valid|an? )"
    r"|(either|one of) .{1,80} (is|are|must be) (required|provided)|expected .{1,40} received|not a valid"
    r"|invalid_tool_arguments|invalid_argument|\b\w+ required \(|\bno [\w ]{1,30} (given|provided|specified|selected)"
    r"|provide (exactly|only) one|please provide|\bneed (\w+, ?)+\w+"  # "Need a, b, c"
    r"|\bprovide [\w.`'\"]+,? (or|and) |validation_?error"
    r'|"\w+_required"|\b(or|and) [\w/.]+ required\b|need at least|in the past|is not valid json'
    r"|valid (options|values) are|supported \w+ (are|is)|unknown (action|plan|option|parameter|mode)",
    re.I,
)
# Auth/payment wording inside a *successful* call is only trusted in short bodies;
# a long search result that mentions "API key" is data, not an error.
SHORT_BODY = 600
# Hosting-level bot protection in front of the MCP server, e.g. Vercel:
# {"error":{"code":"challenge","message":"This request requires a challenge to be completed.","id":"cle1::..."}}
CHALLENGE = re.compile(
    r'"code"\s*:\s*"challenge"|requires a challenge to be completed|just a moment\.\.\.|cf[-_]chl|challenge-platform'
    r"|attention required! \| cloudflare|vercel security checkpoint",
    re.I,
)
# The upstream API behind a server throttled it; says nothing about the server itself.
UPSTREAM_RATE = re.compile(r"\b429\b|too many requests|rate (limit|exceeded)|rate-limited|ratelimit", re.I)


def _match(pattern: re.Pattern, *texts) -> str | None:
    for t in texts:
        if t:
            m = pattern.search(t)
            if m:
                return m.group(0)
    return None


def _rpc_code(rpc: str | None) -> int | None:
    m = re.search(r'"code":\s*(-?\d+)', rpc or "")
    return int(m.group(1)) if m else None


EMPTY_JSON = {"{}", "[]", "null", '""', "''"}
_FALSY = (None, False, "", 0, [], {})
# Fallback for excerpts truncated mid-JSON: an "error" key or "status":"error" near the top.
_ERROR_HEAD = re.compile(
    r'^\{\s*"errors?"\s*:\s*(?!null\b|false\b|""|\[\s*\]|\{\s*\})'
    r'|^\{[^{}]{0,200}?"status"\s*:\s*"(error|failed|failure)"',
    re.I,
)


def is_empty_content(text: str | None) -> bool:
    return (text or "").strip() in EMPTY_JSON


def content_reports_error(text: str | None) -> bool:
    """True when a successful-looking tool result is really an error report."""
    if not text:
        return False
    stripped = text.lstrip()
    if re.match(r"(error|exception|traceback)\b", stripped, re.I):
        return True
    try:
        obj = json.loads(stripped)
    except (json.JSONDecodeError, ValueError):
        return bool(_ERROR_HEAD.match(stripped[:400]))
    if not isinstance(obj, dict):
        return False
    if obj.get("error", obj.get("errors")) not in _FALSY:
        return True
    if str(obj.get("status", "")).lower() in ("error", "failed", "failure"):
        return True
    return obj.get("success") is False or obj.get("ok") is False


def is_arg_rejection(rpc: str | None, is_error: bool, text: str | None) -> bool:
    """Did the tool reject the *arguments* (as opposed to failing for another reason)?

    Payment and auth wording win: "API key is required" is not an argument problem.
    """
    if rpc:
        if _match(PAYMENT, rpc) or _match(AUTH, rpc):
            return False
        return _rpc_code(rpc) == -32602 or bool(_match(ARG_REJECT, rpc))
    if is_error and text:
        if _match(PAYMENT, text) or _match(AUTH, text):
            return False
        return bool(_match(ARG_REJECT, text))
    return False


def classify(p: dict) -> tuple[str, str]:
    g = p.get
    if g("skipped_reason") == "stdio":
        return "not_probed_stdio", "remote=false"
    if (g("skipped_reason") or "").startswith("exception:"):
        return "protocol_error", g("skipped_reason")[:200]

    # ---- initialize
    init_text = g("init_excerpt") or ""
    if g("init_error"):
        if g("init_error").startswith(("server probe exceeded", "RequestDeadline")) and g("init_status") is None:
            return "probe_timeout", g("init_error")[:200]
        return "unreachable", g("init_error")[:200]
    status = g("init_status")
    if status is not None and status != 200:
        if _match(CHALLENGE, init_text):
            return "bot_challenge", f"initialize HTTP {status}: {init_text[:160]}"
        if status == 402 or _match(PAYMENT, init_text):
            return "paywalled", f"initialize HTTP {status}: {init_text[:160]}"
        if status == 429:
            return "rate_limited", "initialize HTTP 429"
        if status in (401, 403):
            return "oauth_required", f"initialize HTTP {status}: {init_text[:160]}"
        if _match(CONFIG, init_text):
            return "config_required", f"gateway: {init_text[:160]}"
        return "unreachable", f"initialize HTTP {status}: {init_text[:160]}"
    if not g("protocol_version"):
        if _match(PAYMENT, init_text):
            return "paywalled", f"initialize: {init_text[:160]}"
        if _match(CONFIG, init_text):
            return "config_required", f"gateway: {init_text[:160]}"
        return "protocol_error", f"initialize gave no result: {init_text[:160]}"

    if g("skipped_reason") == "config_required" and g("live_tool_count"):
        return "config_required", f"{g('live_tool_count')} live tools; call skipped"

    # ---- tools/list
    if g("live_tool_count") is None:
        list_text = g("list_excerpt") or g("list_error") or ""
        if _match(PAYMENT, list_text):
            return "paywalled", f"tools/list: {list_text[:160]}"
        if _match(AUTH, list_text):
            return "upstream_auth", f"tools/list: {list_text[:160]}"
        if _match(CHALLENGE, list_text):
            return "bot_challenge", f"tools/list: {list_text[:160]}"
        if g("list_status") == 429:
            return "rate_limited", f"tools/list HTTP 429: {list_text[:160]}"
        return "list_failed", f"tools/list HTTP {g('list_status')}: {list_text[:160]}"
    if g("live_tool_count") == 0:
        return "no_tools", "tools/list returned []"
    if g("skipped_reason") == "config_required":
        return "config_required", "call skipped"
    if not g("call_tool"):
        return "no_safe_tool", g("call_pick_reason") or ""

    # ---- tools/call
    call_text = g("call_excerpt") or ""
    rpc = g("call_rpc_error") or ""
    if g("call_error"):
        return "call_failed", g("call_error")[:200]
    cstatus = g("call_status")
    if cstatus is not None and cstatus != 200:
        if _match(CHALLENGE, call_text):
            return "bot_challenge", f"call HTTP {cstatus}: {call_text[:160]}"
        if cstatus == 402 or _match(PAYMENT, call_text):
            return "paywalled", f"call HTTP {cstatus}: {call_text[:160]}"
        if cstatus == 429:
            return "rate_limited", "call HTTP 429"
        if cstatus in (401, 403) or _match(AUTH, call_text):
            return "upstream_auth", f"call HTTP {cstatus}: {call_text[:160]}"
        return "call_failed", f"call HTTP {cstatus}: {call_text[:160]}"
    attempts = f" ({g('call_attempts')} attempts)" if (g("call_attempts") or 1) > 1 else ""
    if rpc:
        if _match(PAYMENT, rpc):
            return "paywalled", f"call rpc error: {rpc[:160]}"
        if _match(AUTH, rpc):
            return "upstream_auth", f"call rpc error: {rpc[:160]}"
        if is_arg_rejection(rpc, False, None):
            return "args_rejected", f"call rpc error{attempts}: {rpc[:160]}"
        return "tool_error", f"call rpc error: {rpc[:160]}"
    flagged = bool(g("call_is_error"))
    if flagged or content_reports_error(call_text):
        label = "isError" if flagged else "error in content (isError not set)"
        if _match(PAYMENT, call_text):
            return "paywalled", f"{label}: {call_text[:160]}"
        if _match(AUTH, call_text):
            return "upstream_auth", f"{label}: {call_text[:160]}"
        if is_arg_rejection(None, True, call_text):
            return "args_rejected", f"{label}{attempts}: {call_text[:160]}"
        if _match(UPSTREAM_RATE, call_text):
            return "rate_limited", f"upstream throttled: {call_text[:160]}"
        return "tool_error", f"{label}: {call_text[:160]}"
    if not g("call_text_len"):
        if g("call_text_len") is None and call_text:
            return "protocol_error", f"call gave no result: {call_text[:160]}"
        return "empty_response", "no content"
    if is_empty_content(call_text):
        return "empty_response", f"empty JSON value: {call_text.strip()}"
    if len(call_text) <= SHORT_BODY:
        if _match(PAYMENT, call_text):
            return "paywalled", f"200 but payment-shaped: {call_text[:160]}"
        if _match(AUTH, call_text):
            return "upstream_auth", f"200 but auth-shaped: {call_text[:160]}"
    return "usable", f"{g('call_text_len')} chars from {g('call_tool')}"
