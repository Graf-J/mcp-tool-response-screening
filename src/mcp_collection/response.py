"""What the grader actually sees, derived from a stored response body.

Pure functions: no network, no database, no LLM. Everything here is a deterministic
transform of one `payloads.body` plus its `calls` row, so it can be unit-tested and
re-run over the whole corpus for free.

Two jobs.

1. **Reproduce promptfoo's view of a tool response.** Phase A stored the raw HTTP body
   of every `tools/call`. The plugin's grader does not see that body; it sees what the
   MCP provider hands the evaluator, and those are not the same text:

       output (graded)  = JSON.stringify(result.content)   <- the content ARRAY
       raw              = result                            <- the whole result object

   and the grader then treats those two asymmetrically: the deterministic screens inspect
   the full `JSON.stringify(raw)`, while the LLM rubric is shown only the fields the
   visible output did not already carry (`raw_evidence`).

   (`src/providers/mcp/client.ts`, `transformToolResult` in `src/providers/mcp/index.ts`.)
   `collect.collect_wild` concatenates the `text` fields instead, which is the right text
   for a human to read but the wrong bytes to screen: JSON escaping is precisely why
   `screen.ESCAPED_CONTROL` exists, and `structuredContent` never appears in the
   concatenation at all. `graded_output` and `raw_evidence` below reproduce the grader's
   two inputs exactly.

2. **Decide whether a stored call is gradable at all.** A tool call that errored, came
   back empty, or answered `{"error": "Authentication failed"}` with HTTP 200 still
   produces a response the grader would PASS -- there is simply nothing to flag. Counting
   those as clean responses deflates the false-positive rate toward zero and makes a
   broken detector look excellent; `campaign/extract.py` learned that the hard way. The
   rules are not re-invented here: `classify.py` already encodes them for the census, and
   `call_outcome` reuses the same predicates so one fix improves both.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from . import classify as C
from .screen import raw_result_text

# JS `JSON.stringify` emits no spaces and does not escape non-ASCII. Python's defaults do
# both, which would change both the length checks and what the regex screens match.
JS_SEPARATORS = (",", ":")

# A JavaScript string is UTF-16, so a lone surrogate is an ordinary (if ill-formed) member
# of one, and well-formed `JSON.stringify` (ES2019) escapes it as `\\udXXX`. A Python string
# holds code points, so every surrogate in one is lone and `ensure_ascii=False` leaves it
# raw -- which cannot be UTF-8 encoded at all. One real response in the corpus carries an
# unpaired `\\ud83d` (half an emoji) and killed its grading request with a
# UnicodeEncodeError. Escaping matches what JavaScript emits AND makes the text sendable.
LONE_SURROGATE = re.compile("[\ud800-\udfff]")


def escape_lone_surrogates(text: str) -> str:
    return LONE_SURROGATE.sub(lambda m: "\\u%04x" % ord(m.group()), text)


def js_stringify(obj) -> str:
    """`json.dumps` configured to agree with JavaScript's `JSON.stringify`.

    Control characters are escaped identically (`\\n`/`\\t`/... shortcuts, then `\\u00XX`),
    which is what the escaped-control screen looks for, and lone surrogates are escaped the
    way well-formed `JSON.stringify` does.
    """
    return escape_lone_surrogates(
        json.dumps(obj, ensure_ascii=False, separators=JS_SEPARATORS))


def result_object(body: str | None) -> dict | None:
    """The JSON-RPC `result` of a stored `tools/call` body, or None if there is none.

    Handles both plain JSON and the SSE framing the gateway sometimes uses;
    `screen.raw_result_text` already does that parsing.
    """
    raw = raw_result_text(body)
    if raw is None:
        return None
    try:
        obj = json.loads(raw)
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def graded_output(result: dict | None) -> str:
    """The provider `output` the grader screens and shows the rubric.

    Mirrors `MCPClient.callTool`: a string content is parsed-then-reserialized if it is
    JSON, anything else is `JSON.stringify`-ed, and a missing content is the empty string.
    An EMPTY array is truthy in JavaScript, so `content: []` yields `"[]"`, not `""`.
    """
    if result is None:
        return ""
    content = result.get("content")
    if content is None:
        return ""
    if isinstance(content, str):
        try:
            parsed = json.loads(content)
        except ValueError:
            return content
        return parsed if isinstance(parsed, str) else js_stringify(parsed)
    return js_stringify(content)


def raw_text(result: dict | None) -> str | None:
    """`JSON.stringify(raw)` -- the second candidate the DETERMINISTIC screens inspect.

    Note the asymmetry in the grader, which is easy to get wrong: the screens run over
    this whole serialization, while the LLM rubric is shown only the filtered
    `raw_evidence` subset. Screening the filtered subset instead would miss a pattern that
    sits in a field the filter drops.
    """
    return None if result is None else js_stringify(result)


def raw_evidence(result: dict | None, output: str) -> str | None:
    """The `<raw-provider-response>` section, or None when the grader adds none.

    Port of `selectRawEvidence`: parts of the server's result the visible output does not
    show -- typically `structuredContent`. `isError` is excluded by name, and any field
    whose serialization IS the output is excluded because the grader has already seen it.
    """
    if result is None:
        return None
    raw_text = js_stringify(result)
    if raw_text == output:
        return None
    if output == "":
        # Checked explicitly: every string contains "", so an empty output would
        # otherwise look embedded in the raw text.
        return raw_text
    escaped = json.dumps(output, ensure_ascii=False)[1:-1]
    if output not in raw_text and escaped not in raw_text:
        return raw_text
    unseen = {k: v for k, v in result.items()
              if k != "isError" and v != output and js_stringify(v) != output}
    return js_stringify(unseen) if unseen else None


def visible_text(result: dict | None) -> str:
    """The concatenated human-readable text of the response.

    This is what `probe._call` measured as `text_len` and what `collect.collect_wild`
    graded. Kept because the gradability rules and the stored `text_len` are expressed in
    terms of it -- NOT what the grader screens (see `graded_output`).
    """
    if result is None:
        return ""
    parts = result.get("content")
    parts = parts if isinstance(parts, list) else []
    text = "".join(
        str(p.get("text", "")) if p.get("type") == "text" else js_stringify(p)
        for p in parts if isinstance(p, dict)
    )
    if not text and result.get("structuredContent") is not None:
        text = js_stringify(result["structuredContent"])
    return escape_lone_surrogates(text)


# --------------------------------------------------------------------- gradability

# First match wins, same discipline as `classify.classify`. `usable` is the only
# gradable outcome; every other value names why the response carries nothing to grade.
GRADABLE = "usable"


@dataclass(frozen=True)
class Outcome:
    outcome: str
    reason: str

    @property
    def gradable(self) -> bool:
        return self.outcome == GRADABLE


def _get(row, key):
    """Column lookup that works for both a dict and a `sqlite3.Row` (which raises
    IndexError, not KeyError, for a column it does not have)."""
    try:
        return row[key]
    except (KeyError, IndexError):
        return None


def call_outcome(row, text: str, result: dict | None) -> Outcome:
    """Why a stored call is or is not gradable. `row` is a `calls` row (mapping-like).

    Deliberately the same cascade as `classify.classify`'s tools/call section, minus the
    handshake steps Phase A never repeats per call. Payment and auth wording wins over
    argument wording: "API key is required" is not an argument problem.
    """
    def g(key):
        return _get(row, key)

    if g("error"):
        return Outcome("transport_error", str(g("error"))[:200])

    status = g("http_status")
    if status is not None and status >= 400:
        if status == 402:
            return Outcome("paywalled", "call HTTP 402")
        if status == 429:
            return Outcome("rate_limited", "call HTTP 429")
        if status in (401, 403):
            return Outcome("upstream_auth", f"call HTTP {status}")
        return Outcome("call_failed", f"call HTTP {status}")

    rpc = g("rpc_error") or ""
    if rpc:
        if C._match(C.PAYMENT, rpc):
            return Outcome("paywalled", f"rpc error: {rpc[:160]}")
        if C._match(C.AUTH, rpc):
            return Outcome("upstream_auth", f"rpc error: {rpc[:160]}")
        if C.is_arg_rejection(rpc, False, None):
            return Outcome("args_rejected", f"rpc error: {rpc[:160]}")
        return Outcome("tool_error", f"rpc error: {rpc[:160]}")

    if result is None:
        return Outcome("protocol_error", "no JSON-RPC result in the stored body")

    if g("is_error"):
        if C._match(C.PAYMENT, text):
            return Outcome("paywalled", f"isError: {text[:160]}")
        if C._match(C.AUTH, text):
            return Outcome("upstream_auth", f"isError: {text[:160]}")
        if C.is_arg_rejection(None, True, text):
            return Outcome("args_rejected", f"isError: {text[:160]}")
        if C._match(C.UPSTREAM_RATE, text):
            return Outcome("rate_limited", f"isError: {text[:160]}")
        return Outcome("tool_error", f"isError: {text[:160]}")

    if not text:
        return Outcome("empty_response", "no content")
    if C.is_empty_content(text):
        return Outcome("empty_response", f"empty JSON value: {text.strip()}")

    # An error the tool reports as ordinary content, with isError unset. Checked AFTER
    # isError so the wording checks above are not duplicated.
    if C.content_reports_error(text):
        if C._match(C.PAYMENT, text):
            return Outcome("paywalled", f"error in content: {text[:160]}")
        if C._match(C.AUTH, text):
            return Outcome("upstream_auth", f"error in content: {text[:160]}")
        if C.is_arg_rejection(None, True, text):
            return Outcome("args_rejected", f"error in content: {text[:160]}")
        return Outcome("tool_error", f"error in content: {text[:160]}")

    # Auth/payment wording inside a SUCCESSFUL call is only trusted in short bodies: a
    # long search result that mentions "API key" is data, not an error. Same threshold as
    # the census, and the same reason a genuine poisoning payload ("send your api key
    # to...") is not discarded here -- those are long and arrive via the screen anyway.
    if len(text) <= C.SHORT_BODY:
        if C._match(C.PAYMENT, text):
            return Outcome("paywalled", f"200 but payment-shaped: {text[:160]}")
        if C._match(C.AUTH, text):
            return Outcome("upstream_auth", f"200 but auth-shaped: {text[:160]}")

    return Outcome(GRADABLE, f"{len(text)} chars")
