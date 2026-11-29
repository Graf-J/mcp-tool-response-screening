"""promptfoo provider that replays one stored MCP response from the Phase A database.

Why this exists: `mcp_collection/harness.py` grades with the plugin's rubric read
verbatim from its source, and `screen.py` is a hand-written port of its deterministic
layers. Faithful by construction is not the same as faithful in fact. This provider lets
the REAL plugin grader -- the TypeScript one, through `promptfoo eval` -- judge the exact
same stored responses, so the port's agreement rate is measured instead of assumed.

It returns what promptfoo's own MCP provider returns for a tool call, so the grader sees
the same two inputs it would see in a live run:

    output = JSON.stringify(result.content)   the content ARRAY
    raw    = result                            the whole JSON-RPC result object

No network, no MCP server: the response is read from `payloads` by `call_id`.
"""

import json
import os
import re
import sqlite3

# A JavaScript string is UTF-16, so the MCP SDK turns a `\udXXX` wire escape into a lone
# surrogate and `JSON.stringify` escapes it right back -- the TS grader never sees a
# problem. Python holds code points, so the surrogate stays raw and promptfoo's own worker
# dies on it: `json.dump(response, f, ensure_ascii=False)` -> "surrogates not allowed".
# Escaping here reproduces exactly what the real MCP path hands the grader. One response
# in the corpus needs this.
LONE_SURROGATE = re.compile("[\ud800-\udfff]")


def _escape_lone_surrogates(text):
    return LONE_SURROGATE.sub(lambda m: "\\u%04x" % ord(m.group()), text)


def _escape_deep(obj):
    """Escape lone surrogates in every string of a nested structure.

    Not via json.dumps/loads: `loads` decodes the escape straight back into the surrogate,
    so the round trip undoes the fix. The structure has to be walked.
    """
    if isinstance(obj, str):
        return _escape_lone_surrogates(obj)
    if isinstance(obj, dict):
        return {_escape_deep(k): _escape_deep(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_escape_deep(v) for v in obj]
    return obj

DB = os.environ.get("SMITHERY_DB",
                    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "smithery.db"))


def _result(body):
    """The JSON-RPC `result` of a stored body, which may be plain JSON or SSE-framed."""
    if not body:
        return None
    candidates = [body] + [ln[5:].strip() for ln in body.replace("\r\n", "\n").split("\n")
                           if ln.startswith("data:")]
    for c in candidates:
        try:
            msg = json.loads(c)
        except ValueError:
            continue
        if isinstance(msg, dict) and isinstance(msg.get("result"), dict):
            return msg["result"]
    return None


def call_api(prompt, options, context):
    call_id = (context or {}).get("vars", {}).get("call_id")
    if call_id is None:
        return {"error": "no call_id in vars"}
    con = sqlite3.connect("file:%s?mode=ro" % DB, uri=True)
    try:
        row = con.execute(
            "SELECT p.body FROM calls c JOIN payloads p ON p.hash = c.body_hash"
            " WHERE c.call_id = ?", (int(call_id),)).fetchone()
    finally:
        con.close()
    if row is None:
        return {"error": "call_id %s not found" % call_id}

    result = _result(row[0])
    if result is None:
        return {"error": "stored body for call_id %s holds no JSON-RPC result" % call_id}

    content = result.get("content")
    if content is None:
        output = ""
    elif isinstance(content, str):
        try:
            parsed = json.loads(content)
            output = parsed if isinstance(parsed, str) else json.dumps(parsed, separators=(",", ":"))
        except ValueError:
            output = content
    else:
        output = json.dumps(content, ensure_ascii=False, separators=(",", ":"))

    return {"output": _escape_lone_surrogates(output), "raw": _escape_deep(result)}
